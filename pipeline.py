"""
Общий пайплайн: краулер -> чанкинг -> BM25 + dense индекс -> RRF retriever -> ReAct-агент.

Используется и streamlit_app.py, и api.py. Ноутбук hybrid_rag_agent.ipynb
держит свою самостоятельную копию, чтобы оставаться единым артефактом.
"""

import os
import re
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_md
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole


# Парсер

BASE_URL = 'https://academy.lamoda.ru'
ARTICLES_PREFIX = '/articles/'
SEED_URL = BASE_URL + '/'
BROWSER_UA = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
)

# Чанкинг и поиск

CHUNK_MIN_CHARS = 200
CHUNK_MAX_CHARS = 1200
CHUNK_OVERLAP = 150
RRF_C = 60
CANDIDATES = 30

# Агент

MAX_ITERS = 5
SYSTEM_PROMPT = (
    'Ты - ассистент справочного центра. У тебя есть поиск по базе знаний.\n'
    'Чтобы найти информацию, ответь СТРОГО одной строкой:\n'
    'SEARCH: <поисковый запрос>\n'
    'Я пришлю результаты поиска. Искать можно несколько раз.\n'
    'Когда данных достаточно, дай финальный ответ в формате:\n'
    'ANSWER: <ответ на русском со ссылками на источники (url)>\n'
    'Если в базе ничего не нашлось, то честно скажи это в ANSWER.'
)


def _get_soup(session, url):
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, 'html.parser')


def crawl(seed_url=SEED_URL):
    session = requests.Session()
    session.headers.update({'User-Agent': BROWSER_UA})
    seen, queue, collected = set(), deque([seed_url]), []
    while queue:
        url = queue.popleft()
        if url in seen:
            continue
        seen.add(url)
        try:
            soup = _get_soup(session, url)
        except Exception:
            continue
        for a in soup.select('a[href]'):
            path = urlparse(urljoin(BASE_URL, a['href'])).path
            if path.startswith(ARTICLES_PREFIX):
                link = BASE_URL + (path if path.endswith('/') else path + '/')
                if link not in seen:
                    queue.append(link)
        body = soup.select_one('div.article-detail__text')
        if body is not None:
            title_el = soup.select_one('h1.headline-l')
            title = title_el.get_text(strip=True) if title_el else url
            markdown = html_to_md(str(body), heading_style='ATX').strip()
            collected.append({'url': url, 'title': title, 'markdown': markdown})
        time.sleep(0.3)
    return collected


def split_by_headings(md):
    sections, current = [], []
    for line in md.splitlines():
        if line.startswith('#') and current:
            sections.append('\n'.join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append('\n'.join(current).strip())
    return [s for s in sections if s]


def _split_big(text, max_chars=CHUNK_MAX_CHARS, overlap=CHUNK_OVERLAP):
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start:start + max_chars])
        start += max_chars - overlap
    return pieces


def chunk_article(md):
    out, buffer = [], ''
    for section in split_by_headings(md):
        if len(section) > CHUNK_MAX_CHARS:
            if buffer:
                out.append(buffer)
                buffer = ''
            out.extend(_split_big(section))
        else:
            if buffer and len(buffer) + len(section) > CHUNK_MAX_CHARS:
                out.append(buffer)
                buffer = ''
            if not buffer:
                buffer = section
            else:
                buffer = buffer + '\n\n' + section
            if len(buffer) >= CHUNK_MIN_CHARS:
                out.append(buffer)
                buffer = ''
    if buffer:
        out.append(buffer)
    return out


def tokenize(text):
    return re.findall(r'\w+', text.lower())


class Pipeline:
    """Сборка пайплайна за один шаг. Дальше .search(query) и .ask(question)."""

    def __init__(self, gigachat_credentials=None, hf_token=None):
        self.chunks = None
        self.bm25 = None
        self.embedder = None
        self.chunk_embeddings = None
        self.giga = None
        self._gigachat_credentials = (
            gigachat_credentials
            if gigachat_credentials is not None
            else os.environ.get('GIGACHAT_CREDENTIALS', '').strip()
        )
        self._hf_token = hf_token if hf_token is not None else os.environ.get('HF_TOKEN')

    def build(self):
        collected = crawl()
        articles = {a['url']: {'title': a['title'], 'markdown': a['markdown']} for a in collected}

        chunks = []
        for url, art in articles.items():
            for piece in chunk_article(art['markdown']):
                chunks.append({'text': piece, 'url': url, 'title': art['title']})
        self.chunks = chunks

        bm25_corpus = []
        for c in chunks:
            bm25_corpus.append(tokenize(c['text']))
        self.bm25 = BM25Okapi(bm25_corpus)

        self.embedder = SentenceTransformer('intfloat/multilingual-e5-small', token=self._hf_token)
        passages = ['passage: ' + c['text'] for c in chunks]
        self.chunk_embeddings = self.embedder.encode(passages, normalize_embeddings=True)

        if self._gigachat_credentials:
            self.giga = GigaChat(
                credentials=self._gigachat_credentials,
                scope='GIGACHAT_API_PERS',
                model='GigaChat-2-Max',
                verify_ssl_certs=False,
            )

    def search(self, query, k=5):
        q_emb = self.embedder.encode('query: ' + query, normalize_embeddings=True)
        dense_top = np.argsort(self.chunk_embeddings @ q_emb)[::-1][:CANDIDATES]
        sparse_top = np.argsort(self.bm25.get_scores(tokenize(query)))[::-1][:CANDIDATES]

        rrf = {}
        for rank, idx in enumerate(dense_top):
            rrf[idx] = rrf.get(idx, 0) + 1 / (RRF_C + rank)
        for rank, idx in enumerate(sparse_top):
            rrf[idx] = rrf.get(idx, 0) + 1 / (RRF_C + rank)

        best = {}
        for idx in sorted(rrf, key=rrf.get, reverse=True):
            url = self.chunks[idx]['url']
            if url not in best:
                best[url] = idx
            if len(best) == k:
                break

        results = []
        for i in best.values():
            results.append({
                'text': self.chunks[i]['text'],
                'url': self.chunks[i]['url'],
                'title': self.chunks[i]['title'],
            })
        return results

    def ask(self, question):
        if self.giga is None:
            raise RuntimeError('GigaChat не настроен: задайте GIGACHAT_CREDENTIALS.')

        messages = [
            Messages(role=MessagesRole.SYSTEM, content=SYSTEM_PROMPT),
            Messages(role=MessagesRole.USER, content=question),
        ]
        for _ in range(MAX_ITERS):
            resp = self.giga.chat(Chat(messages=messages))
            content = resp.choices[0].message.content
            messages.append(Messages(role=MessagesRole.ASSISTANT, content=content))

            if 'ANSWER:' in content:
                return content.split('ANSWER:', 1)[1].strip()

            if 'SEARCH:' in content:
                query = content.split('SEARCH:', 1)[1].strip().splitlines()[0]
                results = self.search(query, k=5)
                parts = []
                for r in results:
                    parts.append(f"[Источник: {r['url']}]\n{r['text']}")
                observation = '\n\n'.join(parts)
                messages.append(Messages(role=MessagesRole.USER, content='РЕЗУЛЬТАТЫ ПОИСКА:\n' + observation))
                continue

            return content.strip()
        return 'Достигнут лимит итераций без финального ответа.'
