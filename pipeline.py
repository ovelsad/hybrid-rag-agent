"""
Общий пайплайн: краулер -> чанкинг -> BM25 + dense индекс -> RRF -> реранкер -> ReAct-агент.

Используется и streamlit_app.py, и api.py. Ноутбук hybrid_rag_agent.ipynb
держит свою самостоятельную копию, чтобы оставаться единым артефактом.

Собранный индекс кладется на диск (INDEX_DIR), поэтому повторный запуск
не краулит сайт заново. Пересобрать принудительно:
    python pipeline.py build
"""

import json
import os
import re
import sys
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from markdown_it import MarkdownIt
from markdownify import markdownify as html_to_md
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from snowballstemmer import stemmer as snowball_stemmer
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

load_dotenv()                   # ключи из .env, файл в .gitignore


# Парсер

BASE_URL = 'https://academy.lamoda.ru'
ARTICLES_PREFIX = '/articles/'
SEED_URL = BASE_URL + '/'
BROWSER_UA = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
)
MIN_ARTICLES = 50               # меньше - значит верстка сайта поменялась, падаем

# Модели

EMBED_MODEL = 'intfloat/multilingual-e5-small'
# Кросс-энкодер видит вопрос и текст вместе, поэтому оценивает релевантность точнее
# би-энкодера. Прогнать его по всем чанкам нельзя, только по кандидатам первой ступени
RERANK_MODEL = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
MODEL_WINDOW = 512              # окно эмбеддера в токенах, жесткий потолок чанка

# Чанкинг. Лимиты в токенах, а не в символах: обрезание при энкодинге недопустимо

CHUNK_MAX_TOKENS = 400          # запас на 'passage: ', заголовок и служебные токены
CHUNK_MIN_TOKENS = 60
CHUNK_OVERLAP_TOKENS = 50

# Поиск.
# Две ступени. Первая (BM25 + dense + RRF) отвечает за полноту: затащить нужный чанк
# в пул кандидатов. Вторая (реранкер) отвечает за точность: правильно упорядочить пул.
# Реранкер не спасает то, что первая ступень потеряла, поэтому CANDIDATES важнее k.

CANDIDATES = 30                 # сколько кандидатов берем из каждого метода
RRF_C = 60                      # сглаживающая константа RRF
# Веса веток не подбирались, размеченного набора нет. Это не страшно: порядок
# внутри пула все равно переписывает реранкер, от RRF нужно только собрать пул
W_DENSE = 1.0
W_SPARSE = 1.0
MAX_CHUNKS_PER_URL = 2          # сколько чанков одной статьи пускаем в выдачу
# Порога релевантности нет намеренно. Любой порог надо выставлять по размеченному
# набору и кривой точность-полнота, а размеченного набора в проекте нет. Константа
# на глаз хуже, чем ее отсутствие. Вместо порога модель сама указывает строкой USED,
# какими фрагментами она воспользовалась, а код превращает номера в ссылки.

# Агент

MAX_ITERS = 5
MAX_FORMAT_RETRIES = 2          # сколько раз переспрашиваем при нарушении протокола
TEMPERATURE = 0.1               # низкая: нужна воспроизводимость и точный формат
MAX_ANSWER_TOKENS = 1000

# Протокол задан примером, а не только описанием: формат по образцу модели
# соблюдают заметно лучше. Соблюдение THOUGHT дополнительно проверяется в коде.
SYSTEM_PROMPT = (
    'Ты - ассистент справочного центра. У тебя есть поиск по базе знаний.\n'
    'Работай строго по протоколу, по одному шагу за раз.\n\n'
    'Каждый шаг начинается со строки рассуждения, она обязательна:\n'
    'THOUGHT: <что уже известно, чего не хватает, что искать дальше>\n\n'
    'Дальше ровно одно действие. Либо поиск по базе знаний:\n'
    'SEARCH: <поисковый запрос>\n'
    'либо финальный ответ, когда данных достаточно. Перед ответом перечисли номера\n'
    'фрагментов, на которые опираешься, или напиши "нет", если ни один не подошел:\n'
    'USED: <номера через запятую или "нет">\n'
    'ANSWER: <ответ на русском>\n\n'
    'Пример первого шага:\n'
    'THOUGHT: Спрашивают про сроки возврата. В базе я еще ничего не искал.\n'
    'SEARCH: сроки возврата товара\n\n'
    'Пример последнего шага:\n'
    'THOUGHT: Во фрагментах 1 и 3 указан срок 14 дней, этого достаточно.\n'
    'USED: 1, 3\n'
    'ANSWER: Вернуть товар можно в течение 14 дней с момента получения.\n\n'
    'Пример, когда ответа в базе нет:\n'
    'THOUGHT: Ни один фрагмент не относится к вопросу.\n'
    'USED: нет\n'
    'ANSWER: В базе знаний нет информации по этому вопросу.\n\n'
    'Правила:\n'
    '- Строка THOUGHT обязательна перед каждым действием.\n'
    '- Первым действием всегда SEARCH. Отвечать без поиска нельзя.\n'
    '- Искать можно несколько раз, переформулируя запрос.\n'
    '- Опирайся только на присланные фрагменты, ничего не додумывай.\n'
    '- Если в найденных фрагментах ответа нет, честно скажи это в ANSWER.\n'
    '- Ссылки на источники не пиши, их подставит система по номерам из USED.'
)


# Токенизатор эмбеддера, нужен чанкингу, чтобы мерить длину в токенах модели

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    return _tokenizer


def count_tokens(text):
    return len(get_tokenizer()(text, add_special_tokens=False)['input_ids'])


# Парсер


def _get_soup(session, url):
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, 'html.parser')


def crawl(seed_url=SEED_URL):
    session = requests.Session()
    session.headers.update({'User-Agent': BROWSER_UA})
    seen, queued, queue, collected = set(), {seed_url}, deque([seed_url]), []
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
                if link not in queued:
                    queued.add(link)
                    queue.append(link)
        body = soup.select_one('div.article-detail__text')
        if body is not None:
            title_el = soup.select_one('h1.headline-l')
            title = title_el.get_text(strip=True) if title_el else url
            # strip=['img', 'a'] выкидывает картинки целиком и разворачивает ссылки
            # в их текст. На этом сайте имена картинок это base64-строки и хеши,
            # они съедали 8 процентов корпуса и 13 процентов словаря BM25.
            markdown = html_to_md(str(body), heading_style='ATX',
                                  strip=['img', 'a']).strip()
            collected.append({'url': url, 'title': title, 'markdown': markdown})
        time.sleep(0.3)
    return collected


# Чанкинг.
# Структуру Markdown разбираем парсером по спецификации, а не регулярками по строкам:
# так корректно обрабатываются setext-заголовки, отступные блоки кода и таблицы,
# а чанкер остается пригодным для любого сайта документации, не только для этого.

BLANKS_RE = re.compile(r'\n{3,}')
ATOMIC_BLOCKS = ('fence', 'code_block', 'table_open')   # разрывать нельзя

_md_parser = MarkdownIt('commonmark').enable('table')


def clean_markdown(md):
    """Схлопываем лишние пустые строки. Картинки и url ссылок отсекаются раньше,
    на стадии HTML -> Markdown, где теги уже разобраны."""
    return BLANKS_RE.sub('\n\n', md).strip()


def _block_spans(md, types):
    """Диапазоны строк блочных токенов нужных типов: (начало, конец, тип).
    Пересекающиеся склеиваем, тип берем от первого."""
    spans = sorted((t.map[0], t.map[1], t.type) for t in _md_parser.parse(md)
                   if t.type in types and t.map)
    merged = []
    for start, end, kind in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, kind])
    return merged


def split_by_headings(md):
    """Новая секция начинается с заголовка, который нашел парсер Markdown.
    Решетка внутри блока кода ('# Получаем все страницы' в примере работы с API)
    заголовком не считается, а setext-заголовок через подчеркивание считается."""
    lines = md.splitlines()
    starts = [start for start, _, _ in _block_spans(md, ('heading_open',))]
    bounds = sorted(set([0] + starts + [len(lines)]))
    sections = ['\n'.join(lines[a:b]).strip() for a, b in zip(bounds, bounds[1:])]
    return [s for s in sections if s]


def split_units(text):
    """Режем секцию на неделимые единицы: блок кода и таблица целиком, проза между ними.
    Возвращаем пары (тип, текст), тип нужен, чтобы таблицу резать по строкам."""
    lines = text.splitlines()
    units, pos = [], 0
    for start, end, kind in _block_spans(text, ATOMIC_BLOCKS):
        if start > pos:
            units.append(('text', '\n'.join(lines[pos:start])))
        units.append((kind, '\n'.join(lines[start:end])))
        pos = end
    if pos < len(lines):
        units.append(('text', '\n'.join(lines[pos:])))
    return [(kind, text) for kind, text in units if text.strip()]


def split_words(text, max_tokens=CHUNK_MAX_TOKENS, overlap=CHUNK_OVERLAP_TOKENS):
    """Режем по границам слов так, чтобы каждый кусок влезал в max_tokens."""
    enc = get_tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    if len(offsets) <= max_tokens:
        return [text]

    pieces, start, step = [], 0, max_tokens - overlap
    while start < len(offsets):
        end = min(start + max_tokens, len(offsets))
        piece = text[offsets[start][0]:offsets[end - 1][1]]
        if end < len(offsets):
            cut = piece.rfind(' ')
            if cut > 0:
                piece = piece[:cut]
        if piece.strip():
            pieces.append(piece.strip())
        if end >= len(offsets):
            break
        start += step
    return pieces


def split_table(text, max_tokens=CHUNK_MAX_TOKENS, overlap=CHUNK_OVERLAP_TOKENS):
    """Большую таблицу режем по строкам, повторяя шапку в каждом куске.
    Без названий колонок кусок таблицы бесполезен и для поиска, и для модели."""
    rows = [line for line in text.splitlines() if line.strip()]
    if len(rows) < 3:
        return split_words(text, max_tokens, overlap)

    header = '\n'.join(rows[:2])            # строка заголовков и разделитель
    budget = max_tokens - count_tokens(header)
    if budget <= 0:
        return split_words(text, max_tokens, overlap)

    pieces, current = [], []
    for row in rows[2:]:
        if count_tokens(row) > budget:      # одна строка длиннее бюджета, режем ее словами
            if current:
                pieces.append(header + '\n' + '\n'.join(current))
                current = []
            pieces.extend(split_words(row, budget, overlap))
            continue
        if current and count_tokens('\n'.join(current + [row])) > budget:
            pieces.append(header + '\n' + '\n'.join(current))
            current = []
        current.append(row)
    if current:
        pieces.append(header + '\n' + '\n'.join(current))
    return pieces


def split_big(text, max_tokens=CHUNK_MAX_TOKENS, overlap=CHUNK_OVERLAP_TOKENS):
    """Длинную секцию режем на куски. Блок кода и таблицу не разрываем, если влезают целиком."""
    pieces, buffer = [], ''
    for kind, unit in split_units(text):
        if count_tokens(unit) > max_tokens:
            if buffer:
                pieces.append(buffer.strip())
                buffer = ''
            if kind == 'table_open':
                pieces.extend(split_table(unit, max_tokens, overlap))
            else:
                pieces.extend(split_words(unit, max_tokens, overlap))
            continue
        if buffer and count_tokens(buffer + '\n' + unit) > max_tokens:
            pieces.append(buffer.strip())
            buffer = ''
        buffer = unit if not buffer else buffer + '\n' + unit
    if buffer.strip():
        pieces.append(buffer.strip())
    return [p for p in pieces if p]


def merge_small(chunks):
    """Огрызки короче минимума приклеиваем к соседу, чтобы в индекс не попадали
    чанки вида '## Как сменить тариф' без текста. Ничего не выбрасываем."""
    out = []
    for chunk in chunks:
        if out and count_tokens(chunk) < CHUNK_MIN_TOKENS:
            merged = out[-1] + '\n\n' + chunk
            if count_tokens(merged) <= CHUNK_MAX_TOKENS:
                out[-1] = merged
                continue
        out.append(chunk)
    while len(out) > 1 and count_tokens(out[0]) < CHUNK_MIN_TOKENS:
        merged = out[0] + '\n\n' + out[1]
        if count_tokens(merged) > CHUNK_MAX_TOKENS:
            break
        out[:2] = [merged]
    return out


def chunk_article(md):
    out, buffer = [], ''
    for section in split_by_headings(md):
        if count_tokens(section) > CHUNK_MAX_TOKENS:
            if buffer:
                out.append(buffer)
                buffer = ''
            out.extend(split_big(section))
        else:
            if buffer and count_tokens(buffer + section) > CHUNK_MAX_TOKENS:
                out.append(buffer)
                buffer = ''
            buffer = section if not buffer else buffer + '\n\n' + section
            if count_tokens(buffer) >= CHUNK_MIN_TOKENS:
                out.append(buffer)
                buffer = ''
    if buffer:
        out.append(buffer)
    return merge_small(out)


def index_text(title, text):
    """Строка, которая реально уходит в BM25 и в эмбеддер. Заголовок статьи включаем,
    иначе чанк из середины статьи про FBO может не содержать слова FBO и не найтись."""
    return title + '\n' + text


# Sparse-индекс

_stemmer = snowball_stemmer('russian')


def tokenize(text):
    """Стеммер нужен из-за русской морфологии: BM25 сравнивает строки буквально,
    и без него запрос 'токена' не находит текст со словом 'токен'."""
    words = re.findall(r'\w+', text.lower())
    return _stemmer.stemWords(words)


class Pipeline:
    """Сборка пайплайна за один шаг. Дальше .search(query) и .ask(question)."""

    def __init__(self, gigachat_credentials=None, hf_token=None, index_dir=None):
        self.chunks = None
        self.bm25 = None
        self.embedder = None
        self.reranker = None
        self.chunk_embeddings = None
        self.giga = None
        self._gigachat_credentials = (
            gigachat_credentials
            if gigachat_credentials is not None
            else os.environ.get('GIGACHAT_CREDENTIALS', '').strip()
        )
        self._hf_token = hf_token if hf_token is not None else os.environ.get('HF_TOKEN')
        self._index_dir = index_dir or os.environ.get('INDEX_DIR', 'index')

    # Индекс на диске

    def _index_paths(self):
        return (
            os.path.join(self._index_dir, 'chunks.json'),
            os.path.join(self._index_dir, 'embeddings.npy'),
        )

    def index_exists(self):
        return all(os.path.exists(p) for p in self._index_paths())

    def _save_index(self):
        os.makedirs(self._index_dir, exist_ok=True)
        chunks_path, emb_path = self._index_paths()
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False)
        np.save(emb_path, self.chunk_embeddings)

    def _load_index(self):
        chunks_path, emb_path = self._index_paths()
        with open(chunks_path, encoding='utf-8') as f:
            self.chunks = json.load(f)
        self.chunk_embeddings = np.load(emb_path)

    def build(self, rebuild=False):
        """Собираем индекс. Если он уже лежит на диске, просто загружаем его."""
        if not rebuild and self.index_exists():
            self._load_index()
        else:
            collected = crawl()
            if len(collected) < MIN_ARTICLES:
                raise RuntimeError(
                    f'Собрано статей: {len(collected)}, ожидалось не меньше {MIN_ARTICLES}. '
                    'Скорее всего поменялась верстка сайта или сработала защита.'
                )
            articles = {a['url']: a for a in collected}
            chunks = []
            for url, art in articles.items():
                for piece in chunk_article(clean_markdown(art['markdown'])):
                    chunks.append({'text': piece, 'url': url, 'title': art['title']})
            self.chunks = chunks
            self._embed_chunks()
            self._save_index()

        self.bm25 = BM25Okapi([tokenize(index_text(c['title'], c['text']))
                               for c in self.chunks])
        if self.reranker is None:
            self.reranker = CrossEncoder(RERANK_MODEL, max_length=MODEL_WINDOW)
        if self._gigachat_credentials and self.giga is None:
            self.giga = GigaChat(
                credentials=self._gigachat_credentials,
                scope='GIGACHAT_API_PERS',
                model='GigaChat-2-Max',
                verify_ssl_certs=False,
            )

    def _embed_chunks(self):
        self.embedder = self._get_embedder()
        passages = ['passage: ' + index_text(c['title'], c['text']) for c in self.chunks]
        too_long = [p for p in passages if count_tokens(p) + 2 > MODEL_WINDOW]
        if too_long:
            raise RuntimeError(
                f'{len(too_long)} чанков не влезают в окно {MODEL_WINDOW} токенов, '
                'текст был бы молча обрезан при энкодинге.'
            )
        self.chunk_embeddings = self.embedder.encode(passages, normalize_embeddings=True)

    def _get_embedder(self):
        if self.embedder is None:
            self.embedder = SentenceTransformer(EMBED_MODEL, token=self._hf_token)
        return self.embedder

    # Поиск

    def search(self, query, k=5):
        """Две ступени. Полнота: BM25 и dense дают по CANDIDATES кандидатов, RRF
        сливает их в общий пул. Точность: кросс-энкодер переупорядочивает пул,
        видя вопрос и текст вместе. Порога нет, отсекается только хвост по k."""
        embedder = self._get_embedder()
        q_emb = embedder.encode('query: ' + query, normalize_embeddings=True)
        dense_top = np.argsort(self.chunk_embeddings @ q_emb)[::-1][:CANDIDATES]
        sparse_top = np.argsort(self.bm25.get_scores(tokenize(query)))[::-1][:CANDIDATES]

        rrf = {}
        for rank, idx in enumerate(dense_top):
            rrf[int(idx)] = rrf.get(int(idx), 0) + W_DENSE / (RRF_C + rank)
        for rank, idx in enumerate(sparse_top):
            rrf[int(idx)] = rrf.get(int(idx), 0) + W_SPARSE / (RRF_C + rank)

        candidates = sorted(rrf, key=rrf.get, reverse=True)
        scores = self.reranker.predict([(query, self.chunks[i]['text']) for i in candidates])

        results, per_url = [], {}
        for idx, score in sorted(zip(candidates, scores), key=lambda pair: -pair[1]):
            url = self.chunks[idx]['url']
            if per_url.get(url, 0) >= MAX_CHUNKS_PER_URL:
                continue
            per_url[url] = per_url.get(url, 0) + 1
            results.append({
                'text': self.chunks[idx]['text'],
                'url': url,
                'title': self.chunks[idx]['title'],
                'score': round(float(score), 3),
            })
            if len(results) == k:
                break
        return results

    # Агент

    @staticmethod
    def parse_step(content):
        """Разбираем ответ модели по протоколу. Маркер обязан открывать строку,
        подстрочная проверка ловила бы упоминание ANSWER внутри рассуждения.
        Возвращаем (thought, action, argument, used) где used это номера фрагментов."""
        thought, action, argument, used = '', None, '', []
        lines = content.splitlines()
        for i, raw in enumerate(lines):
            line = raw.strip()
            if line.startswith('THOUGHT:'):
                thought = line[len('THOUGHT:'):].strip()
            elif line.startswith('USED:'):
                used = [int(n) for n in re.findall(r'\d+', line[len('USED:'):])]
            elif action is None and line.startswith('SEARCH:'):
                action, argument = 'search', line[len('SEARCH:'):].strip()
            elif action is None and line.startswith('ANSWER:'):
                action = 'answer'
                argument = '\n'.join([line[len('ANSWER:'):].strip()] + lines[i + 1:]).strip()
        return thought, action, argument, used

    def ask(self, question):
        """ReAct-цикл. Возвращает словарь: ответ, источники и трассу шагов.
        Модель указывает номера использованных фрагментов строкой USED, а ссылки
        по этим номерам подставляет код, поэтому исказить url модель не может."""
        if self.giga is None:
            raise RuntimeError('GigaChat не настроен: задайте GIGACHAT_CREDENTIALS.')

        messages = [
            Messages(role=MessagesRole.SYSTEM, content=SYSTEM_PROMPT),
            Messages(role=MessagesRole.USER, content=question),
        ]
        trace, last_results, searched, format_retries = [], [], False, 0

        for _ in range(MAX_ITERS):
            resp = self.giga.chat(Chat(
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_ANSWER_TOKENS,
            ))
            content = resp.choices[0].message.content
            messages.append(Messages(role=MessagesRole.ASSISTANT, content=content))
            thought, action, argument, used = self.parse_step(content)

            # THOUGHT требуем кодом, а не только просьбой в промпте. Число попыток
            # ограничено, иначе спор о формате съест весь бюджет итераций
            if action and not thought and format_retries < MAX_FORMAT_RETRIES:
                format_retries += 1
                trace.append({'thought': '', 'action': 'thought_missing'})
                messages.append(Messages(
                    role=MessagesRole.USER,
                    content='Перед действием обязательна строка THOUGHT: <рассуждение>. '
                            'Повтори шаг целиком, начиная с THOUGHT.',
                ))
                continue

            if action == 'answer' and not searched:
                trace.append({'thought': thought, 'action': 'answer_rejected'})
                messages.append(Messages(
                    role=MessagesRole.USER,
                    content='Сначала выполни поиск по базе знаний. Ответь строкой SEARCH: <запрос>.',
                ))
                continue

            if action == 'answer':
                # номера фрагментов превращаем в ссылки здесь, а не доверяем модели
                sources = []
                for n in used:
                    if 1 <= n <= len(last_results):
                        url = last_results[n - 1]['url']
                        if url not in sources:
                            sources.append(url)
                trace.append({'thought': thought, 'action': 'answer', 'used': used})
                return {'answer': argument, 'sources': sources, 'trace': trace}

            if action == 'search':
                searched = True
                results = self.search(argument, k=5)
                last_results = results
                trace.append({'thought': thought, 'action': 'search',
                              'query': argument, 'found': len(results)})
                if results:
                    observation = '\n\n'.join(f'[{i}] {r["title"]}\n{r["text"]}'
                                              for i, r in enumerate(results, 1))
                else:
                    # порога релевантности нет, поэтому сюда попадаем только при
                    # пустом индексе. Это страховка, а не отсечение нерелевантного
                    observation = 'Ничего не найдено. Переформулируй запрос или ответь, что данных нет.'
                messages.append(Messages(role=MessagesRole.USER,
                                         content='РЕЗУЛЬТАТЫ ПОИСКА:\n' + observation))
                continue

            # протокол нарушен, напоминаем формат вместо того, чтобы отдавать сырой текст
            trace.append({'thought': thought, 'action': 'protocol_error'})
            messages.append(Messages(
                role=MessagesRole.USER,
                content='Нарушен формат. Ответь строкой SEARCH: <запрос> или ANSWER: <ответ>.',
            ))

        return {
            'answer': 'Не удалось собрать ответ за отведенное число шагов.',
            'sources': [],
            'trace': trace,
        }


def main():
    """python pipeline.py build - собрать индекс и положить на диск."""
    rebuild = len(sys.argv) > 1 and sys.argv[1] == 'build'
    p = Pipeline()
    t0 = time.time()
    p.build(rebuild=rebuild)
    print(f'чанков: {len(p.chunks)}, индекс в {p._index_dir}, {time.time() - t0:.1f} с')


if __name__ == '__main__':
    main()
