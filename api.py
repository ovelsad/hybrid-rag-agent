"""
FastAPI-сервис для гибридного RAG-агента.

Запуск локально:
    pip install -r requirements.txt
    python pipeline.py build          собрать индекс (один раз, несколько минут)
    uvicorn api:app --host 0.0.0.0 --port 8000

Эндпоинты:
    GET  /health         состояние сервиса
    POST /search         {query, k=5}    топ-K фрагментов из базы знаний
    POST /ask            {question}      ответ агента плюс список источников

Индекс собирается до того, как uvicorn начинает принимать соединения, поэтому
любой дошедший запрос обслуживается полностью готовым сервисом.

Вся логика лежит в pipeline.py, тут только HTTP-обертка.
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from pipeline import Pipeline

logger = logging.getLogger('api')

pipeline = Pipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get('GIGACHAT_CREDENTIALS', '').strip():
        raise RuntimeError('Переменная окружения GIGACHAT_CREDENTIALS не задана')
    if not pipeline.index_exists():
        logger.warning('индекса на диске нет, собираю с нуля, это займет несколько минут')
    pipeline.build()
    logger.info('индекс готов, чанков: %d', len(pipeline.chunks))
    yield


app = FastAPI(title='Hybrid RAG Agent', version='2.0', lifespan=lifespan)


def check_api_key(x_api_key: str = Header(default='')):
    """Ключ проверяется, только если задана переменная окружения API_KEY.
    Не задана - сервис открыт, как раньше."""
    expected = os.environ.get('API_KEY', '').strip()
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail='invalid api key')


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


@app.get('/health')
def health():
    return {'status': 'ok', 'chunks': len(pipeline.chunks)}


@app.post('/search', dependencies=[Depends(check_api_key)])
def search(req: SearchRequest):
    """Чистый ретривер, без LLM. Пустой список результатов это валидный ответ:
    значит порог релевантности не пройден и в базе ничего подходящего нет."""
    try:
        return {'results': pipeline.search(req.query, k=req.k)}
    except Exception:
        logger.exception('search failed')
        raise HTTPException(status_code=500, detail='internal error')


@app.post('/ask', dependencies=[Depends(check_api_key)])
def ask(req: AskRequest):
    """Ответ агента. Источники собирает код из метаданных найденных чанков,
    модель их не пишет и исказить не может."""
    try:
        return pipeline.ask(req.question)
    except Exception:
        logger.exception('ask failed')
        raise HTTPException(status_code=500, detail='internal error')
