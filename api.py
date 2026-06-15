"""
FastAPI-сервис для гибридного RAG-агента.

Запуск локально:
    pip install -r requirements.txt
    export GIGACHAT_CREDENTIALS=<твой ключ>
    uvicorn api:app --host 0.0.0.0 --port 8000

Эндпоинты:
    GET  /health         состояние сервиса
    POST /search         {query, k=5}    топ-K фрагментов из базы знаний
    POST /ask            {question}      ответ агента со ссылками на источники

Вся логика лежит в pipeline.py, тут только HTTP-обертка.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from pipeline import Pipeline


pipeline = Pipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get('GIGACHAT_CREDENTIALS', '').strip():
        raise RuntimeError('Переменная окружения GIGACHAT_CREDENTIALS не задана')
    pipeline.build()
    yield


app = FastAPI(title='Hybrid RAG Agent', version='1.0', lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


class SearchRequest(BaseModel):
    query: str
    k: int = 5


@app.get('/health')
def health():
    ready = pipeline.chunks is not None
    return {
        'status': 'ok' if ready else 'building',
        'chunks': len(pipeline.chunks) if ready else 0,
    }


@app.post('/search')
def search(req: SearchRequest):
    if pipeline.chunks is None:
        raise HTTPException(status_code=503, detail='pipeline not ready')
    return {'results': pipeline.search(req.query, k=req.k)}


@app.post('/ask')
def ask(req: AskRequest):
    if pipeline.giga is None:
        raise HTTPException(status_code=503, detail='agent not ready')
    try:
        return {'answer': pipeline.ask(req.question)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
