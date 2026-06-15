"""
Streamlit-демо для гибридного RAG-агента.

Запуск:
    pip install -r requirements.txt
    export GIGACHAT_CREDENTIALS=<твой ключ>
    streamlit run streamlit_app.py

Первый запуск собирает индекс (несколько минут, время плавает), потом запросы идут мгновенно.
Вся логика лежит в pipeline.py, тут только UI.
"""

import os

import streamlit as st

from pipeline import Pipeline


@st.cache_resource(show_spinner='Готовлю базу знаний...')
def get_pipeline():
    p = Pipeline()
    p.build()
    return p


def main():
    st.set_page_config(page_title='Hybrid RAG Agent', layout='wide')
    st.title('Гибридный RAG-агент')
    st.caption('Поиск по публичной базе знаний и ReAct-агент на GigaChat')

    if not os.environ.get('GIGACHAT_CREDENTIALS', '').strip():
        st.error('Не задана переменная окружения GIGACHAT_CREDENTIALS. См. README.')
        st.stop()

    p = get_pipeline()
    st.success('Сервис готов отвечать на вопросы по базе знаний.')

    question = st.text_input(
        'Вопрос',
        placeholder='Например: какое время жизни у токена авторизации?',
    )
    if st.button('Спросить', type='primary') and question.strip():
        with st.spinner('Думаю...'):
            try:
                answer = p.ask(question.strip())
                st.markdown(answer)
            except Exception as e:
                st.error(f'Ошибка: {e}')


if __name__ == '__main__':
    main()
