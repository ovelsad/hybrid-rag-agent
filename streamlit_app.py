"""
Streamlit-демо для гибридного RAG-агента.

Запуск:
    pip install -r requirements.txt
    python pipeline.py build          собрать индекс (один раз, несколько минут)
    streamlit run streamlit_app.py

Индекс лежит на диске, поэтому запуск идет секунды. Если индекса нет,
первый запуск соберет его сам.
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
    st.caption('Гибридный поиск с реранкингом и ReAct-агент на GigaChat')

    if not os.environ.get('GIGACHAT_CREDENTIALS', '').strip():
        st.error('Не задана переменная окружения GIGACHAT_CREDENTIALS. См. README.')
        st.stop()

    p = get_pipeline()
    st.success(f'Сервис готов. Чанков в индексе: {len(p.chunks)}.')

    question = st.text_input(
        'Вопрос',
        placeholder='Например: какое время жизни у токена авторизации?',
    )
    if st.button('Спросить', type='primary') and question.strip():
        with st.spinner('Думаю...'):
            try:
                out = p.ask(question.strip())
            except Exception as e:
                st.error(f'Ошибка: {e}')
                return

        st.markdown(out['answer'])

        # Источники подставляет код из метаданных найденных чанков, не модель
        if out['sources']:
            st.subheader('Источники')
            for url in out['sources']:
                st.markdown(f'- {url}')
        else:
            st.info('В базе знаний ничего подходящего не нашлось.')

        with st.expander('Как агент рассуждал'):
            for i, step in enumerate(out['trace'], 1):
                if step.get('thought'):
                    st.markdown(f'**{i}. THOUGHT:** {step["thought"]}')
                if step['action'] == 'search':
                    st.markdown(f'**{i}. SEARCH:** `{step["query"]}` '
                                f'-> найдено фрагментов: {step["found"]}')
                elif step['action'] == 'answer':
                    used = step.get('used') or []
                    st.markdown(f'**{i}. ANSWER**, использованы фрагменты: '
                                f'{used if used else "ни одного"}')
                elif step['action'] == 'answer_rejected':
                    st.markdown(f'**{i}.** попытка ответить без поиска, отклонена')
                elif step['action'] == 'thought_missing':
                    st.markdown(f'**{i}.** шаг без THOUGHT, отклонен')
                elif step['action'] == 'protocol_error':
                    st.markdown(f'**{i}.** нарушен формат протокола, повтор')


if __name__ == '__main__':
    main()
