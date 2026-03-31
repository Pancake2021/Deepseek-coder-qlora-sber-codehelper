import os

import requests
import streamlit as st

API_URL = os.getenv('API_URL', 'http://localhost:8000')

st.set_page_config(page_title='Audit Code Assistant', layout='wide')
st.title('Audit Code Assistant (MVP)')

mode_map = {
    'SQL': 'sql',
    'PySpark': 'pyspark',
    'Explain': 'explain',
    'Refactor': 'refactor',
}
mode_label = st.selectbox('Mode', list(mode_map.keys()))
mode = mode_map[mode_label]
domain = st.text_input('Domain (optional)', value='retail')

if mode in {'sql', 'pyspark'}:
    text = st.text_area('Task description', height=180)
else:
    text = st.text_area('Code', height=220)

if st.button('Run'):
    try:
        if mode in {'sql', 'pyspark'}:
            payload = {
                'mode': mode,
                'user_query': text,
                'domain': domain or None,
                'use_retrieval': True,
                'max_examples': 2,
            }
            response = requests.post(f'{API_URL}/generate', json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            st.subheader('Generated code')
            st.code(data.get('generated_code', ''), language=mode)
            st.subheader('Notes')
            for note in data.get('notes', []):
                st.write(f'- {note}')
            st.caption(f"Used tables: {', '.join(data.get('used_tables', [])) or '-'}")
            st.caption(f"Used examples: {', '.join(data.get('used_examples', [])) or '-'}")
        elif mode == 'explain':
            payload = {'mode': 'sql', 'code': text}
            response = requests.post(f'{API_URL}/explain', json=payload, timeout=60)
            response.raise_for_status()
            st.subheader('Explanation')
            st.write(response.json().get('explanation', ''))
        else:
            payload = {'mode': 'sql', 'code': text}
            response = requests.post(f'{API_URL}/refactor', json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            st.subheader('Refactored code')
            st.code(data.get('refactored_code', ''), language='sql')
            st.subheader('Improvements')
            for item in data.get('improvements', []):
                st.write(f'- {item}')
    except Exception as exc:
        st.error(f'Request failed: {exc}')
