def test_generate_sql(client):
    payload = {
        'mode': 'sql',
        'user_query': 'Найди клиентов с более чем 3 успешными транзакциями за последние 30 дней',
        'domain': 'retail',
        'use_retrieval': True,
        'max_examples': 2,
    }
    response = client.post('/generate', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'ok'
    assert data['mode'] == 'sql'
    assert data['generated_code']
    assert 'used_tables' in data
    assert 'used_examples' in data
