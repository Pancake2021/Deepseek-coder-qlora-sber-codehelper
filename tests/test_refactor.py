def test_refactor_sql(client):
    payload = {'mode': 'sql', 'code': 'select * from t1 join t2 on t1.id=t2.id'}
    response = client.post('/refactor', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'ok'
    assert data['refactored_code']
    assert isinstance(data['improvements'], list)
