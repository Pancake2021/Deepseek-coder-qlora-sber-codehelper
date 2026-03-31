def test_explain_sql(client):
    payload = {'mode': 'sql', 'code': 'SELECT client_id, COUNT(*) FROM transactions GROUP BY client_id'}
    response = client.post('/explain', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'ok'
    assert data['explanation']
