from fastapi.testclient import TestClient
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.main import app


client = TestClient(app)


def main() -> None:
    health = client.get('/health')
    assert health.status_code == 200

    payload = {
        'mode': 'sql',
        'user_query': 'Найди клиентов с более чем 3 успешными транзакциями за 30 дней',
        'domain': 'retail',
        'use_retrieval': True,
        'max_examples': 2,
    }
    response = client.post('/generate', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'ok'
    assert data['generated_code']
    print('Smoke test passed')


if __name__ == '__main__':
    main()
