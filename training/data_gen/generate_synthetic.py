import argparse
import json
import random
from pathlib import Path

MODES = ['sql', 'pyspark', 'explain', 'refactor']

SQL_INSTRUCTIONS = [
    'Найти клиентов с более чем {n} успешными транзакциями за последние {d} дней',
    'Посчитать сумму транзакций по сегментам за последние {d} дней',
    'Вывести клиентов без операций за последние {d} дней',
]

PYSPARK_INSTRUCTIONS = [
    'Построить витрину активности клиентов за {d} дней',
    'Сформировать агрегацию по транзакциям и региону',
    'Подготовить датафрейм с фильтрацией успешных операций',
]

EXPLAIN_CODES = [
    "SELECT client_id, COUNT(*) FROM transactions GROUP BY client_id",
    "SELECT entity_id, COUNT(*) FROM audit_events WHERE event_type = 'ALERT' GROUP BY entity_id",
]

REFACTOR_CODES = [
    'select * from t1 join t2 on t1.id=t2.id',
    "select client_id,count(*) c from transactions where status='SUCCESS' group by client_id",
]

EDGE_INSTRUCTIONS = [
    'Сформируй запрос, но явно отметь, что колонка {missing_col} отсутствует в контексте',
    'Подготовь код и укажи предположение при неоднозначном ключе join',
    'Сгенерируй вариант с конфликтующими фильтрами и добавь риск в notes',
]


def build_record(i: int, mode: str, domain: str, edge: bool) -> dict:
    if edge:
        missing_col = random.choice(['income', 'merchant_category', 'channel'])
        instruction = random.choice(EDGE_INSTRUCTIONS).format(missing_col=missing_col)
        if mode in {'sql', 'pyspark'}:
            target = (
                "-- NOTE: context is incomplete\n"
                f"-- Assumption: use fallback logic without {missing_col}\n"
                "SELECT client_id, COUNT(*) AS cnt\n"
                "FROM transactions\n"
                "GROUP BY client_id"
            )
            context = {
                'tables': ['transactions'],
                'issues': ['missing_column', 'ambiguous_join', 'conflicting_filters'],
            }
        elif mode == 'explain':
            target = (
                'Код выполняет агрегацию, но использует неполный контекст. '
                'Риски: отсутствующие поля и неоднозначные условия join.'
            )
            context = {'code': random.choice(EXPLAIN_CODES), 'issues': ['missing metadata']}
        else:
            target = (
                "SELECT client_id, COUNT(*) AS cnt\n"
                "FROM transactions\n"
                "GROUP BY client_id\n"
                "-- assumption preserved and readability improved"
            )
            context = {'code': random.choice(REFACTOR_CODES), 'issues': ['semantics-risk']}
    elif mode == 'sql':
        n = random.choice([3, 5, 10])
        d = random.choice([30, 60, 90])
        instruction = random.choice(SQL_INSTRUCTIONS).format(n=n, d=d)
        target = (
            "WITH src AS (SELECT client_id FROM transactions WHERE status = 'SUCCESS' "
            f"AND trx_dt >= CURRENT_DATE - INTERVAL '{d} day') "
            "SELECT client_id, COUNT(*) AS trx_cnt FROM src GROUP BY client_id"
        )
        context = {'tables': ['transactions', 'clients'], 'days': d}
    elif mode == 'pyspark':
        d = random.choice([30, 60, 90])
        instruction = random.choice(PYSPARK_INSTRUCTIONS).format(d=d)
        target = (
            "trx = spark.table('transactions').filter(F.col('trx_dt') >= F.date_sub(F.current_date(), {d}))\n"
            "result = trx.groupBy('client_id').agg(F.count('*').alias('trx_cnt'))"
        ).format(d=d)
        context = {'tables': ['transactions', 'clients'], 'days': d}
    elif mode == 'explain':
        code = random.choice(EXPLAIN_CODES)
        instruction = 'Объясни SQL код'
        target = 'Код агрегирует данные и возвращает количество записей по ключу. Проверьте полноту фильтров.'
        context = {'code': code}
    else:
        code = random.choice(REFACTOR_CODES)
        instruction = 'Сделай рефакторинг SQL кода без изменения логики'
        target = 'SELECT t1.*\nFROM t1\nJOIN t2 ON t1.id = t2.id\n-- improved readability'
        context = {'code': code}

    return {
        'id': f'synth_{i:05d}',
        'mode': mode,
        'domain': domain,
        'instruction': instruction,
        'context': context,
        'target': target,
        'metadata': {'synthetic': True},
    }


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='training/datasets')
    parser.add_argument('--size', type=int, default=200)
    parser.add_argument('--edge-ratio', type=float, default=0.2, help='Share of edge/negative samples')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    domains = ['retail', 'risk', 'audit']

    items = []
    for i in range(args.size):
        mode = random.choice(MODES)
        domain = random.choice(domains)
        is_edge = random.random() < args.edge_ratio
        items.append(build_record(i=i, mode=mode, domain=domain, edge=is_edge))
    random.shuffle(items)

    train_cut = int(len(items) * 0.8)
    val_cut = int(len(items) * 0.9)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / 'train.jsonl', items[:train_cut])
    write_jsonl(out_dir / 'val.jsonl', items[train_cut:val_cut])
    write_jsonl(out_dir / 'test.jsonl', items[val_cut:])
    print(f'Synthetic dataset saved to: {out_dir}')


if __name__ == '__main__':
    main()
