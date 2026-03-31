from app.retrieval.schemas import CatalogColumn, CatalogTable, ExampleRecord
from app.retrieval.search import search_examples, search_tables


def test_search_tables_domain_priority():
    tables = [
        CatalogTable(
            table_name='transactions',
            domain='retail',
            description='transaction operations',
            columns=[CatalogColumn(name='client_id', type='string', description='client')],
            notes=[],
        ),
        CatalogTable(
            table_name='audit_events',
            domain='audit',
            description='audit event log',
            columns=[CatalogColumn(name='event_id', type='string', description='event')],
            notes=[],
        ),
    ]
    result = search_tables('найди транзакции клиентов', tables, domain='retail', top_k=1)
    assert result[0].table_name == 'transactions'


def test_search_examples_mode_filter():
    examples = [
        ExampleRecord(id='1', mode='sql', domain='retail', instruction='count transactions', code='SELECT 1'),
        ExampleRecord(id='2', mode='pyspark', domain='retail', instruction='count transactions', code='df.count()'),
    ]
    result = search_examples('count transactions', examples, mode='sql', domain='retail', top_k=2)
    assert len(result) == 1
    assert result[0].mode == 'sql'
