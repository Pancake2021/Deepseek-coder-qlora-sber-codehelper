from app.llm.prompts import build_explain_prompt, build_generation_prompt, build_refactor_prompt
from app.retrieval.schemas import CatalogColumn, CatalogTable, ExampleRecord


def test_build_generation_prompt_contains_sections():
    tables = [
        CatalogTable(
            table_name='transactions',
            domain='retail',
            description='trx',
            columns=[CatalogColumn(name='client_id', type='string', description='id')],
            notes=['status = SUCCESS'],
        )
    ]
    examples = [ExampleRecord(id='ex_1', mode='sql', domain='retail', instruction='instr', code='SELECT 1')]
    prompt = build_generation_prompt('sql', 'find clients', tables, examples)
    assert 'Релевантные таблицы' in prompt
    assert 'Примеры' in prompt
    assert 'CODE:' in prompt


def test_build_explain_and_refactor_prompt():
    explain_prompt = build_explain_prompt('sql', 'SELECT 1')
    refactor_prompt = build_refactor_prompt('sql', 'select 1')
    assert 'EXPLANATION:' in explain_prompt
    assert 'IMPROVEMENTS:' in refactor_prompt
