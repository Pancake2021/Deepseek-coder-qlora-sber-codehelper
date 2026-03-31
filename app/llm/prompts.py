from app.retrieval.schemas import CatalogTable, ExampleRecord


def _render_tables(tables: list[CatalogTable]) -> str:
    if not tables:
        return 'Нет найденных таблиц.'
    lines: list[str] = []
    for table in tables:
        columns = ', '.join([f"{c.name}:{c.type}" for c in table.columns])
        notes = '; '.join(table.notes) if table.notes else '-'
        lines.append(
            f"- {table.table_name} [{table.domain}]\\n"
            f"  description: {table.description}\\n"
            f"  columns: {columns}\\n"
            f"  notes: {notes}"
        )
    return '\n'.join(lines)


def _render_examples(examples: list[ExampleRecord]) -> str:
    if not examples:
        return 'Нет найденных примеров.'
    return '\n\n'.join([f"[{ex.id}] {ex.instruction}\\n{ex.code}" for ex in examples])


def build_generation_prompt(
    mode: str,
    user_query: str,
    tables: list[CatalogTable],
    examples: list[ExampleRecord],
) -> str:
    language = 'SQL' if mode == 'sql' else 'PySpark'
    return f"""
Ты внутренний кодовый ассистент для аналитиков аудита банка.
Сгенерируй {language} по задаче пользователя.

Задача:
{user_query}

Релевантные таблицы:
{_render_tables(tables)}

Примеры:
{_render_examples(examples)}

Правила:
- Используй только таблицы и поля из контекста.
- Если данных не хватает, явно укажи предположения в NOTES.
- Для SQL при необходимости используй CTE.
- Для PySpark используй понятный каркас: spark.table/join/filter/groupBy/agg/withColumn/save.
- Верни ответ строго в формате:
CODE:\n<код>
NOTES:\n- note 1
- note 2
""".strip()


def build_explain_prompt(mode: str, code: str) -> str:
    return f"""
Ты внутренний кодовый ассистент аудита.
Кратко объясни следующий {mode.upper()} код.

Код:
{code}

Формат ответа:
EXPLANATION:\n<2-6 предложений>
RISKS:\n- risk/assumption 1
- risk/assumption 2
""".strip()


def build_refactor_prompt(mode: str, code: str) -> str:
    return f"""
Ты внутренний кодовый ассистент аудита.
Сделай рефакторинг {mode.upper()} кода, сохраняя исходную логику.

Код:
{code}

Требования:
- Улучши читаемость и структуру.
- Добавь осмысленные алиасы/CTE (если применимо).
- Не меняй семантику.

Формат ответа:
CODE:\n<refactored code>
IMPROVEMENTS:\n- improvement 1
- improvement 2
""".strip()
