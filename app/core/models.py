from enum import Enum


class GenerationMode(str, Enum):
    sql = 'sql'
    pyspark = 'pyspark'


class CodeMode(str, Enum):
    sql = 'sql'
    pyspark = 'pyspark'


class AssistantTask(str, Enum):
    generate = 'generate'
    explain = 'explain'
    refactor = 'refactor'
