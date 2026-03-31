from app.services.generation_service import GenerationService
from app.services.refactor_service import RefactorService


def test_parse_code_and_notes():
    raw = 'CODE:\nSELECT 1\nNOTES:\n- n1\n- n2'
    code, notes = GenerationService.parse_code_and_notes(raw)
    assert code == 'SELECT 1'
    assert notes == ['n1', 'n2']


def test_parse_refactor():
    raw = 'CODE:\nSELECT 1\nIMPROVEMENTS:\n- i1'
    code, improvements = RefactorService.parse_refactor(raw)
    assert code == 'SELECT 1'
    assert improvements == ['i1']
