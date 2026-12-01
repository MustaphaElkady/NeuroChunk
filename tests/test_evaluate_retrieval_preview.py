import sys
from pathlib import Path
import pytest

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent/'scripts' if (root.parent/'scripts'/'evaluate_retrieval_preview.py').exists() else root))
from evaluate_retrieval_preview import evidence_score, pack_context


def test_character_weighted_recall():
    r = evidence_score(['alpha', 'beta gamma'], 'Alpha!')
    assert r['evidence_recall'] == 5/15
    assert r['matched_evidences'] == 1


def test_empty_normalized_evidence_is_reported():
    r = evidence_score(['.', 'alpha'], '')
    assert r['empty_normalized_evidences'] == 1
    assert r['evidence_recall'] == 1/6


def test_invalid_evidence():
    with pytest.raises(ValueError):
        evidence_score([], 'text')


def test_budget_skips_without_truncation():
    chunks = [{'chunk_id': 'a', 'text': '123456789'}, {'chunk_id': 'b', 'text': 'abc'}, {'chunk_id': 'c', 'text': 'de'}]
    ranking = [{'chunk_id': x} for x in 'abc']
    context, selected, skipped, n = pack_context(ranking, chunks, len, 7)
    assert context == 'abc\n\nde'
    assert selected == ['b', 'c'] and skipped == ['a'] and n == 7


def test_budget_counts_join_separator():
    chunks = [{'chunk_id': 'a', 'text': 'abc'}, {'chunk_id': 'b', 'text': 'def'}]
    context, selected, skipped, n = pack_context([{'chunk_id': x} for x in 'ab'], chunks, len, 6)
    assert context == 'abc' and n == 3 and skipped == ['b']
