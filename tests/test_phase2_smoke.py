import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "phase2_real_data_smoke.py"
SPEC = importlib.util.spec_from_file_location("phase2_real_data_smoke", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)

extract_nonempty_physical_lines = MODULE.extract_nonempty_physical_lines
score_summary = MODULE.score_summary


def test_extract_nonempty_physical_lines_preserves_physical_numbers_and_unicode():
    raw = "First line\r\n   \r\nمرحبا بالعالم\nLast line".encode("utf-8")
    lines = extract_nonempty_physical_lines(raw)

    assert [item["physical_line_number"] for item in lines] == [1, 3, 4]
    assert [item["text"] for item in lines] == [
        "First line",
        "مرحبا بالعالم",
        "Last line",
    ]
    assert all(len(item["source_line_sha256"]) == 64 for item in lines)


def test_extract_nonempty_physical_lines_empty_input():
    assert extract_nonempty_physical_lines(b"") == []


def test_extract_nonempty_physical_lines_does_not_trim_content():
    lines = extract_nonempty_physical_lines(b"  keep surrounding spaces  \n")
    assert lines[0]["text"] == "  keep surrounding spaces  "


def test_score_summary_empty():
    assert score_summary([]) == {
        "min": None,
        "mean": None,
        "median": None,
        "max": None,
    }


def test_score_summary_even_and_odd():
    assert score_summary([1.0, 3.0]) == {
        "min": 1.0,
        "mean": 2.0,
        "median": 2.0,
        "max": 3.0,
    }
    assert score_summary([1.0, 2.0, 3.0]) == {
        "min": 1.0,
        "mean": 2.0,
        "median": 2.0,
        "max": 3.0,
    }


def test_original_archive_gate_rejects_unverified_archive(tmp_path):
    import pytest
    p = tmp_path / 'candidate.zip'
    p.write_bytes(b'not the original archive')
    with pytest.raises(SystemExit, match='BLOCKED: original HiCBench'):
        MODULE.verify_original_archive(p)


def test_original_archive_gate_accepts_matching_hash(tmp_path, monkeypatch):
    p = tmp_path / 'original.zip'
    p.write_bytes(b'fixture archive')
    monkeypatch.setattr(MODULE, 'EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256', MODULE.sha256_file(p))
    MODULE.verify_original_archive(p)


def test_engineering_preview_accepts_only_pinned_inputs(tmp_path, monkeypatch):
    import pytest
    archive = tmp_path / 'archive.zip'
    report = tmp_path / 'report.json'
    archive.write_bytes(b'fixture archive')
    report.write_bytes(b'fixture report')
    monkeypatch.setattr(MODULE, 'AUDITED_BUNDLE_SHA256', MODULE.sha256_file(archive))
    monkeypatch.setattr(MODULE, 'AUDITED_SOURCE_REPORT_SHA256', MODULE.sha256_file(report))
    MODULE.authorize_dataset(archive, report, True)
    with pytest.raises(SystemExit, match='BLOCKED: original HiCBench'):
        MODULE.authorize_dataset(archive, report, False)
    archive.write_bytes(b'changed')
    with pytest.raises(SystemExit, match='exact previously audited bundle'):
        MODULE.authorize_dataset(archive, report, True)


def test_preview_rejects_changed_audit(tmp_path, monkeypatch):
    import pytest
    archive = tmp_path / 'archive.zip'
    report = tmp_path / 'report.json'
    archive.write_bytes(b'fixture archive')
    report.write_bytes(b'changed report')
    monkeypatch.setattr(MODULE, 'AUDITED_BUNDLE_SHA256', MODULE.sha256_file(archive))
    with pytest.raises(SystemExit, match='previously recorded source-audit report'):
        MODULE.authorize_dataset(archive, report, True)


def test_boundary_execution_retains_logits_and_transition_count():
    import torch
    from neurochunk.models import BoundaryALIF, BoundaryGRU
    torch.manual_seed(0)
    cfg = dict(hidden=4, tau_membrane_lines=3, tau_adaptation_lines=10,
               base_threshold=.1, adaptation_gain=.15, surrogate_slope=5)
    models = {'alif': BoundaryALIF(cfg).eval(),
              'lif': BoundaryALIF(dict(cfg, adaptation_gain=0.)).eval(),
              'gru': BoundaryGRU(4).eval()}
    metadata = {name: {'threshold': .5} for name in models}
    vectors = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)
    result, rows, _ = MODULE.run_boundary_models(vectors, models, metadata, torch.device('cpu'))
    assert len(rows) == 9
    for name in models:
        assert result[name]['num_logits'] == 3
        r = [x for x in rows if x['model'] == name]
        assert [x['transition_index'] for x in r] == [0,1,2]
        assert all(abs(torch.sigmoid(torch.tensor(x['logit'])).item()-x['probability']) < 1e-6 for x in r)


def test_local_encoder_loader_strictly_loads_pinned_tensor_fixture(tmp_path, monkeypatch):
    import sys, types, torch, pytest
    from torch import nn
    weight = tmp_path / 'pytorch_model.bin'
    original = nn.Linear(3, 2)
    torch.save(original.state_dict(), weight)
    monkeypatch.setattr(MODULE, 'AUDITED_BGE_FILES', {weight.name: MODULE.sha256_file(weight)})
    mock = types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
        AutoModel=types.SimpleNamespace(from_config=lambda cfg: nn.Linear(3, 2)),
    )
    monkeypatch.setitem(sys.modules, 'transformers', mock)
    model = MODULE.load_local_encoder(tmp_path, torch.device('cpu'))
    assert torch.equal(model.weight, original.weight)
    assert torch.equal(model.bias, original.bias)
    assert not model.training
    weight.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='hash mismatch'):
        MODULE.load_local_encoder(tmp_path, torch.device('cpu'))
