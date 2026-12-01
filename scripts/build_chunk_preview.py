#!/usr/bin/env python3
"""Engineering preview only: construct lossless raw chunks from saved boundaries."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

MODELS = ('alif', 'lif', 'gru')
POLICY = 'raw_boundary_preview_v1'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source_lines(raw):
    physical = raw.splitlines(keepends=True)
    nonempty = []
    for number, line in enumerate(physical, 1):
        body = line[:-2] if line.endswith(b'\r\n') else line[:-1] if line.endswith((b'\n', b'\r')) else line
        if body.decode('utf-8', errors='strict').strip():
            nonempty.append({'physical_line_number': number, 'source_line_sha256': sha(body)})
    return physical, nonempty


def construct(raw, prediction, summary, count_tokens):
    physical, units = source_lines(raw)
    doc = summary['document']
    if sha(raw) != doc['sha256'] or prediction['document_sha256'] != doc['sha256'] or prediction['document_id'] != doc['document_id']:
        raise ValueError('Document identity/hash mismatch')
    if prediction['source_unit_definition'] != 'PROVISIONAL_NONEMPTY_PHYSICAL_TEXT_LINES':
        raise ValueError('Unsupported source-unit rule')
    if len(units) != doc['num_nonempty_lines'] or len(units)-1 != doc['num_transitions'] or not units:
        raise ValueError('Source unit count mismatch')
    saved = prediction['source_lines']
    if len(saved) != len(units) or any(any(row[k] != unit[k] for k in unit) for row, unit in zip(saved, units)):
        raise ValueError('Saved line alignment/hash mismatch')
    rows = prediction['transitions']
    if any(r['model'] not in MODELS for r in rows):
        raise ValueError('Unknown model')
    results = {}
    for model in MODELS:
        transitions = sorted((r for r in rows if r['model'] == model), key=lambda r: r['transition_index'])
        model_report = summary['models'][model]
        threshold = model_report['threshold']
        if len(transitions) != len(units)-1 or len(transitions) != model_report['num_logits']:
            raise ValueError(f'{model}: transition count mismatch')
        boundaries = []
        for i, row in enumerate(transitions):
            p = row['probability']
            if (row['transition_index'] != i or row['left_physical_line'] != units[i]['physical_line_number']
                    or row['right_physical_line'] != units[i+1]['physical_line_number']
                    or not math.isfinite(p) or not 0 <= p <= 1 or row['threshold'] != threshold
                    or type(row['predicted_boundary']) is not bool or row['predicted_boundary'] != (p >= threshold)):
                raise ValueError(f'{model}: invalid transition {i}')
            if row['predicted_boundary']:
                boundaries.append(row)
        if len(boundaries) != model_report['num_predicted_boundaries']:
            raise ValueError(f'{model}: boundary count mismatch')
        # A boundary is immediately after the left physical line. Blank lines
        # between two nonempty units belong to the next chunk. Preserve all bytes,
        # including leading/trailing blank lines and original line endings.
        cuts = [0] + [r['left_physical_line'] for r in boundaries] + [len(physical)]
        chunks = []
        for j, (start, end) in enumerate(zip(cuts, cuts[1:])):
            content = b''.join(physical[start:end])
            text = content.decode('utf-8', errors='strict')
            token_count = count_tokens(text)
            chunks.append({'chunk_id': f"{doc['document_id']}:{model}:{j:04d}", 'document_id': doc['document_id'],
                           'document_sha256': doc['sha256'], 'chunk_sha256': sha(content), 'model': model,
                           'policy': POLICY, 'start_physical_line': start+1, 'end_physical_line': end,
                           'nonempty_lines': sum(start < u['physical_line_number'] <= end for u in units),
                           'text': text, 'token_count_with_special_tokens': token_count,
                           'over_512_tokens_diagnostic_only': token_count > 512,
                           'threshold': threshold, 'checkpoint_sha256': summary['model_artifacts'][model]['checkpoint_sha256'],
                           'start_boundary': boundaries[j-1] if j else None,
                           'end_boundary': boundaries[j] if j < len(boundaries) else None})
        if b''.join(c['text'].encode('utf-8') for c in chunks) != raw:
            raise ValueError(f'{model}: lossless reconstruction failed')
        results[model] = chunks
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', required=True, type=Path)
    parser.add_argument('--archive', type=Path, help='Override archive location (hash must match run)')
    args = parser.parse_args()
    summary_path = args.summary.resolve()
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes)
    if summary['status'] != 'ENGINEERING_PREVIEW_EXECUTED' or summary['benchmark_eligible'] is not False:
        raise SystemExit('Only engineering preview runs are supported')
    archive = args.archive or Path(summary['dataset']['archive_path'])
    if sha(archive.read_bytes()) != summary['dataset']['archive_sha256']:
        raise SystemExit('Archive differs from inference run')
    prediction_path = summary_path.parent / Path(summary['outputs']['predictions_path']).name
    prediction_bytes = prediction_path.read_bytes()
    if sha(prediction_bytes) != summary['outputs']['predictions_sha256']:
        raise SystemExit('Predictions hash mismatch')
    prediction = json.loads(prediction_bytes)
    with ZipFile(archive) as z:
        raw = z.read('dataset/docs/HiCBench/' + summary['document']['filename'])
    # No BGE weights loaded. Count full chunk tokens without truncation.
    from transformers import AutoTokenizer
    snapshot = Path(summary['embedding']['snapshot_path'])
    for name in ('tokenizer.json', 'sentencepiece.bpe.model'):
        if sha((snapshot / name).read_bytes()) != summary['embedding']['verified_file_sha256'][name]:
            raise SystemExit(f'Tokenizer hash mismatch: {name}')
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, use_fast=True)
    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))
    results = construct(raw, prediction, summary, count_tokens)
    out = Path(tempfile.mkdtemp(prefix='chunk_preview_', dir=summary_path.parent))
    report = {'status': 'CHUNK_PREVIEW_EXECUTED', 'benchmark_eligible': False,
              'phase2_acceptance': summary['phase2_acceptance'], 'policy': POLICY,
              'source_summary_sha256': sha(summary_bytes), 'predictions_sha256': sha(prediction_bytes),
              'document_sha256': sha(raw), 'models': {},
              'notes': 'Raw boundary splits only; no min/max enforcement, merging, retrieval or quality claims. Full chunk text stays local.'}
    for model, chunks in results.items():
        target = out / f'{model}_chunks.jsonl'
        with target.open('x', encoding='utf-8', newline='\n') as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False, allow_nan=False)+'\n')
        counts = [c['token_count_with_special_tokens'] for c in chunks]
        report['models'][model] = {'chunks': len(chunks), 'lossless_reconstruction': True,
            'min_tokens': min(counts), 'max_tokens': max(counts), 'mean_tokens': sum(counts)/len(counts),
            'chunks_over_512_tokens_diagnostic_only': sum(n > 512 for n in counts),
            'file': target.name, 'sha256': sha(target.read_bytes())}
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    print('REPORT:', out/'summary.json')

if __name__ == '__main__':
    main()
