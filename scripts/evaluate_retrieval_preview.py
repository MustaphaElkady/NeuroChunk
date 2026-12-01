#!/usr/bin/env python3
"""Evaluate all original questions of one document using saved preview indexes.
Engineering diagnostic only, not the frozen FC200 protocol.
"""
import argparse
import json
import math
import re
import string
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from retrieval_preview import MODELS, sha, load_chunks, windows, rank_parents, embed


def normalize_answer(s):
    s = ''.join(c for c in str(s).lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def evidence_score(evidences, context):
    """Archived-metric-style diagnostic; retain empty normalized evidence behavior."""
    if not isinstance(evidences, list) or not evidences or any(not isinstance(e, str) for e in evidences):
        raise ValueError('Missing or invalid evidence list')
    hyp = normalize_answer(context)
    gt = [normalize_answer(e.lstrip('# ').replace('. ', '.')) for e in evidences]
    matches = [g in hyp for g in gt]
    denom = sum(map(len, evidences))
    if not denom:
        raise ValueError('Zero raw evidence length')
    return {'evidence_recall': sum(len(e) for e, match in zip(evidences, matches) if match)/denom,
            'matched_evidences': sum(matches), 'total_evidences': len(evidences),
            'empty_normalized_evidences': sum(not g for g in gt), 'all_evidence_recalled': all(matches)}


def pack_context(ranking, chunks, count_tokens, budget):
    """Rank-order whole-parent packing; skip nonfitting chunks; no clipping."""
    if budget < 1:
        raise ValueError('Invalid budget')
    by_id = {r['chunk_id']: r for r in chunks}
    pieces, selected, skipped = [], [], []
    for item in ranking:
        cid = item['chunk_id']
        text = by_id[cid]['text']
        candidate = '\n\n'.join(pieces + [text])
        if count_tokens(candidate) <= budget:
            pieces.append(text)
            selected.append(cid)
        else:
            skipped.append(cid)
    context = '\n\n'.join(pieces)
    n = count_tokens(context)
    if n > budget:
        raise ValueError('Context budget exceeded')
    return context, selected, skipped, n


def verified_index(path, model_report, rows, tokenizer, faiss):
    def read_member(key):
        name = model_report[key]
        if Path(name).name != name:
            raise ValueError('Invalid index member name')
        p = path / name
        if sha(p.read_bytes()) != model_report[key + '_sha256']:
            raise ValueError(f'{key} hash mismatch: {p}')
        return p
    meta = json.loads(read_member('metadata').read_bytes())
    expected = []
    for row in rows:
        for j, (start, end, _) in enumerate(windows(tokenizer, row['text'])):
            expected.append({'chunk_id': row['chunk_id'], 'chunk_sha256': row['chunk_sha256'],
                             'window_index': j, 'token_start_inclusive': start, 'token_end_exclusive': end,
                             'start_physical_line': row['start_physical_line'], 'end_physical_line': row['end_physical_line']})
    if meta != expected or len(meta) != model_report['indexed_windows'] or len(rows) != model_report['parent_chunks']:
        raise ValueError('Index metadata differs from source chunk windows')
    index = faiss.read_index(str(read_member('index')))
    if not isinstance(index, faiss.IndexFlatIP) or index.d != 1024 or index.ntotal != len(meta):
        raise ValueError('Invalid FAISS index shape/type')
    return index, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', required=True, type=Path, help='Retrieval preview summary.json')
    p.add_argument('--archive', type=Path)
    p.add_argument('--budget', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=2)
    args = p.parse_args()
    if args.budget < 2 or args.batch_size < 1:
        p.error('budget must be >=2; batch-size must be positive')
    import faiss
    import torch
    from transformers import AutoTokenizer
    from phase2_real_data_smoke import (load_local_encoder, sha256_file, AUDITED_BUNDLE_SHA256,
        AUDITED_QA_SHA256, AUDITED_BGE_FILES, EXPECTED_BGE_REVISION)
    started = time.perf_counter()
    rp = args.summary.resolve()
    cp = rp.parent.parent / 'summary.json'
    ip = cp.parent.parent / 'summary.json'
    rs, ins = (json.loads(x.read_bytes()) for x in (rp, ip))
    if (rs['status'] != 'RETRIEVAL_PREVIEW_EXECUTED' or rs['benchmark_eligible'] is not False
        or rs['backend'] != 'faiss-cpu IndexFlatIP' or rs['chunk_summary_sha256'] != sha(cp.read_bytes())
        or rs['inference_summary_sha256'] != sha(ip.read_bytes()) or rs['document_id'] != ins['document']['document_id']
        or rs['document_sha256'] != ins['document']['sha256'] or rs['archive_sha256'] != AUDITED_BUNDLE_SHA256):
        raise ValueError('Retrieval/source linkage mismatch')
    archive = args.archive or Path(ins['dataset']['archive_path'])
    if sha256_file(archive) != AUDITED_BUNDLE_SHA256:
        raise ValueError('Archive hash mismatch')
    with ZipFile(archive) as z:
        raw = z.read('dataset/docs/HiCBench/' + ins['document']['filename'])
        qa_raw = z.read('dataset/qas/HiCBench.jsonl')
    if sha(qa_raw) != AUDITED_QA_SHA256:
        raise ValueError('QA hash mismatch')
    chunks = load_chunks(cp, ip, raw)
    if ins['embedding']['revision'] != EXPECTED_BGE_REVISION or ins['embedding']['verified_file_sha256'] != AUDITED_BGE_FILES or rs['embedding']['revision'] != EXPECTED_BGE_REVISION:
        raise ValueError('Embedding provenance mismatch')
    snapshot = Path(ins['embedding']['snapshot_path'])
    for name in ('tokenizer.json', 'sentencepiece.bpe.model'):
        if sha256_file(snapshot/name) != AUDITED_BGE_FILES[name]:
            raise ValueError('Tokenizer hash mismatch')
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, use_fast=True)
    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))
    questions, ids, unique, lookup = [], [], [], {}
    for i, line in enumerate(qa_raw.decode('utf-8-sig').splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get('_id')) != rs['document_id']:
            continue
        query = row['input']
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f'Invalid question at line {i}')
        evidence_score(row['evidences'], '')  # validate before loading encoder
        seq = tuple(tokenizer.encode(query, add_special_tokens=True, truncation=False, verbose=False))
        if len(seq) > 512:
            raise ValueError(f'Question {i} exceeds 512 tokens; no silent skipping/truncation')
        if seq not in lookup:
            lookup[seq] = len(unique)
            unique.append(list(seq))
        ids.append(lookup[seq])
        questions.append((i, query, row['evidences']))
    if not questions:
        raise ValueError('No original questions for document')
    indexes = {m: verified_index(rp.parent, rs['models'][m], chunks[m], tokenizer, faiss) for m in MODELS}
    print(f'Reusing 3 saved FAISS indexes; embedding {len(unique)} distinct original questions only', flush=True)
    device = torch.device('cpu')
    encoder = load_local_encoder(snapshot, device)
    vectors = embed(encoder, tokenizer, unique, device, args.batch_size)
    del encoder
    result = {m: [] for m in MODELS}
    for (i, query, evidences), qi in zip(questions, ids):
        q = np.ascontiguousarray(vectors[qi:qi+1], dtype=np.float32)
        for m in MODELS:
            index, meta = indexes[m]
            distances, order = index.search(q, len(meta))
            if sorted(order[0].tolist()) != list(range(len(meta))):
                raise ValueError('FAISS order mismatch')
            scores = np.empty(len(meta), dtype=np.float32)
            scores[order[0]] = distances[0]
            ranking = rank_parents(scores, meta, len(chunks[m]))
            ctx, selected, skipped, tokens = pack_context(ranking, chunks[m], count_tokens, args.budget)
            row = {'qa_line_index_zero_based': i, 'query_sha256': sha(query.encode('utf-8')),
                   'context_tokens': tokens, 'selected_chunk_ids': selected, 'skipped_chunk_ids': skipped,
                   **evidence_score(evidences, ctx)}
            result[m].append(row)
        print(f'Evaluated question row {i}', flush=True)
    out = Path(tempfile.mkdtemp(prefix='evidence_preview_', dir=rp.parent))
    report = {'status': 'EVIDENCE_PREVIEW_EXECUTED', 'benchmark_eligible': False,
              'phase2_acceptance': rs['phase2_acceptance'], 'document_id': rs['document_id'],
              'archive_sha256': rs['archive_sha256'], 'retrieval_summary_sha256': sha(rp.read_bytes()),
              'questions': len(questions), 'unique_query_embeddings': len(unique), 'context_budget': args.budget,
              'budget_tokenizer': 'pinned BGE-M3 tokenizer (not FC200 Llama tokenizer)',
              'packing': 'rank all parents by max-window cosine; append complete chunks if joined context fits; skip nonfitting chunks; no clipping',
              'metric': 'archived-metric-style binary normalized substring recall, raw evidence-character weighted per question; unweighted question mean; empty normalized evidence retains substring behavior',
              'models': {}, 'notes': 'Single document engineering diagnostic, not official FC200 protocol. No answer generation, no generalization or model superiority claims.'}
    for m, rows in result.items():
        target = out / f'{m}_per_question.jsonl'
        target.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows), encoding='utf-8')
        report['models'][m] = {'questions': len(rows), 'mean_evidence_recall_pct': 100*sum(r['evidence_recall'] for r in rows)/len(rows),
                               'all_evidence_recalled_questions': sum(r['all_evidence_recalled'] for r in rows),
                               'mean_context_tokens': sum(r['context_tokens'] for r in rows)/len(rows),
                               'max_context_tokens': max(r['context_tokens'] for r in rows),
                               'empty_normalized_evidences': sum(r['empty_normalized_evidences'] for r in rows),
                               'per_question': target.name, 'per_question_sha256': sha(target.read_bytes())}
    report['total_seconds'] = time.perf_counter()-started
    target = out/'summary.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    print('REPORT:', target)


if __name__ == '__main__':
    main()
