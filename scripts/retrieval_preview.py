#!/usr/bin/env python3
"""Local one-document retrieval engineering preview, not a benchmark."""
import argparse
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

MODELS = ('alif', 'lif', 'gru')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_chunks(chunk_summary_path, inference_summary_path, raw):
    cs = json.loads(chunk_summary_path.read_bytes())
    ins_bytes = inference_summary_path.read_bytes()
    ins = json.loads(ins_bytes)
    if (cs['status'] != 'CHUNK_PREVIEW_EXECUTED' or cs['benchmark_eligible'] is not False
            or cs['policy'] != 'raw_boundary_preview_v1'
            or ins['status'] != 'ENGINEERING_PREVIEW_EXECUTED' or ins['benchmark_eligible'] is not False
            or cs['source_summary_sha256'] != sha(ins_bytes)
            or cs['predictions_sha256'] != ins['outputs']['predictions_sha256']
            or cs['document_sha256'] != sha(raw) or ins['document']['sha256'] != sha(raw)):
        raise ValueError('Chunk/inference/source linkage mismatch')
    results = {}
    for model in MODELS:
        m = cs['models'][model]
        data = (chunk_summary_path.parent / f'{model}_chunks.jsonl').read_bytes()
        if m['file'] != f'{model}_chunks.jsonl' or sha(data) != m['sha256']:
            raise ValueError(f'{model}: chunk file hash mismatch')
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        if not rows or len(rows) != m['chunks'] or len({r['chunk_id'] for r in rows}) != len(rows):
            raise ValueError(f'{model}: invalid chunk count/IDs')
        for r in rows:
            if (r['model'] != model or r['policy'] != cs['policy'] or r['document_id'] != ins['document']['document_id']
                    or r['document_sha256'] != sha(raw) or r['chunk_sha256'] != sha(r['text'].encode('utf-8'))):
                raise ValueError(f'{model}: chunk metadata mismatch')
        if b''.join(r['text'].encode('utf-8') for r in rows) != raw:
            raise ValueError(f'{model}: source reconstruction failed')
        results[model] = rows
    return results


def windows(tokenizer, text, max_length=512):
    """Partition complete token sequence, without decoding/re-tokenizing or truncation."""
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    payload = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if payload < 1 or not ids:
        raise ValueError('Empty token stream or invalid window capacity')
    result = []
    for start in range(0, len(ids), payload):
        end = min(start + payload, len(ids))
        full = tokenizer.build_inputs_with_special_tokens(ids[start:end])
        if len(full) > max_length:
            raise ValueError('Window exceeds token limit')
        result.append((start, end, full))
    return result


def rank_parents(scores, metadata, top_k):
    if len(scores) != len(metadata) or top_k < 1:
        raise ValueError('Invalid scores/metadata/top_k')
    best = {}
    for score, row in zip(scores, metadata):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError('Nonfinite retrieval score')
        cid = row['chunk_id']
        item = {'chunk_id': cid, 'score': score, 'best_window': row['window_index'],
                'start_physical_line': row['start_physical_line'], 'end_physical_line': row['end_physical_line']}
        if cid not in best or score > best[cid]['score'] or (score == best[cid]['score'] and row['window_index'] < best[cid]['best_window']):
            best[cid] = item
    return sorted(best.values(), key=lambda x: (-x['score'], x['chunk_id']))[:top_k]


def embed(encoder, tokenizer, sequences, device, batch_size):
    import torch
    results = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            items = sequences[start:start+batch_size]
            batch = tokenizer.pad({'input_ids': items, 'attention_mask': [[1]*len(s) for s in items]}, padding=True, return_tensors='pt')
            x = encoder(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device)).last_hidden_state[:, 0, :].float()
            x = torch.nn.functional.normalize(x, dim=1)
            if x.shape != (len(items), 1024) or not torch.isfinite(x).all().item() or not torch.allclose(x.norm(dim=1), torch.ones(len(items), device=device), atol=1e-4, rtol=1e-4):
                raise ValueError('Invalid dense embeddings')
            results.append(x.cpu().numpy())
    return np.ascontiguousarray(np.concatenate(results), dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', required=True, type=Path, help='Chunk preview summary.json')
    p.add_argument('--archive', type=Path)
    p.add_argument('--query', help='Optional custom query; otherwise first nonempty original QA for this document')
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=2)
    args = p.parse_args()
    if args.top_k < 1 or args.batch_size < 1:
        p.error('top-k and batch-size must be positive')
    import torch
    from transformers import AutoTokenizer
    # Reuse the already executed strict, hash-pinned local encoder loader.
    from phase2_real_data_smoke import load_local_encoder, sha256_file, AUDITED_BUNDLE_SHA256, AUDITED_QA_SHA256, AUDITED_BGE_FILES, EXPECTED_BGE_REVISION
    try:
        import faiss
    except ImportError:
        faiss = None
    started = time.perf_counter()
    chunk_summary = args.summary.resolve()
    inference_summary = chunk_summary.parent.parent / 'summary.json'
    ins = json.loads(inference_summary.read_bytes())
    archive = args.archive or Path(ins['dataset']['archive_path'])
    archive_hash = sha256_file(archive)
    if archive_hash != AUDITED_BUNDLE_SHA256 or archive_hash != ins['dataset']['archive_sha256']:
        raise ValueError('Archive differs from audited inference input')
    doc_id = ins['document']['document_id']
    with ZipFile(archive) as z:
        raw = z.read('dataset/docs/HiCBench/' + ins['document']['filename'])
        qa_raw = z.read('dataset/qas/HiCBench.jsonl')
    if sha(qa_raw) != AUDITED_QA_SHA256:
        raise ValueError('QA hash mismatch')
    query = args.query
    qa_index = None
    if query is None:
        for i, line in enumerate(qa_raw.decode('utf-8-sig').splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get('_id')) == doc_id and isinstance(row.get('input'), str) and row['input'].strip():
                query, qa_index = row['input'], i
                break
    if not query or not query.strip():
        raise ValueError('No query found for selected document')
    chunks = load_chunks(chunk_summary, inference_summary, raw)
    if ins['embedding']['revision'] != EXPECTED_BGE_REVISION or ins['embedding']['verified_file_sha256'] != AUDITED_BGE_FILES:
        raise ValueError('Embedding provenance mismatch')
    snapshot = Path(ins['embedding']['snapshot_path'])
    for filename in ('tokenizer.json', 'sentencepiece.bpe.model'):
        if sha256_file(snapshot / filename) != AUDITED_BGE_FILES[filename]:
            raise ValueError('Tokenizer provenance mismatch')
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, use_fast=True)
    q_ids = tokenizer.encode(query, add_special_tokens=True, truncation=False, verbose=False)
    if len(q_ids) > 512:
        raise ValueError('Query exceeds 512 tokens; pass a shorter --query (no silent truncation)')
    device = torch.device('cpu')
    encoder = load_local_encoder(snapshot, device)
    # Deduplicate identical token sequences across methods, including the query.
    unique, lookup = [], {}
    def register(ids):
        key = tuple(ids)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(ids)
        return lookup[key]
    qi = register(q_ids)
    by_model = {}
    for model, rows in chunks.items():
        metadata, indices = [], []
        for row in rows:
            for j, (start, end, ids) in enumerate(windows(tokenizer, row['text'])):
                indices.append(register(ids))
                metadata.append({'chunk_id': row['chunk_id'], 'chunk_sha256': row['chunk_sha256'],
                                 'window_index': j, 'token_start_inclusive': start, 'token_end_exclusive': end,
                                 'start_physical_line': row['start_physical_line'], 'end_physical_line': row['end_physical_line']})
        by_model[model] = (metadata, indices)
    print(f'Embedding {len(unique)} distinct sequences (query + chunk windows)', flush=True)
    t = time.perf_counter()
    vectors = embed(encoder, tokenizer, unique, device, args.batch_size)
    embedding_seconds = time.perf_counter()-t
    del encoder
    q = vectors[qi:qi+1]
    out = Path(tempfile.mkdtemp(prefix='retrieval_preview_', dir=chunk_summary.parent))
    report = {'status': 'RETRIEVAL_PREVIEW_EXECUTED', 'benchmark_eligible': False,
              'phase2_acceptance': ins['phase2_acceptance'], 'document_id': doc_id,
              'document_sha256': sha(raw), 'archive_sha256': archive_hash,
              'chunk_summary_sha256': sha(chunk_summary.read_bytes()), 'inference_summary_sha256': sha(inference_summary.read_bytes()),
              'query_source': 'original QA' if qa_index is not None else 'custom query', 'qa_line_index_zero_based': qa_index,
              'query_sha256': sha(query.encode('utf-8')), 'query_tokens': len(q_ids),
              'backend': 'faiss-cpu IndexFlatIP' if faiss is not None else 'numpy exact inner product (FAISS unavailable)',
              'embedding': {'model': 'BAAI/bge-m3', 'revision': EXPECTED_BGE_REVISION, 'dtype': 'float32', 'pooling': 'CLS', 'normalization': 'L2', 'dimension': 1024},
              'policy': 'nonoverlapping token windows <=512 including special tokens; parent score=max window cosine; no content truncation',
              'top_k_parent_chunks': args.top_k, 'unique_sequences_embedded': len(unique), 'embedding_seconds': embedding_seconds,
              'models': {}, 'notes': 'Single-document engineering preview; no evidence recall, context budget, answer generation or scientific ranking claims. Not the frozen FC200 protocol.'}
    for model, (meta, ids) in by_model.items():
        matrix = np.ascontiguousarray(vectors[ids], dtype=np.float32)
        if faiss is not None:
            index = faiss.IndexFlatIP(1024)
            index.add(matrix)
            distances, order = index.search(q, len(meta))
            if sorted(order[0].tolist()) != list(range(len(meta))):
                raise ValueError('FAISS index/metadata mismatch')
            scores = np.empty(len(meta), dtype=np.float32)
            scores[order[0]] = distances[0]
            index_path = out / f'{model}.faiss'
            faiss.write_index(index, str(index_path))
        else:
            scores = (matrix @ q.T).ravel()
            index_path = out / f'{model}.npy'
            np.save(index_path, matrix, allow_pickle=False)
        ranking = rank_parents(scores, meta, args.top_k)
        meta_path = out / f'{model}_windows.json'
        meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
        report['models'][model] = {'parent_chunks': len(chunks[model]), 'indexed_windows': len(meta),
                                   'retrieved': ranking, 'index': index_path.name, 'index_sha256': sha256_file(index_path),
                                   'metadata': meta_path.name, 'metadata_sha256': sha256_file(meta_path)}
    report['total_seconds'] = time.perf_counter()-started
    (out/'query.json').write_text(json.dumps({'query': query, 'qa_line_index_zero_based': qa_index}, ensure_ascii=False), encoding='utf-8')
    path = out/'summary.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    print('REPORT:', path)

if __name__ == '__main__':
    main()
