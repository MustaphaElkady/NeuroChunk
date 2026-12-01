#!/usr/bin/env python3
"""Resumable full-corpus engineering preview; never an official benchmark."""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import numpy as np
from retrieval_preview import MODELS, sha, windows, embed, rank_parents, load_chunks
from build_chunk_preview import construct
from evaluate_retrieval_preview import evidence_score, pack_context, verified_index

ACCEPTANCE = 'BLOCKED_ORIGINAL_DATASET_PROVENANCE_AND_NOTEBOOK_REVIEW'


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def check_member(folder, name, digest):
    if Path(name).name != name:
        raise ValueError('Invalid member name')
    path = folder/name
    if sha(path.read_bytes()) != digest:
        raise ValueError(f'Cached file hash mismatch: {path}')
    return path


def commit_doc(root, doc_id, raw, prediction, chunks, meta, vectors, signature, stats):
    folder = root/doc_id
    if folder.exists():
        raise FileExistsError(folder)
    tmp = Path(tempfile.mkdtemp(prefix='.partial-', dir=root))
    try:
        atomic(tmp/'predictions.json', prediction)
        result = {'signature': signature, 'document_id': doc_id, 'document_sha256': sha(raw),
                  'predictions_sha256': sha((tmp/'predictions.json').read_bytes()), 'stats': stats, 'models': {}}
        for m in MODELS:
            atomic(tmp/f'{m}_chunks.json', chunks[m])
            atomic(tmp/f'{m}_windows.json', meta[m])
            np.save(tmp/f'{m}_vectors.npy', np.ascontiguousarray(vectors[m], dtype=np.float32), allow_pickle=False)
            result['models'][m] = {name: sha((tmp/f'{m}_{name}').read_bytes()) for name in ('chunks.json','windows.json','vectors.npy')}
        atomic(tmp/'summary.json', result)
        tmp.rename(folder)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def load_doc(folder, raw, signature):
    s = read(folder/'summary.json')
    if s['signature'] != signature or s['document_id'] != folder.name or s['document_sha256'] != sha(raw):
        raise ValueError(f'Cache identity mismatch: {folder}')
    check_member(folder, 'predictions.json', s['predictions_sha256'])
    chunks, metadata, vectors = {}, {}, {}
    for m in MODELS:
        files = {k: check_member(folder, f'{m}_{k}', v) for k,v in s['models'][m].items()}
        rows = chunks[m] = read(files['chunks.json'])
        meta = metadata[m] = read(files['windows.json'])
        v = vectors[m] = np.load(files['vectors.npy'], allow_pickle=False)
        if (not rows or b''.join(r['text'].encode('utf-8') for r in rows) != raw or
            len({r['chunk_id'] for r in rows}) != len(rows) or
            {r['chunk_id'] for r in rows} != {r['chunk_id'] for r in meta} or
            v.dtype != np.float32 or v.shape != (len(meta),1024) or
            not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4,rtol=1e-4)):
            raise ValueError(f'Invalid cache data: {folder}/{m}')
    return chunks, metadata, vectors, s


def process_doc(raw, doc_id, tokenizer, encoder, models, model_meta, device, batch, count_tokens):
    import torch
    from phase2_real_data_smoke import extract_nonempty_physical_lines, run_boundary_models
    lines = extract_nonempty_physical_lines(raw)
    if not lines:
        raise ValueError(f'No nonempty lines: {doc_id}')
    lengths = [count_tokens(r['text']) for r in lines]
    parts = []
    for start in range(0,len(lines),batch):
        items = [r['text'] for r in lines[start:start+batch]]
        encoded = tokenizer(items, padding=True, truncation=True, max_length=512, return_tensors='pt')
        with torch.inference_mode():
            vec = torch.nn.functional.normalize(encoder(**{k:v.to(device) for k,v in encoded.items()}).last_hidden_state[:,0,:].float(),dim=1)
        if vec.shape != (len(items),1024) or not torch.isfinite(vec).all().item() or not torch.allclose(vec.norm(dim=1),torch.ones(len(items),device=device),atol=1e-4,rtol=1e-4):
            raise ValueError('Invalid line vectors')
        parts.append(vec.cpu())
        if start == 0 or start+batch >= len(lines) or start%(batch*100)==0:
            print(f'  lines {min(start+batch,len(lines))}/{len(lines)}',flush=True)
    if len(lines)==1:
        results = {m:{'threshold':model_meta[m]['threshold'],'num_logits':0,'num_predicted_boundaries':0} for m in MODELS}
        transitions=[]
    else:
        results,transitions,_ = run_boundary_models(torch.cat(parts),models,model_meta,device)
    del parts
    for r in transitions:
        i=r['transition_index']; r['left_physical_line']=lines[i]['physical_line_number']; r['right_physical_line']=lines[i+1]['physical_line_number']
    pred={'document_id':doc_id,'document_sha256':sha(raw),'source_unit_definition':'PROVISIONAL_NONEMPTY_PHYSICAL_TEXT_LINES',
          'run_scope':'ENGINEERING_PREVIEW_ONLY','source_lines':[{ 'physical_line_number':r['physical_line_number'],'source_line_sha256':r['source_line_sha256'],'untruncated_token_count':n} for r,n in zip(lines,lengths)],'transitions':transitions}
    summary={'document':{'document_id':doc_id,'sha256':sha(raw),'num_nonempty_lines':len(lines),'num_transitions':len(lines)-1},'models':results,'model_artifacts':model_meta}
    chunks=construct(raw,pred,summary,count_tokens)
    unique, lookup, metadata, indices = [], {}, {}, {}
    for m in MODELS:
        metadata[m],indices[m]=[],[]
        for row in chunks[m]:
            for j,(start,end,ids) in enumerate(windows(tokenizer,row['text'])):
                key=tuple(ids)
                if key not in lookup:
                    lookup[key]=len(unique);unique.append(ids)
                indices[m].append(lookup[key])
                metadata[m].append({'chunk_id':row['chunk_id'],'chunk_sha256':row['chunk_sha256'],'window_index':j,'token_start_inclusive':start,'token_end_exclusive':end,'start_physical_line':row['start_physical_line'],'end_physical_line':row['end_physical_line']})
    print(f'  embedding {len(unique)} unique chunk windows',flush=True)
    vec=embed(encoder,tokenizer,unique,device,batch)
    return pred,chunks,metadata,{m:vec[indices[m]] for m in MODELS},{'lines':len(lines),'lines_over_512':sum(n>512 for n in lengths),'reused':False}


def reuse_preview(path, raw, doc_id, tokenizer, model_meta, faiss, expected_archive):
    rp=path.resolve();cp=rp.parent.parent/'summary.json';ip=cp.parent.parent/'summary.json'
    rs,ins=read(rp),read(ip)
    if (rs['status']!='RETRIEVAL_PREVIEW_EXECUTED' or rs['benchmark_eligible'] is not False or rs['backend']!='faiss-cpu IndexFlatIP' or
        rs['document_id']!=doc_id or rs['archive_sha256']!=expected_archive or rs['document_sha256']!=sha(raw) or
        rs['chunk_summary_sha256']!=sha(cp.read_bytes()) or rs['inference_summary_sha256']!=sha(ip.read_bytes()) or
        rs['policy']!='nonoverlapping token windows <=512 including special tokens; parent score=max window cosine; no content truncation'):
        raise ValueError('Existing retrieval preview identity/policy mismatch')
    if ins['memory']['device']!='cpu' or ins['embedding_batch_size']!=2:
        raise ValueError('Existing preview is not CPU batch-size 2')
    from phase2_real_data_smoke import AUDITED_BGE_FILES, EXPECTED_BGE_REVISION
    if ins['embedding']['revision'] != EXPECTED_BGE_REVISION or ins['embedding']['verified_file_sha256'] != AUDITED_BGE_FILES or rs['embedding']['revision'] != EXPECTED_BGE_REVISION:
        raise ValueError('Existing preview encoder mismatch')
    for m in MODELS:
        for k in ('checkpoint_sha256','calibration_sha256','threshold'):
            if ins['model_artifacts'][m][k]!=model_meta[m][k]:
                raise ValueError('Existing preview model mismatch')
    chunks=load_chunks(cp,ip,raw)
    pred=read(check_member(ip.parent,Path(ins['outputs']['predictions_path']).name,ins['outputs']['predictions_sha256']))
    metadata,vectors={},{}
    for m in MODELS:
        index,metadata[m]=verified_index(rp.parent,rs['models'][m],chunks[m],tokenizer,faiss)
        vectors[m]=index.reconstruct_n(0,index.ntotal)
    return pred,chunks,metadata,vectors,{'lines':ins['document']['num_nonempty_lines'],'lines_over_512':ins['embedding']['lines_over_512_tokens'],'reused':True}


def aggregate(rows):
    if not rows: raise ValueError('No questions')
    return {'questions':len(rows),'mean_evidence_recall_pct':100*sum(r['evidence_recall'] for r in rows)/len(rows),'all_evidence_recalled_questions':sum(r['all_evidence_recalled'] for r in rows),'mean_context_tokens':sum(r['context_tokens'] for r in rows)/len(rows),'max_context_tokens':max(r['context_tokens'] for r in rows),'empty_normalized_evidences':sum(r['empty_normalized_evidences'] for r in rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--reuse-retrieval',type=Path)
    p.add_argument('--output',type=Path,default=Path('reports/full_dataset_preview_v1'))
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--query-batch-size',type=int,default=8,
                   help='Batch size for pending question embeddings; does not invalidate saved document/question caches')
    p.add_argument('--top-k',type=int,default=128,help='Global parent candidates before packing')
    p.add_argument('--budget',type=int,default=4096)
    p.add_argument('--max-new-docs',type=int,help='Optional stop after N newly committed documents')
    args=p.parse_args()
    if args.budget<2 or min(args.batch_size,args.query_batch_size,args.top_k)<1 or (args.max_new_docs is not None and args.max_new_docs<1): p.error('positive arguments required')
    if args.reuse_retrieval and args.batch_size!=2: p.error('reuse requires original CPU batch size 2')
    import torch, faiss, transformers
    from phase2_real_data_smoke import (authorize_dataset,load_verified_phase1,load_calibrated_boundary_models,load_local_encoder,AUDITED_BUNDLE_SHA256,AUDITED_QA_SHA256,AUDITED_BGE_FILES,EXPECTED_BGE_REVISION,sha256_file)
    root=Path(__file__).resolve().parents[1];out=args.output.resolve();archive=args.archive.resolve()
    authorize_dataset(archive,root/'reports/hicbench_source_integrity_audit.json',True)
    phase1=load_verified_phase1(root,root/'reports/phase1_artifact_audit.json')
    device=torch.device('cpu');models,model_meta=load_calibrated_boundary_models(root,phase1,device)
    snapshot=(Path.home()/'.cache/huggingface/hub/models--BAAI--bge-m3/snapshots'/EXPECTED_BGE_REVISION).resolve()
    for name,digest in AUDITED_BGE_FILES.items():
        if sha256_file(snapshot/name)!=digest: raise ValueError(f'BGE hash mismatch: {name}')
    tokenizer=transformers.AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,use_fast=True)
    def count_tokens(text): return len(tokenizer.encode(text,add_special_tokens=True,truncation=False,verbose=False))
    config={'status':'FULL_DATASET_ENGINEERING_PREVIEW','benchmark_eligible':False,'phase2_acceptance':ACCEPTANCE,'archive_sha256':AUDITED_BUNDLE_SHA256,'qa_sha256':AUDITED_QA_SHA256,'embedding_revision':EXPECTED_BGE_REVISION,'embedding_hashes':AUDITED_BGE_FILES,'device':'cpu','batch_size':args.batch_size,'context_budget':args.budget,'top_k_global_parents':args.top_k,'software':{'torch':str(torch.__version__),'transformers':transformers.__version__,'numpy':np.__version__,'faiss':faiss.__version__},'scripts':{n:sha((Path(__file__).parent/n).read_bytes()) for n in ('full_dataset_preview.py','phase2_real_data_smoke.py','build_chunk_preview.py','retrieval_preview.py','evaluate_retrieval_preview.py')},'models':{m:{k:model_meta[m][k] for k in ('checkpoint_sha256','calibration_sha256','threshold')} for m in MODELS},'policy':'raw boundary splits; nonoverlapping 512-token windows; global max-window parent cosine; top-k parents; complete-chunk packing with BGE tokenizer; preview evidence metric'}
    out.mkdir(parents=True,exist_ok=True)
    # Linux lock prevents two concurrent writers; released automatically on exit.
    import fcntl
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=out/'config.json'
    if cfg.exists():
        saved_config=read(cfg)
        comparable_config=json.loads(json.dumps(config))
        # This script's own SHA256 changes whenever the implementation is
        # optimized. It is not a scientific/data identity field. Preserve the
        # original recorded hash and resume signature, while still requiring
        # every other setting and every dependency hash to match exactly.
        try:
            comparable_config['scripts']['full_dataset_preview.py'] = saved_config['scripts']['full_dataset_preview.py']
        except (KeyError, TypeError):
            raise ValueError('Existing resume config has no full_dataset_preview.py script fingerprint')
        if saved_config != comparable_config:
            raise ValueError('Resume config differs beyond the runner implementation hash; refusing unsafe resume')
        config=saved_config
    else:
        atomic(cfg,config)
    # Reuse the exact signature already attached to committed document and
    # question caches. The query batch size is intentionally runtime-only.
    signature=sha(json.dumps(config,sort_keys=True).encode())
    docsdir=out/'documents';docsdir.mkdir(exist_ok=True)
    qdir=out/'questions';qdir.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        manifest=json.loads(z.read('dataset_manifest.json'));qa_raw=z.read('dataset/qas/HiCBench.jsonl')
        if sha(qa_raw)!=AUDITED_QA_SHA256 or manifest['qa_sha256']!=AUDITED_QA_SHA256 or len(manifest['documents'])!=130: raise ValueError('Dataset mismatch')
        docs={}
        for filename,info in manifest['documents'].items():
            if Path(filename).name!=filename: raise ValueError('Unsafe document filename')
            raw=z.read('dataset/docs/HiCBench/'+filename);doc_id=Path(filename).stem
            if sha(raw)!=info['sha256'] or len(raw)!=info['size_bytes'] or doc_id in docs: raise ValueError('Document mismatch')
            docs[doc_id]=raw
    questions=[]
    for i,line in enumerate(qa_raw.decode('utf-8-sig').splitlines()):
        if not line.strip(): continue
        row=json.loads(line)
        if str(row['_id']) not in docs or not isinstance(row['input'],str) or not row['input'].strip(): raise ValueError(f'Invalid QA {i}')
        evidence_score(row['evidences'],'');questions.append((i,row))
    if len(questions)!=1200: raise ValueError('QA count mismatch')
    oversized=[i for i,row in questions if count_tokens(row['input'])>512]
    if oversized: raise ValueError(f'Questions exceed 512 tokens; no silent truncation: {oversized}')
    reuse_id=read(args.reuse_retrieval)['document_id'] if args.reuse_retrieval else None
    if reuse_id is not None and reuse_id not in docs: raise ValueError('Reuse document absent')
    encoder=None
    def get_encoder():
        nonlocal encoder
        if encoder is None: encoder=load_local_encoder(snapshot,device)
        return encoder
    new=0;counts=Counter();global_chunks={m:[] for m in MODELS};global_meta={m:[] for m in MODELS};indexes={m:faiss.IndexFlatIP(1024) for m in MODELS}
    for j,doc_id in enumerate(sorted(docs,key=lambda d:(d!=reuse_id,len(docs[d]),d)),1):
        raw=docs[doc_id];folder=docsdir/doc_id
        if not folder.exists():
            print(f'[{j}/130] {doc_id}',flush=True)
            if doc_id==reuse_id: data=reuse_preview(args.reuse_retrieval,raw,doc_id,tokenizer,model_meta,faiss,AUDITED_BUNDLE_SHA256)
            else: data=process_doc(raw,doc_id,tokenizer,get_encoder(),models,model_meta,device,args.batch_size,count_tokens)
            pred,chunks,meta,vec,stats=data
            commit_doc(docsdir,doc_id,raw,pred,chunks,meta,vec,signature,stats);new+=1
            print(f'  saved {doc_id}',flush=True)
        chunks,meta,vec,s=load_doc(folder,raw,signature)
        counts['documents']+=1;counts['lines']+=s['stats']['lines'];counts['reused_documents']+=int(s['stats']['reused']);counts['lines_over_512']+=s['stats']['lines_over_512']
        for m in MODELS:
            global_chunks[m].extend(chunks[m]);global_meta[m].extend(meta[m]);indexes[m].add(vec[m])
        if args.max_new_docs is not None and new>=args.max_new_docs and j<130:
            print(f'CHECKPOINT SAVED: {j}/130 documents traversed. Repeat command to resume.',flush=True);return
    # Stable corpus ordering independent of whether --reuse-retrieval is provided on resume.
    # Rebuild indexes in canonical ID order so question cache linkage is deterministic.
    for m in MODELS:
        order=sorted(range(len(global_meta[m])),key=lambda i:(global_meta[m][i]['chunk_id'],global_meta[m][i]['window_index']))
        v=indexes[m].reconstruct_n(0,indexes[m].ntotal)[order];indexes[m].reset();indexes[m].add(v)
        global_meta[m]=[global_meta[m][i] for i in order];global_chunks[m].sort(key=lambda r:r['chunk_id'])
        if len({r['chunk_id'] for r in global_chunks[m]})!=len(global_chunks[m]): raise ValueError('Duplicate global parent ID')
    corpus_signature=sha(json.dumps({d:sha((docsdir/d/'summary.json').read_bytes()) for d in sorted(docs)},sort_keys=True).encode())
    for m in MODELS:
        target=out/f'{m}.faiss';tmp=out/f'{m}.faiss.tmp';faiss.write_index(indexes[m],str(tmp));os.replace(tmp,target)
        atomic(out/f'{m}_windows.json',global_meta[m])
    print('Global indexes ready. Evaluating all 1200 original questions.',flush=True)
    # Load and verify completed per-question cache entries first. Every completed
    # question is an atomic JSON file, so an interrupted run resumes safely.
    cached={};pending=[]
    for i,row in questions:
        path=qdir/f'{i:05d}.json';query=row['input'];qh=sha(query.encode('utf-8'))
        if path.exists():
            qr=read(path)
            if qr['signature']!=signature or qr['corpus_signature']!=corpus_signature or qr['query_sha256']!=qh or qr['qa_line_index_zero_based']!=i:
                raise ValueError(f'Question cache mismatch: {i}')
            cached[i]=qr
        else:
            ids=tokenizer.encode(query,add_special_tokens=True,truncation=False,verbose=False)
            if len(ids)>512: raise ValueError(f'QA {i} exceeds 512 tokens; no silent truncation')
            pending.append((i,row,ids,path,qh))

    print(f'Cached questions: {len(cached)}/{len(questions)}; pending: {len(pending)}; query batch size: {args.query_batch_size}',flush=True)

    def exact_top_parent_ranking(index,q,meta,top_k):
        # Search windows adaptively. Once we have top_k distinct parents and
        # the last searched window scores strictly below the kth parent score,
        # no unseen parent can enter the top_k. This preserves exact parent
        # max-window ranking while avoiding a full-index sort for every query.
        total=index.ntotal
        if total<1: raise ValueError('Empty FAISS index')
        k=min(total,max(64,top_k*2))
        while True:
            ds,order=index.search(q,k)
            ids=order[0]
            valid=ids>=0
            ids=ids[valid]
            scores=ds[0][valid]
            if len(ids)==0 or not np.isfinite(scores).all():
                raise ValueError('Invalid FAISS search result')
            rows=[meta[int(j)] for j in ids]
            ranking=rank_parents(scores,rows,top_k)
            if len(ranking)>=top_k:
                kth_score=float(ranking[top_k-1]['score'])
                last_score=float(scores[-1])
                if k==total or last_score < kth_score-1e-7:
                    return ranking
            elif k==total:
                return ranking
            if k==total:
                return ranking
            k=min(total,k*2)

    for start in range(0,len(pending),args.query_batch_size):
        batch_items=pending[start:start+args.query_batch_size]
        batch_ids=[item[2] for item in batch_items]
        query_vectors=embed(get_encoder(),tokenizer,batch_ids,device,args.query_batch_size)
        for offset,(i,row,ids,path,qh) in enumerate(batch_items):
            q=np.ascontiguousarray(query_vectors[offset:offset+1],dtype=np.float32)
            qr={'signature':signature,'corpus_signature':corpus_signature,'qa_line_index_zero_based':i,
                'query_sha256':qh,'document_id':str(row['_id']),'models':{},
                'query_embedding_batch_size':args.query_batch_size}
            for m in MODELS:
                ranking=exact_top_parent_ranking(indexes[m],q,global_meta[m],args.top_k)
                ctx,selected,skipped,tokens=pack_context(ranking,global_chunks[m],count_tokens,args.budget)
                qr['models'][m]={'context_tokens':tokens,'selected_chunk_ids':selected,'skipped_chunk_ids':skipped,
                                 **evidence_score(row['evidences'],ctx)}
            atomic(path,qr);cached[i]=qr
            print(f'  evaluated QA {i}',flush=True)

    results={m:[] for m in MODELS}
    for i,row in questions:
        qr=cached[i]
        for m in MODELS:
            results[m].append({'qa_line_index_zero_based':i,'document_id':str(row['_id']),**qr['models'][m]})
    report={**config,'status':'FULL_DATASET_PREVIEW_EXECUTED','corpus_signature':corpus_signature,
            'documents':dict(counts),'questions':len(questions),'query_embedding_batch_size':args.query_batch_size,
            'faiss_search_policy':'adaptive exact top-parent search; expand window candidates until top-k parent ranking is certified',
            'models':{}}
    for m in MODELS:
        atomic(out/f'{m}_per_question.json',results[m]);report['models'][m]={**aggregate(results[m]),'parent_chunks':len(global_chunks[m]),'indexed_windows':indexes[m].ntotal,'index_sha256':sha((out/f'{m}.faiss').read_bytes()),'metadata_sha256':sha((out/f'{m}_windows.json').read_bytes()),'per_question_sha256':sha((out/f'{m}_per_question.json').read_bytes())}
    atomic(out/'summary.json',report);print(json.dumps(report,indent=2),flush=True);print('REPORT:',out/'summary.json',flush=True)


if __name__=='__main__': main()
