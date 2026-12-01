"""Synthetic tests: cache, lossless construction and global retrieval semantics."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from full_dataset_preview import commit_doc, load_doc, aggregate, rank_parents, pack_context, evidence_score, MODELS


def fixture():
    raw=b'first\n\nsecond\n'
    chunks={m:[{'chunk_id':f'doc:{m}:0000','text':raw.decode()}] for m in MODELS}
    meta={m:[{'chunk_id':chunks[m][0]['chunk_id'],'window_index':0,'start_physical_line':1,'end_physical_line':3}] for m in MODELS}
    v=np.zeros((1,1024),dtype=np.float32);v[0,0]=1
    return raw,chunks,meta,{m:v.copy() for m in MODELS}


def test_atomic_cache_roundtrip(tmp_path):
    raw,c,m,v=fixture()
    commit_doc(tmp_path,'doc',raw,{'transitions':[]},c,m,v,'sig',{'lines':2})
    a,b,d,s=load_doc(tmp_path/'doc',raw,'sig')
    assert a==c and b==m and s['stats']['lines']==2
    for model in MODELS: np.testing.assert_array_equal(v[model],d[model])
    with pytest.raises(FileExistsError): commit_doc(tmp_path,'doc',raw,{},c,m,v,'sig',{})


def test_reject_bad_signature_and_source(tmp_path):
    raw,c,m,v=fixture();commit_doc(tmp_path,'doc',raw,{},c,m,v,'sig',{})
    with pytest.raises(ValueError): load_doc(tmp_path/'doc',raw,'other')
    with pytest.raises(ValueError): load_doc(tmp_path/'doc',raw+b'x','sig')


def test_reject_tampered_vectors(tmp_path):
    raw,c,m,v=fixture();commit_doc(tmp_path,'doc',raw,{},c,m,v,'sig',{})
    (tmp_path/'doc'/'alif_vectors.npy').write_bytes(b'bad')
    with pytest.raises(ValueError,match='hash mismatch'): load_doc(tmp_path/'doc',raw,'sig')


def test_global_ranking_and_budget():
    meta=[{'chunk_id':cid,'window_index':j,'start_physical_line':1,'end_physical_line':1} for cid,j in [('docA',0),('docB',0),('docB',1),('docC',0)]]
    ranking=rank_parents([.7,.6,.9,.5],meta,2)
    assert [r['chunk_id'] for r in ranking]==['docB','docA']
    ctx,selected,skipped,n=pack_context(ranking,[{'chunk_id':'docA','text':'evidence'},{'chunk_id':'docB','text':'long long long'}],lambda x:len(x.split()),2)
    assert selected==['docA'] and skipped==['docB'] and n==1 and evidence_score(['evidence'],ctx)['evidence_recall']==1


def test_question_mean_not_evidence_weighted_across_questions():
    rows=[{'evidence_recall':r,'all_evidence_recalled':r==1,'context_tokens':n,'empty_normalized_evidences':0} for r,n in [(1,100),(.5,200),(0,300)]]
    result=aggregate(rows)
    assert result['mean_evidence_recall_pct']==50 and result['all_evidence_recalled_questions']==1 and result['mean_context_tokens']==200
