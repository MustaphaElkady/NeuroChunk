import importlib.util
from pathlib import Path
import unittest
from copy import deepcopy

spec = importlib.util.spec_from_file_location('chunk_preview', Path(__file__).resolve().parents[1]/'scripts/build_chunk_preview.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class ChunkPreviewTests(unittest.TestCase):
    def fixture(self):
        raw = '\r\n first\r\n\r\nمرحبا\nlast\n\n'.encode()
        _, lines = m.source_lines(raw)
        doc = {'sha256':m.sha(raw),'document_id':'fixture','num_nonempty_lines':3,'num_transitions':2}
        s = {'document':doc,'models':{},'model_artifacts':{}}
        p = {'document_sha256':doc['sha256'],'document_id':'fixture','source_unit_definition':'PROVISIONAL_NONEMPTY_PHYSICAL_TEXT_LINES','source_lines':lines,'transitions':[]}
        for model, decisions in zip(m.MODELS, [[True,True],[True,False],[False,False]]):
            s['models'][model] = {'threshold':.5,'num_logits':2,'num_predicted_boundaries':sum(decisions)}
            s['model_artifacts'][model] = {'checkpoint_sha256':'fixture'}
            for i,b in enumerate(decisions):
                p['transitions'].append({'model':model,'transition_index':i,'left_physical_line':lines[i]['physical_line_number'],'right_physical_line':lines[i+1]['physical_line_number'],'probability':.8 if b else .2,'threshold':.5,'predicted_boundary':b})
        return raw,p,s
    def test_lossless_and_counts(self):
        raw,p,s=self.fixture()
        result=m.construct(raw,p,s,lambda t:len(t.split()))
        self.assertEqual([len(result[k]) for k in m.MODELS],[3,2,1])
        for chunks in result.values():
            self.assertEqual(''.join(c['text'] for c in chunks).encode(),raw)
            self.assertEqual(sum(c['nonempty_lines'] for c in chunks),3)
    def test_bad_line_hash(self):
        raw,p,s=self.fixture(); p['source_lines'][0]['source_line_sha256']='bad'
        with self.assertRaises(ValueError):m.construct(raw,p,s,len)
    def test_bad_transition(self):
        raw,p,s=self.fixture(); p['transitions'][0]['predicted_boundary']=False
        with self.assertRaises(ValueError):m.construct(raw,p,s,len)
    def test_bad_document(self):
        raw,p,s=self.fixture()
        with self.assertRaises(ValueError):m.construct(raw+b'X',p,s,len)

if __name__=='__main__':unittest.main()
