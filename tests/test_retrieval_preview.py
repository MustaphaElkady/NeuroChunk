import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('retrieval_preview', Path(__file__).resolve().parents[1]/'scripts/retrieval_preview.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class FakeTokenizer:
    def encode(self, text, **kwargs): return list(range(int(text)))
    def num_special_tokens_to_add(self, pair=False): return 2
    def build_inputs_with_special_tokens(self, ids): return [-1]+ids+[-2]

class RetrievalTests(unittest.TestCase):
    def test_long_windows_preserve_all_tokens(self):
        rows = m.windows(FakeTokenizer(), '2201')
        self.assertEqual([len(r[2]) for r in rows], [512,512,512,512,163])
        self.assertEqual([v for _,_,r in rows for v in r[1:-1]], list(range(2201)))
    def test_exact_limit(self):
        self.assertEqual(len(m.windows(FakeTokenizer(), '510')), 1)
    def test_parent_max_ranking(self):
        meta = [{'chunk_id':c, 'window_index':i,'start_physical_line':1,'end_physical_line':2} for c,i in [('a',0),('a',1),('b',0)]]
        ranks = m.rank_parents([.2,.9,.8],meta,2)
        self.assertEqual([r['chunk_id'] for r in ranks], ['a','b'])
        self.assertEqual(ranks[0]['best_window'],1)
    def test_nan_rejected(self):
        with self.assertRaises(ValueError): m.rank_parents([float('nan')],[{}],1)

if __name__=='__main__': unittest.main()
