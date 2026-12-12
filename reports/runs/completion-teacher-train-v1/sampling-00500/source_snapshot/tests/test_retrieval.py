import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.retrieval import ToolRetriever,catalog,normalized


class FakeEncoder:
    """Explicit vector fixture for ranking invariants, never a BGE substitute."""
    def encode(self,texts,query=False):
        return [[1.,0.] for _ in texts]


class RetrievalTests(unittest.TestCase):
    def test_catalog_has_six_executables_and_48_discovery_documents(self):
        rows=catalog()
        self.assertEqual(len(rows),54)
        self.assertEqual(sum(r['executable'] for r in rows),6)
        self.assertEqual(len({r['tool_id'] for r in rows}),54)
        self.assertTrue(all(r['schema'] is None for r in rows if not r['executable']))

    def test_ties_are_stable_and_unavailable_not_replenished(self):
        retriever=ToolRetriever(FakeEncoder())
        ranked=retriever.search('任意查询',3)
        self.assertEqual([r['tool_id'] for r in ranked],sorted(r['tool_id'] for r in catalog())[:3])
        result=retriever.retrieve('任意查询',3)
        self.assertEqual(result,[])  # first alphabetic three are discovery-only
        self.assertEqual(len(retriever.calls[-1]['ranked']),3)

    def test_bad_shapes_numbers_and_k(self):
        retriever=ToolRetriever(FakeEncoder())
        for k in [True,0,55]:
            with self.assertRaises(ValueError): retriever.search('x',k)
        for vector in [[0,0],[float('nan'),1],[True,1],[]]:
            with self.assertRaises(ValueError): normalized(vector)
        self.assertAlmostEqual(sum(x*x for x in normalized([3,4])),1)
        self.assertAlmostEqual(sum(x*x for x in normalized([1e308,1e308])),1)
        with self.assertRaises(ValueError): ToolRetriever(FakeEncoder(),[catalog()[0],catalog()[0]])

if __name__=='__main__': unittest.main()
