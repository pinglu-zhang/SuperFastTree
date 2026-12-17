"""Exercise GTDB labels, partial taxon overlap and exact unrooted splits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import splits

class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'tree'

    def read(self,text):
        self.path.write_text(text)
        return splits.read(self.path)

    def test_labels(self):
        test=self.read("((a:1,b:2)'100:p__one, two; g__O''Brien':0.01,(c,d)99:1,e);")
        ref=self.read("(a,b,((c:0,d)8,e)'50:g__x':1);")
        self.assertEqual(sorted(test[1]),list('abcde'))
        value=splits.compare(test,ref,set(test[1]))
        self.assertEqual((value['shared_splits'],value['nrf']),(2,0.))

    def test_polytomy_and_projection(self):
        test=self.read('((a,b,c),(d,e),f);')
        ref=self.read('((a,b),(c,((d,x),e)),f);')
        common=set(test[1]).intersection(ref[1])
        value=splits.compare(test,ref,common)
        self.assertEqual((value['test_splits'],value['ref_splits'],value['shared_splits']),(2,3,1))
        self.assertAlmostEqual(value['nrf'],.6)

    def test_anchor_taxonomy(self):
        test=self.read('((a,b),(c,d),(e,f));')
        self.path.write_text(''.join(f'{t}\td__;p__{int(t in "ab")};c__{int(t in "ac")};o__;f__;g__\n'
                                     for t in 'abcdef'))
        values=splits.taxonomy(test,set(test[1]),self.path)
        self.assertEqual(values['p'],'2/2')
        self.assertEqual(values['c'],'0/2')

    def test_ladder(self):
        n=5000
        test=self.read('('*(n-1)+'0'+''.join(f',{i})' for i in range(1,n))+';')
        self.assertEqual(splits.compare(test,test,set(test[1]))['shared_splits'],n-3)

if __name__=='__main__':
    unittest.main()
