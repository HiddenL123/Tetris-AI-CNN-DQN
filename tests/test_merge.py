import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from tetris_ai import rating
from evaluation.run_ladder_tournament import register_archive

class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.db=rating.connect(self.root/'db'); self.addCleanup(self.db.close)
        self.a,self.b,self.c=[self.model(n) for n in ('a','b','c')]
    def model(self,n):
        p=self.root/'best_models'/n/'model.pth';p.parent.mkdir(parents=True);p.write_bytes(n.encode());return rating.register(self.db,p,n)
    def test_merge(self):
        d=self.db; a,b,c=self.a,self.b,self.c
        for x,y,seed in [(a,c,1),(b,c,1),(c,a,2),(a,b,3),(c,b,4)]:
            rating.record(d,x,y,'balanced',seed,'win',{'first':{'pieces':10}})
        preview=rating.merge(d,'a','b',dry_run=True)
        self.assertEqual((preview['duplicates'],preview['transferred'],preview['self_matches']),(1,1,1))
        self.assertEqual(d.execute('SELECT count(*) FROM games').fetchone()[0],5)
        rating.merge(d,'a','b')
        self.assertEqual(d.execute('SELECT count(*) FROM games').fetchone()[0],3)
        self.assertEqual(d.execute('SELECT first FROM games WHERE seed=2').fetchone()[0],c)
        self.assertEqual(d.execute('SELECT second FROM games WHERE seed=2').fetchone()[0],b)
        self.assertEqual(len(register_archive(d,self.root/'best_models')),2)
        with self.assertRaises(ValueError): rating.register(d,self.root/'best_models/a/model.pth')
        self.assertFalse(any(r['id']==a for r in rating.fit(d)))
        self.assertEqual(d.execute('PRAGMA foreign_key_check').fetchall(),[])
        rating.merge(d,'b','c')
        self.assertEqual(d.execute('SELECT target FROM merged_models WHERE id=?',(a,)).fetchone()[0],c)
    def test_conflict(self):
        d=self.db; a,b,c=self.a,self.b,self.c
        rating.record(d,a,c,'balanced',1,'win');rating.record(d,b,c,'balanced',1,'loss')
        with self.assertRaises(ValueError): rating.merge(d,'a','b')
        self.assertEqual(d.execute('SELECT count(*) FROM games').fetchone()[0],2)
        rating.merge(d,'a','b',prefer_target=True)
        self.assertEqual(d.execute('SELECT outcome FROM games').fetchone()[0],'loss')
    def test_anchor_guard(self):
        with self.assertRaises(ValueError): rating.merge(self.db,'a',rating.ANCHOR)

if __name__=='__main__': unittest.main()
