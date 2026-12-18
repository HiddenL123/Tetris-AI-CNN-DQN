import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy
import curriculum.external.run_external_curriculum as e

class Tests(unittest.TestCase):
    def test_demonstrated_board_mismatch_is_rejected(self):
        from curriculum.legacy import run_curriculum_v5 as v
        board=SimpleNamespace(board=[[0]*10 for _ in range(22)],hidden_rows=2,
                              held_piece=-1,game_over=False,last_lines=0,last_spin='No')
        root=SimpleNamespace(player=board,outcome=None)
        state=([[]],[0]*12,[0,0,0,0])
        entry=(((3,18),0,False),(state,[]))
        before=['0000000000']*20
        wrong=before[:-1]+['1000000000']
        moves=[dict(piece='I',before=before,after=wrong),dict(piece='T',goal='tsd')]
        with patch.object(v,'items',return_value=[entry]),patch.object(v,'advance',side_effect=lambda env,e:env):
            self.assertEqual(e.follow(copy.deepcopy(root),moves,2,None,'cpu',True),[])

    def test_unsupported_demonstration_is_not_accepted(self):
        root=SimpleNamespace(player=SimpleNamespace(),outcome=None)
        self.assertEqual(e.follow(root,[dict(piece='T')],2,None,'cpu'),[])

    def test_board(self):
        b=e.board_grid(['GGGNNNNGGG'])
        self.assertEqual(len(b),20); self.assertEqual(b[-1],[1,1,1,0,0,0,0,1,1,1]); self.assertEqual(sum(map(sum,b)),6)
    def test_invalid(self):
        for board in [['short'],['??????????'],['1111111111']]:
            with self.assertRaises(ValueError): e.normalize(dict(board=board,stream='IT'))
        with self.assertRaises(ValueError): e.normalize(dict(board=['0000000000'],stream='TG'))
    def test_dedup(self):
        self.assertEqual(e.record_key(dict(board=['GGGNNNNGGG'],stream='IT')),e.record_key(dict(board=['1110000111'],stream='IT')))
    def test_mine(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); b=['0000000000']; locks=[dict(board=b,stream='LTIJOSZ',placed='L',cells=[[0,19],[1,19],[2,19],[2,18]],lines=0,spin='No'),dict(board=b,stream='TIJOSZ',placed='T',cells=[[3,19],[4,19],[5,19],[4,18]],lines=2,spin='T Full')]
            (p/'in').write_text(json.dumps(dict(game_id='demo',locks=locks))+'\n'); e.mine(SimpleNamespace(input=p/'in',output=p/'out',depth=4)); rows=list(e.records(p/'out')); self.assertEqual(len(rows),1); self.assertEqual(len(rows[0]['moves']),2); self.assertEqual(rows[0]['family'],'demo')
    def test_curated(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); (p/'in').write_text(json.dumps({'1':{'board':['GGGNNNNGGG'],'queue':'LTIO','winning_requirement':{'tsd':1}},'2':{'winning_requirement':{'quad':1}}})); e.curated(SimpleNamespace(input=p/'in',output=p/'out')); self.assertEqual(len(list(e.records(p/'out'))),1)
    def test_extract(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); root=p/'src/routes/blog'; root.mkdir(parents=True); (root/'a.md').write_text('{{fumen data="v115@vhAAgH" /}}\n{{fumen data="v115@vhAAgH" /}}'); e.extract(SimpleNamespace(input=p,output=p/'out')); self.assertEqual(len(list(e.records(p/'out'))),1)

if __name__=='__main__': unittest.main()
