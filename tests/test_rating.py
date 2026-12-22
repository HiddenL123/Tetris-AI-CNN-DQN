




import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from tetris_ai import rating
from evaluation.run_ladder_tournament import register_archive,plan,export

class RatingTests(unittest.TestCase):
    def test_history_and_connected_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with closing(rating.connect(root/'ladder.db')) as db:
                def model(name):
                    path=root/(name+'.pth');path.write_bytes(name.encode())
                    return rating.register(db,path,name)
                a,b,c=map(model,('a','b','c'))
                for seed in range(20):
                    rating.record(db,a,rating.ANCHOR,'balanced',seed,'win' if seed<16 else 'loss')
                    rating.record(db,b,a,'balanced',seed,'win' if seed<16 else 'loss')
                    rating.record(db,c,b,'balanced',seed,'capped')
                rows={r['id']:r for r in rating.fit(db)}
                self.assertEqual(rows[rating.ANCHOR]['elo'],1000)
                self.assertGreater(rows[b]['elo'],rows[a]['elo'])
                self.assertGreater(rows[a]['elo'],1000)
                self.assertIsNone(rows[c]['elo'])
                self.assertEqual(rows[c]['caps'],20)
                self.assertFalse(rating.record(db,a,rating.ANCHOR,'balanced',0,'win'))
                with self.assertRaises(ValueError):
                    rating.record(db,a,rating.ANCHOR,'balanced',0,'loss')
                rating.retire(db,'a');(root/'a.pth').unlink()
                self.assertEqual({r['id']:r['elo'] for r in rating.fit(db)},
                                 {i:r['elo'] for i,r in rows.items()})

    def test_incremental_round_robin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); archive=root/'best_models'
            def add(name,blob):
                folder=archive/name;folder.mkdir(parents=True)
                (folder/'model.pth').write_bytes(blob)
                (folder/'checkpoint.pt').write_bytes(b'not weights')
            add('a',b'a');add('b',b'b');add('duplicate',b'a')
            with closing(rating.connect(root/'ladder.db')) as db:
                models=register_archive(db,archive)
                self.assertEqual(len(models),2)
                schedule=plan(db,models,119000,3,full_round_robin=True)
                self.assertEqual(len(schedule),10)
                self.assertEqual(sum(len(g) for _,_,g in schedule),180)
                for a,b,games in schedule:
                    for first,second,profile,seed in games:
                        rating.record(db,first,second,profile,seed,'win')
                self.assertEqual(sum(len(g) for _,_,g in plan(db,models,119000,3,full_round_robin=True)),0)
                add('c',b'c')
                models=register_archive(db,archive)
                self.assertEqual(sum(len(g) for _,_,g in plan(db,models,119000,3,full_round_robin=True)),90)
                rows=export(db,root/'ratings')
                self.assertEqual(len(rows),6)
                self.assertTrue((root/'ratings'/'leaderboard.csv').is_file())
                rating.retire(db,'a')
                self.assertEqual(len(register_archive(db,archive)),2)

    def test_finite_undefeated_rating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with closing(rating.connect(root/'db')) as db:
                p=root/'a.pth';p.write_bytes(b'a');a=rating.register(db,p,'a')
                for i in range(100):rating.record(db,a,rating.ANCHOR,'balanced',i,'win')
                row=next(r for r in rating.fit(db) if r['id']==a)
                self.assertGreater(row['elo'],1300)
                self.assertLess(row['elo'],3000)

if __name__=='__main__': unittest.main()
