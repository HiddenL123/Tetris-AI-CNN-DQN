import tempfile
import unittest
from pathlib import Path
from tetris_ai import rating

class RatingTests(unittest.TestCase):
    def test_history_and_connected_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            db=rating.connect(root/"ladder.db")
            def model(name):
                path=root/(name+".pth");path.write_bytes(name.encode())
                return rating.register(db,path,name)
            a,b,c=map(model,("a","b","c"))
            for seed in range(20):
                rating.record(db,a,rating.ANCHOR,"balanced",seed,"win" if seed<16 else "loss")
                rating.record(db,b,a,"balanced",seed,"win" if seed<16 else "loss")
                rating.record(db,c,b,"balanced",seed,"capped")
            rows={r["id"]:r for r in rating.fit(db)}
            self.assertEqual(rows[rating.ANCHOR]["elo"],1000)
            self.assertGreater(rows[b]["elo"],rows[a]["elo"])
            self.assertGreater(rows[a]["elo"],1000)
            self.assertIsNone(rows[c]["elo"])
            self.assertEqual(rows[c]["caps"],20)
            self.assertFalse(rating.record(db,a,rating.ANCHOR,"balanced",0,"win"))
            with self.assertRaises(ValueError):
                rating.record(db,a,rating.ANCHOR,"balanced",0,"loss")
            rating.retire(db,"a")
            (root/"a.pth").unlink()
            self.assertEqual({r["id"]:r["elo"] for r in rating.fit(db)},
                             {i:r["elo"] for i,r in rows.items()})
            db.close()

if __name__=="__main__": unittest.main()
