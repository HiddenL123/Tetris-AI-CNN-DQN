import pickle
import unittest
from tetris_ai.training_metrics import EpisodeWindow


class RollingMetricsTests(unittest.TestCase):
    def finish(self, window, outcome, pieces=10, sent=2):
        return window.finish(dict(outcome=outcome,pieces=pieces,sent=sent,peak_holes=3))

    def test_window_eviction_decided_rate_and_weighted_updates(self):
        w=EpisodeWindow(2)
        w.step(dict(base=2,recovery=-1),1)
        w.update(2,4,6)
        self.finish(w,'loss')
        w.step(dict(base=4,recovery=1),2)
        w.update(4,8,12);w.update(6,12,18)
        s=self.finish(w,'win',20,8)
        self.assertEqual(s['last_2_episodes']['win_rate'],.5)
        self.assertAlmostEqual(s['last_2_episodes']['attack_per_piece'],10/30)
        self.assertEqual(s['last_2_episodes_learning']['loss'],4)
        s=self.finish(w,'capped')
        self.assertEqual(s['last_2_episodes']['win_rate'],1)
        self.assertEqual(s['last_2_episodes_context']['episodes'],2)
        self.assertEqual(s['last_2_episodes_learning']['loss'],5)
        s=self.finish(w,'capped')
        self.assertIsNone(s['last_2_episodes']['win_rate'])
        self.assertEqual(s['last_2_episodes_learning'],{})

    def test_mid_episode_checkpoint_preserves_pending_window(self):
        w=EpisodeWindow(100)
        w.step(dict(base=1,recovery=.2),.5)
        self.finish(w,'win')
        w.step(dict(base=2,recovery=-.2),.7);w.update(.1,.3,.4)
        resumed=pickle.loads(pickle.dumps(w))
        for obj in (w,resumed):
            obj.step(dict(base=3,recovery=.5),.9)
            obj.update(.2,.4,.5)
        self.assertEqual(self.finish(w,'loss'),self.finish(resumed,'loss'))


if __name__=='__main__':unittest.main()
