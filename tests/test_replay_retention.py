import copy
import unittest
from unittest.mock import patch

import numpy as np
from tetris_ai.memory_buffer import PrioritizedReplayBuffer


class ReplayRetentionTests(unittest.TestCase):
    def test_overwrite_and_priority_updates_keep_source_separate(self):
        replay = PrioritizedReplayBuffer(2)
        replay.add('old0', 1.)
        replay.add('old1', 4.)
        rng = copy.deepcopy(np.random.get_state())
        replay.enable_retention(.2)
        np.testing.assert_equal(np.random.get_state(), rng)
        replay.add('new0', 2.)
        replay.add('new1', 3.)
        self.assertEqual(replay.retained['buffer'], ['old0', 'old1'])
        self.assertEqual(replay.buffer, ['new0', 'new1'])
        replay.update_priorities([-1, 0], [7., 8.])
        self.assertEqual(replay.retained['priorities'], [7., 4.])
        self.assertEqual(list(replay.priorities), [8., 3.])

    def test_importance_weights_use_intended_mixture_and_one_normalization(self):
        replay = PrioritizedReplayBuffer(2, alpha=1.)
        replay.add('old0', 1.)
        replay.add('old1', 3.)
        replay.enable_retention(.2)
        replay.add('new0', 2.)
        replay.add('new1', 2.)
        with patch('numpy.random.random', return_value=np.array([.1, .9, .05, .5])), \
                patch('numpy.random.choice', side_effect=[np.array([0, 1]), np.array([0, 1])]):
            batch, indices, weights = replay.sample(4, beta=1.)
        self.assertEqual(batch, ['old0', 'new0', 'old1', 'new1'])
        np.testing.assert_array_equal(indices, [-1, 0, -2, 1])
        # q/p: source (.2/2)/(.2*[.25,.75]) = [2,2/3];
        # rolling (.8/2)/(.8*[.5,.5]) = [1,1]. Normalize jointly by 2.
        np.testing.assert_allclose(weights.numpy().ravel(), [1., .5, 1/3, .5])

    def test_fraction_resume_and_legacy_reset(self):
        replay = PrioritizedReplayBuffer(3)
        for i in range(3):
            replay.add(i)
        legacy = copy.deepcopy(replay.state_dict())
        replay.enable_retention(.2)
        np.random.seed(9)
        _, indices, _ = replay.sample(10000)
        self.assertLess(abs(float((indices < 0).mean())-.2), .015)
        self.assertEqual(replay.retention_summary()['source_draws'], int((indices < 0).sum()))
        restored = PrioritizedReplayBuffer(1)
        restored.load_state_dict(copy.deepcopy(replay.state_dict()))
        rng = copy.deepcopy(np.random.get_state())
        a = replay.sample(32)
        np.random.set_state(rng)
        b = restored.sample(32)
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2].numpy(), b[2].numpy())
        restored.load_state_dict(legacy)
        self.assertIsNone(restored.retained)
        self.assertNotIn('retained', restored.state_dict())

    def test_invalid_retention(self):
        for fraction in (0., 1., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                PrioritizedReplayBuffer(2).enable_retention(fraction)
        with self.assertRaises(ValueError):
            PrioritizedReplayBuffer(2).enable_retention(.2)


if __name__ == '__main__':
    unittest.main()
