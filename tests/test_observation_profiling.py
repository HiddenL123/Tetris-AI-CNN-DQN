import unittest
from unittest.mock import Mock
import numpy as np

from external_clients.jstris_palette import (
    PALETTE, UNKNOWN, pixel_ids, _reference_pixel_ids, classify_board,
)
from external_clients.observation_timing import profiled, timed_call, timing_session


def reference_board(patch):
    h,w=patch.shape[:2]
    cells=np.full((20,10),UNKNOWN,dtype=np.int8)
    for r in range(20):
        for c in range(10):
            sample=patch[int((r+.3)*h/20):int((r+.7)*h/20),
                         int((c+.3)*w/10):int((c+.7)*w/10)]
            if not sample.size:continue
            labels=_reference_pixel_ids(sample)
            votes=np.bincount(labels.ravel()+2,minlength=17)
            best=int(votes.argmax())
            if votes[best]>=.8*labels.size:cells[r,c]=best-2
    return cells


class ObservationProfilingTests(unittest.TestCase):
    def test_lookup_matches_reference_near_all_palette_boundaries(self):
        # Include every RGB value in the tolerance boxes and a one-pixel
        # margin around each box, plus black/unknown values.
        rng=np.random.default_rng(7)
        samples=[rng.integers(0,256,(20000,3),dtype=np.uint8)]
        for color in PALETTE:
            axes=[np.arange(max(0,int(v)-13),min(255,int(v)+13)+1) for v in color]
            samples.append(np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3).astype(np.uint8))
        samples.append(np.array([[0,0,0],[8,8,8],[9,9,9],[128,128,128],[106,106,106]],dtype=np.uint8))
        for sample in samples:
            np.testing.assert_array_equal(pixel_ids(sample),_reference_pixel_ids(sample))

    def test_board_voting_matches_reference_on_fractional_and_tiny_grids(self):
        rng=np.random.default_rng(8)
        palette=np.vstack((PALETTE,[[0,0,0],[106,106,106]])).astype(np.uint8)
        for h,w in ((1,1),(6,8),(20,10),(31,17),(240,120),(481,237)):
            patch=palette[rng.integers(len(palette),size=(h,w))]
            np.testing.assert_array_equal(classify_board(patch),reference_board(patch))
            # Noncontiguous crop/view, including unknown/mixed cells.
            np.testing.assert_array_equal(classify_board(patch[:,::-1]),reference_board(patch[:,::-1]))

    def test_nested_timing_records_calls_failures_and_exclusive_time(self):
        emit=Mock()
        @profiled('outer')
        def outer():
            self.assertEqual(timed_call('inner',lambda:42),42)
            with self.assertRaises(ValueError):
                timed_call('inner',int,'invalid')
            return 'ok'
        with timing_session(emit):
            self.assertEqual(outer(),'ok')
        kind=emit.call_args.args[0]
        stages=emit.call_args.kwargs['stages']
        self.assertEqual(kind,'stage_timing_summary')
        self.assertEqual(stages['outer']['calls'],1)
        self.assertEqual(stages['outer/inner']['calls'],2)
        self.assertEqual(stages['outer/inner']['errors'],1)
        self.assertEqual(stages['outer']['errors'],0)
        self.assertLessEqual(stages['outer']['self_ms'],stages['outer']['total_ms'])
        self.assertAlmostEqual(stages['outer']['self_ms']+stages['outer/inner']['total_ms'],
                               stages['outer']['total_ms'],delta=.003)
        outer()
        emit.assert_called_once()

    def test_profiler_emits_on_failure_and_ignores_sink_failure(self):
        emit=Mock()
        with self.assertRaises(RuntimeError):
            with timing_session(emit):
                timed_call('fail',lambda:(_ for _ in ()).throw(RuntimeError('example')))
        self.assertEqual(emit.call_args.kwargs['stages']['fail']['errors'],1)
        with timing_session(Mock(side_effect=OSError('journal'))):
            self.assertEqual(timed_call('ok',lambda:9),9)


if __name__=='__main__':
    unittest.main()
