import unittest
from unittest.mock import Mock
from tetris_ai.evaluation import summarize,selection_score
from tetris_ai.logs import CustomTensorBoard


class WinRateTests(unittest.TestCase):
    def games(self,outcomes):
        return [dict(outcome=o,pieces=100,lines=20,sent=5,peak_holes=3,
                     opening_base_q=0.,base_return=0.,terminal_base_q=0.,terminal_base_reward=0.) for o in outcomes]

    def test_caps_and_draws_excluded_but_selection_unchanged(self):
        s=summarize(self.games(['win','win','loss','capped','draw']))
        self.assertEqual(s['win_rate'],2/3)
        self.assertEqual(s['win_rate_decided'],2/3)
        self.assertEqual(s['decided_games'],3)
        self.assertEqual(s['win_fraction_all'],2/5)
        self.assertEqual(s['capped'],1);self.assertEqual(s['draws'],1)
        self.assertEqual(selection_score(s)[0],2/5)

    def test_no_decisions_is_undefined_and_safe_to_log(self):
        s=summarize(self.games(['capped','draw']))
        self.assertIsNone(s['win_rate']);self.assertEqual(s['decided_games'],0)
        self.assertEqual(selection_score(s)[0],0)
        logger=CustomTensorBoard.__new__(CustomTensorBoard);logger.writer=Mock()
        logger.log(1,{'validation':{'win_rate':None,'decided_games':0},'missing':None})
        logger.writer.add_scalar.assert_called_once_with('validation/decided_games',0,1)
