import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from external_clients.decision_audit import compare_boards, decision_payload, safe_emit


class DecisionAuditTests(unittest.TestCase):
    def test_board_comparison(self):
        expected=np.zeros((20,10),dtype=int)
        actual=expected.copy()
        actual[19,3]=1
        result=compare_boards(expected,actual)
        self.assertFalse(result['equal'])
        self.assertEqual(result['different_cells'],1)
        self.assertEqual(result['differences'],[dict(row=19,column=3,expected=0,observed=1)])
        self.assertTrue(compare_boards(actual,actual)['equal'])

    def test_selected_input_and_filtered_counts(self):
        env=SimpleNamespace(board=[[0]*10 for _ in range(22)],observation_version=4,
            recovery_weight=0.,current_piece=1,current_pos=[3,1],current_rotation=0,
            held_piece=-1,queue=[2,3,4,5,6],hold_used=False)
        model=SimpleNamespace(architecture='classic')
        predicted=SimpleNamespace(board=env.board,combo=-1,back_to_back=0,game_over=False)
        state=(np.zeros((20,10)),np.arange(50,dtype=np.float32),np.array([3,20,0,1,0]))
        entries=[(((3,20),0,False,'other'),(state,[' ']))]
        result=decision_payload(env,model,entries,[1.25],0,predicted,3,'initial')
        self.assertEqual(result['candidate_count_scored'],1)
        self.assertEqual(result['excluded_softdrop'],2)
        self.assertEqual(result['selected_score'],1.25)
        self.assertEqual(result['selected_input']['scalars'],list(range(50)))
        self.assertEqual(result['selected_move']['sequence'],[' '])

    def test_audit_failure_does_not_escape(self):
        audit=Mock(side_effect=OSError('journal unavailable'))
        safe_emit(audit,'model_decision',lambda:{'selected':0})


if __name__=='__main__':
    unittest.main()
