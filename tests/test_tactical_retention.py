import random
from unittest import TestCase
from unittest.mock import Mock, patch

from rl.tactical_retention import open_bank, sample_loss


class TacticalRetention(TestCase):
    def test_split_and_resume(self):
        bank = Mock(refs={'train':['train'], 'validation':['held-out']})
        bank.get.return_value = dict(nodes=[1,2,3],augmentation=dict(category='opening'))
        state = random.getstate()
        with patch('rl.tactical_retention.loss_node',side_effect=lambda m,n,d,r:n):
            first = [sample_loss(bank,None,'cpu',42,i,.12) for i in range(20)]
            self.assertEqual(first[12:], [sample_loss(bank,None,'cpu',42,i,.12) for i in range(12,20)])
        self.assertEqual(state,random.getstate())
        self.assertEqual(set(first), {(i,'opening') for i in (1,2,3)})
        self.assertTrue(all(c.args==('train',) for c in bank.get.call_args_list))

    def test_changed_bank_rejected(self):
        with patch('rl.tactical_retention.Bank') as bank, patch('rl.tactical_retention.read_json',return_value={'signature':'new'}):
            bank.return_value.signature.return_value = 'new'
            with self.assertRaisesRegex(ValueError,'signature'):
                open_bank('bank',.1,'old')
