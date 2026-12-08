import copy
from pathlib import Path
import tempfile
import unittest
import torch
from scripts.run_context_ranked_pbt import verify_sources


class ContextPBTContinuationTests(unittest.TestCase):
    def test_source_verification_checks_weights_pool_and_learning_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            state={'weight':torch.tensor([1.,2.])}
            ck=dict(format_version=4,architecture='context_spatial_v2',model_config={},online=state,target=state,
                optimizer={'param_groups':[{'lr':3e-6}]},replay={},step=180000,epsilon_val=[(0,.05)],
                training_state={'frozen_opponents':{'probability':.25,'entries':[{'sha256':'same'}]}},
                config={'self_play_every':0,'self_play_probability':0.,'batch_size':32})
            weights=dict(format_version=4,architecture='context_spatial_v2',model_config={},state_dict=state)
            entries=[]
            for i in range(3):
                checkpoint=root/f'{i}.pt';weight=root/f'{i}.pth'
                torch.save(ck,checkpoint);torch.save(weights,weight)
                entries.append(dict(checkpoint=str(checkpoint),weight=str(weight),step=180000,rate=3e-6))
            verify_sources(entries)
            different=copy.deepcopy(ck);different['config']['batch_size']=64;torch.save(different,entries[2]['checkpoint'])
            with self.assertRaisesRegex(ValueError,'controls/config/opponent'):verify_sources(entries)
            different=copy.deepcopy(ck);different['training_state']['frozen_opponents']['entries'][0]['sha256']='other'
            torch.save(different,entries[2]['checkpoint'])
            with self.assertRaisesRegex(ValueError,'controls/config/opponent'):verify_sources(entries)
            torch.save(ck,entries[2]['checkpoint']);bad=copy.deepcopy(weights);bad['state_dict']['weight'].add_(1)
            torch.save(bad,entries[2]['weight'])
            with self.assertRaisesRegex(ValueError,'weights do not match'):verify_sources(entries)


if __name__=='__main__':unittest.main()
