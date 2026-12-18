"""Bounded diagnostic: identical fixed replay draws, moving versus frozen target."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import copy
import json
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.model import MultiplayerCNN
from tetris_ai.evaluation import evaluate_model, summarize
from tetris_ai import native_search


class FixedReplay:
    def __init__(self, buffer, schedule, probabilities):
        self.buffer, self.schedule, self.probabilities = buffer, schedule, probabilities
        self.cursor = 0

    def __len__(self):
        return len(self.buffer)

    def sample(self, batch_size):
        indices = self.schedule[self.cursor]
        self.cursor += 1
        assert len(indices) == batch_size
        weights = (len(self.buffer)*self.probabilities[indices])**(-.4)
        weights /= weights.max()+1e-8
        return [self.buffer[i] for i in indices], indices, torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

    def update_priorities(self, indices, errors):
        pass  # Deliberately freeze the sampling distribution in both arms.


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise ValueError('Diagnostic already exists')
    def write(name, value):
        p = out/name
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(p)
    write('status.json', dict(stage='loading'))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    native_search.set_backend('native')
    source = torch.load(args.source, map_location='cpu', weights_only=False)
    assert source['format_version'] == 4
    old = source['config']
    buffer = source['replay']['buffer']
    batch_size = old['batch_size']
    probabilities = np.asarray(source['replay']['priorities'], dtype=np.float64)**source['replay']['alpha']
    probabilities /= probabilities.sum()
    rng = np.random.RandomState(64042)
    schedule = rng.choice(len(buffer), (args.updates, batch_size), p=probabilities)
    eligible = [i for i,t in enumerate(buffer) if not t[3] and t[1]]
    probe_indices = rng.choice(eligible, min(32,len(eligible)), replace=False)
    probes = [buffer[i][1] for i in probe_indices]
    sync_every = args.sync_every or 1000//old['train_every']
    marks = sorted(set([min(sync_every,args.updates),args.updates]))
    np.save(out/'minibatch_indices.npy', schedule)
    write('protocol.json', dict(source=str(args.source), source_step=source['step'],
        updates=args.updates, batch_size=batch_size, sync_every=sync_every, probe_indices=probe_indices.tolist(),
        deterministic_algorithms=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        data='Entire source replay; fixed initial PER probabilities and identical batch indices/weights in both arms; no new experience',
        arms=['normal_target_sync','frozen_target_network'],
        caveats='Frozen target network still uses changing online action selection; labels are not fixed. Probes overlap training data. One diagnostic schedule, not a strength benchmark.',
        evaluation=dict(seed=20000, episodes=args.episodes, cap=args.cap)))
    reference = None
    baseline = None
    records = []
    first_sync_weights = None
    for arm in ['normal_target_sync','frozen_target_network']:
        agent = DDQNAgent(device=args.device, model=MultiplayerCNN(4), mem_size=len(buffer),
                          replay_start_size=1, candidate_batch_size=old.get('candidate_batch_size',256), discount=.99)
        agent.model.load_state_dict(source['online'])
        agent.target_model.load_state_dict(source['target'])
        agent.model.optimizer.load_state_dict(copy.deepcopy(source['optimizer']))
        agent.model.recovery_weight=old['recovery_weight']
        agent.memory=FixedReplay(buffer,schedule,probabilities)
        torch.set_rng_state(source['torch_rng'])
        if args.device != 'cpu' and source.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(source['cuda_rng'])
        metrics=[]
        for update in range(args.updates+1):
            if update:
                agent.train(batch_size)
                metrics.append(dict(loss=agent.last_loss,target=agent.last_target))
                if arm=='normal_target_sync' and update%sync_every==0:
                    agent.target_model.load_state_dict(agent.model.state_dict())
                if update==sync_every:
                    if first_sync_weights is None:
                        first_sync_weights={k:v.detach().cpu().clone() for k,v in agent.model.state_dict().items()}
                    else:
                        for k,v in agent.model.state_dict().items():
                            torch.testing.assert_close(v.cpu(),first_sync_weights[k],rtol=0,atol=0)
                        write('parity.json',dict(update=update,online_weights_exact=True))
            if update%50==0:
                write('status.json',dict(stage='running',arm=arm,updates=update,total=args.updates))
            if update==0 or update in marks:
                values=[np.asarray(agent.model.batch_predict(p,args.device)) for p in probes]
                if reference is None: reference=values
                disagreement=float(np.mean([q.argmax()!=r.argmax() for q,r in zip(values,reference)]))
                centered_rms=float(np.mean([np.sqrt(np.mean(((q-q.mean())-(r-r.mean()))**2)) for q,r in zip(values,reference)]))
                if update==0 and baseline is not None:
                    games=baseline
                else:
                    games=evaluate_model(agent.model,episodes=args.episodes,seed=20000,max_pieces=args.cap,
                                         profile='all',opponent='balanced',verbose=False)
                    if update==0: baseline=games
                row=dict(arm=arm,updates=update,disagreement=disagreement,centered_q_rms=centered_rms,
                         validation=summarize(games),games=games,
                         mean_loss=float(np.mean([m['loss'] for m in metrics])) if metrics else None)
                records.append(row)
                write('results.json',records)
                torch.save(dict(format_version=4,recovery_weight=agent.model.recovery_weight,
                                state_dict=agent.model.state_dict()),out/f'{arm}_update{update}.pth')
                print(arm,update,row['validation'], 'disagreement',disagreement,flush=True)
    write('status.json',dict(stage='complete',updates_per_arm=args.updates))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--updates',type=int,default=1250)
    p.add_argument('--sync-every',type=int)
    p.add_argument('--device',default='cuda')
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--cap',type=int,default=300)
    args=p.parse_args()
    if min(args.updates,args.episodes,args.cap)<=0 or (args.sync_every is not None and args.sync_every<=0):
        p.error('Budgets must be positive')
    try:
        run(args)
    except BaseException as error:
        folder=Path(args.output)
        # Preserve completed experiments if accidentally invoked twice.
        if (folder/'status.json').exists():
            status=json.loads((folder/'status.json').read_text())
            if status.get('stage') != 'complete':
                status.update(stage='failed',error=str(error))
                (folder/'status.json').write_text(json.dumps(status,indent=2))
        raise
