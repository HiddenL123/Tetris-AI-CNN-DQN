"""Continue standalone ContextSpatial distillation; trusted local caches only."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def metrics(student, data, device, tensors):
    student.eval()
    totals = dict(mse=0., centered_mse=0., agreement=0., top3_agreement=0., regret=0.)
    with torch.no_grad():
        for states, q in data:
            y = torch.as_tensor(q, device=device, dtype=torch.float32)
            p = student(*tensors(states, device)).flatten()
            best = y.argmax(); choice = p.argmax()
            totals['mse'] += F.mse_loss(p, y).item()
            totals['centered_mse'] += F.mse_loss(p-p.mean(), y-y.mean()).item()
            totals['agreement'] += (choice == best).item()
            totals['top3_agreement'] += (p.topk(min(3, p.numel())).indices == best).any().item()
            totals['regret'] += (y[best]-y[choice]).item()
    return {k: v/len(data) for k,v in totals.items()} | {'n': len(data)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('logs/context-spatial-bootstrap-v1'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--updates', type=int, default=10000, help='Total updates including source run')
    p.add_argument('--report-every', type=int, default=500)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    from tetris_ai.multiplayer import BattleMatch
    from curriculum.legacy.run_curriculum_v4 import tensors, ranking_loss
    import curriculum.legacy.run_curriculum_v5 as v
    from rl.run_train import save_weights
    if a.updates <= 0 or a.report_every <= 0: p.error('Positive update/report counts required')
    source = json.loads((a.source/'config.json').read_text())
    if source['mode'] != 'distill': raise ValueError('Source must be original distill run')
    seed, batch, rate = source['seed'], source['batch'], source['rate']
    start = source['updates']; teacher_path = Path(source['teacher'])
    teacher_hash = digest(teacher_path)
    original = a.source/'model_final.pth'
    identity = dict(seed=seed, batch=batch, rate=rate, positions=source['positions'], validation=source['validation'], backend=source['backend'], teacher_sha256=teacher_hash, source_sha256=digest(original), source_updates=start)
    native_search.set_backend(source['backend']); torch.manual_seed(seed)
    rng = random.Random(seed)
    teacher = load_multiplayer_weights(teacher_path,a.device).eval().requires_grad_(False)
    student = load_multiplayer_weights(original,a.device)
    if student.architecture != 'context_spatial_v2' or (student.observation_version,student.recovery_weight)!=(teacher.observation_version,teacher.recovery_weight): raise ValueError('Unexpected source model')
    opt = torch.optim.Adam(student.parameters(),lr=rate)
    cache_path = a.output/'distill_bank.pt'; state_path = a.output/'training_state.pt'
    if a.resume:
        saved = torch.load(state_path,map_location='cpu',weights_only=False)
        if saved['identity'] != identity: raise ValueError('Source configuration or weights changed')
        bank = torch.load(cache_path,map_location='cpu',weights_only=False)
        if bank['identity'] != identity or digest(cache_path)!=saved['bank_sha256']: raise ValueError('Bank changed')
        student.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        rng.setstate(saved['rng']); torch.set_rng_state(saved['torch_rng'])
        if a.device.startswith('cuda') and saved['cuda_rng'] is not None: torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start=saved['step']; history=saved['history']
    else:
        if a.updates <= start: p.error('Total updates must exceed original run length')
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/'config.json').write_text(json.dumps(identity | {'source':str(a.source),'optimizer_reset_at':start},indent=2))
        def gather(s,n):
            rr=random.Random(s); data=[]; games=0
            while len(data)<n:
                games+=1
                if games>n*2: raise RuntimeError('Too few ordinary states collected')
                e=BattleMatch('balanced','balanced',rr.getrandbits(63),300,player_pps=1.,recovery_weight=teacher.recovery_weight,observation_version=teacher.observation_version)
                while not e.outcome and len(data)<n:
                    es=v.items(e)
                    if not es: break
                    states=[val[0] for _,val in es]; q=teacher.batch_predict(states,a.device)
                    if e.pieces%5==0: data.append((states,q))
                    v.advance(e,es[max(range(len(es)),key=q.__getitem__)])
                if games%10==0 or len(data)==n: print('DISTILL_COLLECT',s,len(data),n,flush=True)
            return data
        bank=dict(identity=identity,train=gather(seed+100000,source['positions']),test=gather(seed+200000,source['validation']))
        atomic_save(bank,cache_path)
        # Restore the original Python sampling stream, which used one choice per batch item.
        for _ in range(start*batch): rng.choice(bank['train'])
        history=[]
    train,test=bank['train'],bank['test']; bank_sha=digest(cache_path)
    if a.updates<=start: raise ValueError('Total updates must exceed saved step')
    # Fixed diagnostic subset, selected with a separate RNG; no training RNG consumed.
    train_eval=random.Random(seed+300000).sample(train,min(200,len(train)))
    def report(step):
        rec=dict(step=step,train=metrics(student,train_eval,a.device,tensors),validation=metrics(student,test,a.device,tensors))
        history.append(rec); print('DISTILL',json.dumps(rec),flush=True)
        atomic_save(dict(identity=identity,bank_sha256=bank_sha,step=step,model=student.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else None,history=history),state_path)
        (a.output/'history.json').write_text(json.dumps(history,indent=2))
        path=a.output/f'model_update{step}.pth'
        if not path.exists(): save_weights(path,student)
        student.train()
    if not a.resume: report(start)
    for step in range(start+1,a.updates+1):
        student.train(); opt.zero_grad(set_to_none=True)
        for _ in range(batch):
            states,q=rng.choice(train); y=torch.tensor(q,device=a.device); pred=student(*tensors(states,a.device)).flatten()
            loss=F.smooth_l1_loss(pred,y)+F.smooth_l1_loss(pred-pred.mean(),y-y.mean())+.1*ranking_loss(pred,[int(y.argmax())],.03)
            (loss/batch).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),1.); opt.step()
        if step%a.report_every==0 or step==a.updates: report(step)
    student.eval()
    final=a.output/'model_final.pth'
    tmp=a.output/'model_final.tmp.pth'
    if tmp.exists(): tmp.unlink()
    save_weights(tmp,student); tmp.replace(final)

if __name__=='__main__': main()
