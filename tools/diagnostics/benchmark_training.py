"""Bounded synthetic replay benchmark; no saved weights or replay are loaded.

Run from the repository root: python -m tools.diagnostics.benchmark_training --device cuda
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch, heuristic_choice


@torch.no_grad()
def reference_targets(agent, batch):
    result=[]
    for _, candidates, reward, done, _ in batch:
        if not done and candidates:
            values=agent.model.batch_predict(candidates,agent.device)
            best=candidates[int(np.argmax(values))]
            reward+=agent.discount*agent.target_model(*agent.tensors([best])).item()
        result.append(reward)
    return torch.tensor(result,device=agent.device).unsqueeze(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--candidate-batch-size",type=int,default=256)
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--output")
    args=p.parse_args()
    if min(args.threads,args.batch_size,args.candidate_batch_size,args.repeats)<=0:
        p.error("Counts must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    agent=DDQNAgent(model=MultiplayerCNN(),device=args.device,
                    candidate_batch_size=args.candidate_batch_size)
    env=BattleMatch(seed=42,recovery_weight=1.,max_pieces=16)
    batch=[]
    candidates=env.get_next_states()
    for _ in range(args.batch_size):
        action,(state,seq)=heuristic_choice(candidates)
        reward,done=env.step(action,seq)
        following={} if done else env.get_next_states()
        batch.append((state,[v[0] for v in following.values()],reward,done,1))
        if done:
            env.reset()
            following=env.get_next_states()
        candidates=following
    def synchronize():
        if args.device=="cuda": torch.cuda.synchronize()
    timings={}
    reference=reference_targets(agent,batch)
    optimized=agent.replay_targets(batch)
    # CUDA convolution kernels may change with batch shape; allow FP32 rounding.
    tolerance=1e-4 if args.device=="cuda" else 1e-5
    torch.testing.assert_close(optimized,reference,atol=tolerance,rtol=tolerance)
    for name,fn in (("per_transition",lambda:reference_targets(agent,batch)),
                    ("batched",lambda:agent.replay_targets(batch))):
        for _ in range(3): fn()
        elapsed=[]
        for _ in range(args.repeats):
            synchronize(); started=time.perf_counter()
            fn(); synchronize()
            elapsed.append(time.perf_counter()-started)
        timings[name]=statistics.median(elapsed)
    result=dict(device=args.device,threads=args.threads,batch_size=args.batch_size,
                candidate_count=sum(len(t[1]) for t in batch),
                candidate_batch_size=args.candidate_batch_size,median_seconds=timings,
                target_speedup=timings["per_transition"]/timings["batched"],
                max_target_difference=(optimized-reference).abs().max().item())
    print(json.dumps(result,indent=2))
    if args.output:
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2))


if __name__=="__main__": main()
