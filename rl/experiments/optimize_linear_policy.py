"""Bounded cross-entropy search of heuristic weights, then held-out match panels."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np

from rl.experiments.run_opponent_pilot import ROOT,write_json
from evaluation.run_final_validation import digest
from evaluation.run_champion_tournament import MODELS,PROFILES,play,row
from tetris_ai.linear_policy import LinearPolicy,PRESETS,LOW,HIGH,theta_from_weights,weights_from_theta,update_distribution


def objective(games):
    summary=row('candidate',games)
    return [summary['wins'],-summary['losses'],summary['attack_per_piece']]


def main(out):
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    manifest=[dict(name=n,path=str(p),sha256=digest(p)) for n,p in MODELS]
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='waiting',stage='waiting_for_tournament',pid=os.getpid())
    write_json(out/'status.json',status)
    write_json(out/'protocol.json',dict(algorithm='Cross-entropy method;12 candidates,6 generations,3 elites,50% smoothing,std floor.15.',
        features=['attack','holes','bumpiness','height','cleared_lines'],signs=[1,-1,-1,-1,1],
        parameterization='Four positive log ratios; hole penalty fixed1; no intercept or added features.',
        ratio_bounds=dict(lower=np.exp(LOW).tolist(),upper=np.exp(HIGH).tolist()),
        population_seed=105000,training_seeds=list(range(102000,102006)),training_cap=150,
        training='Each candidate plays9 matched games:3 heuristics*3profiles; one seed per generation; seat alternates by generation.',
        selection='Initial3 presets and best candidate each generation play18 fixed games on103000,cap300,bothseats,heuristics only.',
        objective='Lexicographic wins, fewer losses, attack/piece. Caps are unresolved, not wins. No CNN reward changes.',
        final_seeds=[104000,104001,104002],final_cap=500,final_games_per_policy=180,
        final_policies=['selected_linear','original_balanced'],cnn_opponents=manifest,
        timing='All heuristics and CNNs play at equal1pps; this differs from legacy style-dependent heuristic speeds.',
        scope='Five-feature linear baseline experiment, not a replacement for CNN training; all CNNs excluded from optimization.',
        caveat='Three final seeds and one optimization run; no human-level claims. Repeated selection panel is not untouched testing.'))
    games=[]
    def save_status(**updates):
        status.update(updates);write_json(out/'status.json',status)
    def trial(weights,seed,cap,both,label,reverse=False):
        models={'candidate':LinearPolicy(weights),**heuristics};records=[]
        for profile in PROFILES:
            for opponent in heuristics:
                seats=[('candidate',opponent),(opponent,'candidate')] if both else (
                    [(opponent,'candidate')] if reverse else [('candidate',opponent)])
                for first,second in seats:
                    records.append(play(first,second,models,profile,seed,cap))
                    save_status(stage=label,trial_games=len(records),trial_total=18 if both else 9)
        return records
    try:
        started=time.monotonic()
        while True:
            dependency=json.loads((ROOT/'logs/champion-tournament-20261205/status.json').read_text())
            if dependency['status']=='complete':break
            if dependency['status']=='failed':raise RuntimeError('Tournament failed; inspect it before starting this queue')
            if time.monotonic()-started>48*3600:raise TimeoutError('Tournament wait exceeded48h')
            time.sleep(20)
        torch.set_num_threads(4);native_search.set_backend('native')
        heuristics={'heuristic_'+n:LinearPolicy(w) for n,w in PRESETS.items()}
        rng=np.random.default_rng(105000)
        mean=theta_from_weights(PRESETS['balanced']);std=np.full(4,.8)
        best=None;history=[]
        save_status(status='running',stage='initial_selection')
        def select(weights,name):
            nonlocal best
            records=trial(weights,103000,300,True,'select_'+name)
            score=objective(records)
            folder=out/'selection';folder.mkdir(exist_ok=True)
            write_json(folder/(name+'.json'),dict(weights=weights,score=score,games=records,summary=row('candidate',records)))
            if best is None or tuple(score)>tuple(best['score']):
                best=dict(format_version=1,policy='five_feature_linear',weights=list(weights),score=score,source=name)
                write_json(out/'best_policy.json',best)
        with torch.inference_mode():
            for name,weights in PRESETS.items():select(weights,'initial_'+name)
            for generation in range(6):
                population=np.clip(rng.normal(mean,std,size=(12,4)),LOW,HIGH)
                population[0]=mean
                population[1]=np.clip(theta_from_weights(best['weights']),LOW,HIGH)
                scores=[];summaries=[]
                folder=out/'optimization'/f'generation_{generation+1}';folder.mkdir(parents=True)
                for i,theta in enumerate(population):
                    weights=weights_from_theta(theta)
                    save_status(generation=generation+1,generations=6,candidate=i+1,population=12)
                    records=trial(weights,102000+generation,150,False,f'optimize_g{generation+1}_c{i+1}',reverse=bool(generation%2))
                    score=objective(records);scores.append(score)
                    summary=dict(candidate=i+1,weights=weights,score=score,summary=row('candidate',records))
                    summaries.append(summary)
                    write_json(folder/f'candidate_{i+1}.json',dict(**summary,games=records))
                    print(f'generation={generation+1} candidate={i+1} score={score}',flush=True)
                mean,std,elite=update_distribution(mean,std,population,scores)
                history.append(dict(generation=generation+1,mean=mean.tolist(),std=std.tolist(),elite=elite,candidates=summaries))
                write_json(out/'optimization.json',history)
                select(weights_from_theta(population[elite[0]]),f'generation_{generation+1}')
            for e in manifest:
                if digest(e['path'])!=e['sha256']:raise RuntimeError('Frozen CNN changed while waiting')
            opponents={**heuristics,**{e['name']:load_multiplayer_weights(e['path'],'cuda').requires_grad_(False) for e in manifest}}
            final_summary={}
            for label,weights in [('selected_linear',best['weights']),('original_balanced',PRESETS['balanced'])]:
                models={'candidate':LinearPolicy(weights),**opponents};games=[]
                folder=out/'confirmation'/label;folder.mkdir(parents=True)
                for opponent in opponents:
                    for profile in PROFILES:
                        for seed in range(104000,104003):
                            for first,second in [('candidate',opponent),(opponent,'candidate')]:
                                save_status(stage='confirm_'+label,completed=len(games),total=180,opponent=opponent,profile=profile,seed=seed)
                                games.append(play(first,second,models,profile,seed,500))
                                groups={o:row('candidate',[g for g in games if o in (g['first'],g['second'])]) for o in opponents}
                                write_json(folder/'results.json',dict(complete=len(games)==180,weights=weights,games=games,
                                    overall=row('candidate',games),opponents=groups,
                                    profiles={p:row('candidate',[g for g in games if g['profile']==p]) for p in PROFILES}))
                final_summary[label]=dict(overall=row('candidate',games),opponents=groups)
                write_json(out/'summary.json',dict(selected_policy=best,confirmation=final_summary))
            save_status(status='complete',stage='complete',completed=360,total=360)
    except BaseException as error:
        save_status(status='failed',error=repr(error));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args().output.resolve())
