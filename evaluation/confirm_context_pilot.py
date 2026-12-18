"""Frozen confirmation of both residual endpoints, sources and classic controls."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import os
from pathlib import Path
import sys

from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json
from evaluation.run_final_validation import analyze,digest,metrics

PILOT=ROOT/'logs/context-spatial-pilot-20261205'


def comparison(results,baseline):
    report=analyze(results,baseline=baseline)
    for row in report['models'].values():
        row['paired_outcomes_vs_baseline']=row.pop('paired_outcomes_vs_v4')
        row['win_rate_difference_vs_baseline_seed_bootstrap_95']=row.pop('win_rate_difference_vs_v4_seed_bootstrap_95')
    report.update(baseline=baseline,primary_comparison='Residual endpoint versus source and matched classic endpoint.',
        uncertainty='Paired seed-cluster percentile bootstrap,10000 resamples, only THREE test seeds. '
                    'Intervals are coarse and cannot establish generalization or capture training-seed uncertainty.',
        caveats=['Wins/(wins+losses); caps and draws reported separately.',
                 'One training seed and three confirmation seeds; inspect counts, paired outcomes and matchup groups.',
                 'All models retain legacy opponent summaries; no opponent-blind claim.',
                 'Endpoints fixed before confirmation; no automatic promotion or further training.'])
    return report


def supervise(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={})
    write_json(out/'status.json',status)
    try:
        pilot=json.loads((PILOT/'protocol.json').read_text())
        if json.loads((PILOT/'status.json').read_text())['status']!='complete':
            raise RuntimeError('Training pilot must be complete')
        entries=[]
        for source in ('primary_10k','secondary_5k'):
            for kind in ('source','residual','classic'):
                path=Path(pilot['sources'][source]['path']) if kind=='source' else PILOT/(source+'_'+kind)/'model_step5000.pth'
                entries.append(dict(name=source+'_'+kind,path=str(path),sha256=digest(path)))
        opponents=json.loads((ROOT/'logs/dqn-ranked-pbt-20261205/training_opponents.json').read_text())
        opponents.append(str(ROOT/'logs/repertoire/v4_v5_baseline_20261201/v5_final.pth'))
        write_json(out/'opponents.json',opponents)
        write_json(out/'protocol.json',dict(models=entries,seeds=[108000,108001,108002],games_per_model=117,total_games=702,
            max_pieces=500,training=False,automatic_promotion=False,
            opponents=[dict(path=p,sha256=digest(p)) for p in opponents],
            panel='Three profiles;3 heuristics at usual speed ratios;5 frozen CNNs at equal1pps with swapped seats.',
            held_out_from_training='v5_final (previously evaluated historically, not an unseen policy)',
            selection='Both fixed5000-placement residual endpoints, matched classic endpoints, protected source weights.',
            architecture_scope='New CNN as residual correction only; standalone learning not tested.'))
        results={}
        for entry in entries:
            name=entry['name'];folder=out/name
            if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Candidate changed')
            run_stage(out,status,name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',entry['path'],'--panel-opponents',str(out/'opponents.json'),
                '--panel-seed','108000','--panel-episodes','3','--panel-max-pieces','500',
                '--output',str(folder/'results.json')],folder)
            data=json.loads((folder/'results.json').read_text())
            if not data['complete'] or len(data['games'])!=117:raise RuntimeError('Incomplete confirmation panel')
            if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Candidate changed during evaluation')
            results[name]=data
            write_json(out/'progress_summary.json',{k:metrics(v['games']) for k,v in results.items()})
        analysis={}
        for source in ('primary_10k','secondary_5k'):
            group={k:v for k,v in results.items() if k.startswith(source+'_')}
            analysis[source]=dict(vs_source=comparison(group,source+'_source'),
                                  vs_classic=comparison(group,source+'_classic'))
        write_json(out/'analysis.json',analysis)
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    supervise(p.parse_args().output)
