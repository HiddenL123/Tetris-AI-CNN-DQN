"""Export measured acquisition curves and milestone tables, without training."""
import argparse
import csv
import json
from pathlib import Path


def summarize(run, output):
    output.mkdir(parents=True,exist_ok=True)
    history=json.loads((run/'history.json').read_text(encoding='utf8'))
    rows=[]
    for r in history:
        rows.append(dict(step=r['step'],external_success=r['train']['success'],external_safe=r['train']['safe_success'],
                         natural_success=r['validation']['success'],natural_success_count=round(r['validation']['success']*r['validation']['n']),
                         natural_safe=r['validation']['safe_success'],natural_first=r['validation']['known_first'],
                         teacher_agreement=r['controls']['agreement'],centered_mse=r['controls']['centered_mse'],loss=r['loss']))
    with (output/'learning_curve.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    milestones=[r for r in rows if r['step'] in (0,2000,5000,10000,15000,20000,25000)]
    (output/'milestones.json').write_text(json.dumps(milestones,indent=2),encoding='utf8')
    best=max(history,key=lambda r:(r['validation']['success'],r['validation']['safe_success'],r['validation']['known_first']))
    summary=dict(completed_update=history[-1]['step'],best_natural_step=best['step'],best_natural=best['validation'],
                 external_metric_scope='Fixed 500-root TRAINING sample; not independent generalization',
                 reserved_test='Not used',controls_role='Diagnostic only, not selection or stopping',
                 interpretation='Compare synthetic mastery, natural transfer and policy drift; competitive strength requires separate matched matches.')
    first,last=history[0],history[-1]
    if last['validation']['success']<best['validation']['success']-.02:
        recommendation='Preserve the natural-validation peak and investigate overfitting before extending optimization further.'
    elif last['train']['success']-first['train']['success']>.1 and last['validation']['success']-first['validation']['success']<.02:
        recommendation='Prioritize distribution mismatch and synthetic queue/geometry diversity; training mastery alone has not transferred substantially.'
    else:
        recommendation='Use the independent external results to design a matched dataset-diversity/scaling comparison; do not infer competitive strength from puzzle success.'
    summary['next_experiment_recommendation']=recommendation
    summary['recommendation_caveat']='Exploratory learning-curve interpretation, not a significance test. No next phase is automatically launched.'
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    steps=[r['step'] for r in rows]
    for k,label in [('external_success','External training success'),('natural_success','Natural validation success')]:
        axs[0,0].plot(steps,[100*r[k] for r in rows],label=label)
    axs[0,0].legend();axs[0,0].set(xlabel='Optimizer updates',ylabel='Success (%)')
    axs[0,1].plot([100*r['external_success'] for r in rows],[100*r['natural_success'] for r in rows],marker='o')
    axs[0,1].set(xlabel='External training success (%)',ylabel='Natural validation success (%)')
    axs[1,0].plot(steps,[100*r['natural_first'] for r in rows],label='Certified first action')
    axs[1,0].plot(steps,[100*r['natural_success'] for r in rows],label='Full construction');axs[1,0].legend()
    axs[1,0].set(xlabel='Optimizer updates',ylabel='Natural validation (%)')
    axs[1,1].plot(steps,[100*r['teacher_agreement'] for r in rows],label='Control teacher agreement')
    axs[1,1].plot(steps,[100*r['natural_success'] for r in rows],label='Natural success');axs[1,1].legend()
    axs[1,1].set(xlabel='Optimizer updates',ylabel='Percentage')
    fig.tight_layout();fig.savefig(output/'learning_curves.png',dpi=160);plt.close(fig)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.run,a.output)
    plan=a.run/'extended_evaluation_plan.json'
    if plan.exists():
        settings=json.loads(plan.read_text(encoding='utf8'))
        history=json.loads((a.run/'history.json').read_text(encoding='utf8'))
        if history[-1]['step']>=settings['target_updates']:
            from curriculum.diagnostics.finish_acquisition import run_plan
            run_plan(a.run,a.output,settings)
