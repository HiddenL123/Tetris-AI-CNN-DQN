"""External-only, resumable tactical dataset acquisition. Never runs training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
from curriculum.run_curriculum_v6 import atomic_json, manifests
from tetris_ai.collection_io import writer_lock

ROOT=Path(__file__).resolve().parents[1]


def totals(bank):
    rows=manifests(bank)
    return {s:dict(puzzles=sum(r['positive'] for r in rows if r['split']==s),
                   controls=sum(r['controls'] for r in rows if r['split']==s))
            for s in ('validation','test','train')}


def run(a):
    a.output.mkdir(parents=True,exist_ok=True)
    with writer_lock(a.output/'supervisor.lock'):
        supervise(a)


def supervise(a):
    protocol=a.output/'protocol.json'
    settings={k:str(v.resolve()) if isinstance(v,Path) else [str(p.resolve()) for p in v] if isinstance(v,list) else v for k,v in vars(a).items()}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))!=settings: raise ValueError('Supervisor settings changed; use the original command')
    else: atomic_json(protocol,settings)
    status_path=a.output/'status.json'
    state=json.loads(status_path.read_text(encoding='utf8')) if status_path.exists() else dict(stages={})
    state.update(status='running',pid=os.getpid(),started=time.time())
    def save():
        state.update(updated=time.time(),natural=totals(a.base),external=totals(a.bank),
                     disk_free_gb=round(shutil.disk_usage(ROOT).free/2**30,2))
        atomic_json(status_path,state)
    def stage(name,args,timeout):
        previous=state['stages'].get(name,{})
        if previous.get('status')=='complete': return
        for attempt in range(previous.get('attempts',0),3):
            if shutil.disk_usage(ROOT).free<a.min_free_gb*2**30: raise RuntimeError('Free disk floor reached; progress preserved')
            rec=dict(status='running',attempts=attempt+1,command=args,started=time.time(),
                     external_before=totals(a.bank)['train']['puzzles'])
            state['stages'][name]=rec; state['stage']=name; save()
            log=a.output/(name+f'.attempt{attempt+1}.log')
            with log.open('x',encoding='utf8') as out:
                child=subprocess.Popen([sys.executable,'-B','-u',*args],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                rec['pid']=child.pid; save()
                try:
                    while child.poll() is None:
                        time.sleep(10)
                        process=psutil.Process(child.pid)
                        memory=process.memory_info().rss
                        for descendant in process.children(recursive=True):
                            try: memory+=descendant.memory_info().rss
                            except psutil.Error: pass
                        rec['rss_mb']=round(memory/2**20)
                        if memory>a.max_rss_gb*2**30: raise RuntimeError('Child exceeded RSS limit')
                        if shutil.disk_usage(ROOT).free<a.min_free_gb*2**30: raise RuntimeError('Free disk floor reached')
                        if time.time()-rec['started']>timeout: raise RuntimeError('Stage time budget exceeded')
                        if time.time()-log.stat().st_mtime>1800: raise RuntimeError('No collection progress for 30 minutes')
                        save()
                except psutil.NoSuchProcess:
                    child.wait()
                except BaseException:
                    # Only the child created by this supervisor is stopped.
                    try:
                        process=psutil.Process(child.pid)
                        for descendant in process.children(recursive=True):
                            try: descendant.terminate()
                            except psutil.Error: pass
                        process.terminate()
                    except psutil.Error: pass
                    child.wait(timeout=30)
                    raise
                rc=child.wait()
            rec.update(exit_code=rc,seconds=round(time.time()-rec['started'],2),status='complete' if rc==0 else 'failed')
            rec['external_added']=totals(a.bank)['train']['puzzles']-rec['external_before']
            rec['certified_per_minute']=round(rec['external_added']*60/max(rec['seconds'],.001),3)
            save()
            if rc==0: return
            time.sleep(5)
        raise RuntimeError(f'{name} failed after three attempts; inspect its log')

    ext='curriculum.external.run_external_curriculum'
    certify=['-m',ext,'certify','--base',str(a.base),'--bank',str(a.bank),'--external-only',
             '--batches','--count',str(a.certified),'--threads',str(a.threads)]
    a.raw.mkdir(parents=True,exist_ok=True)
    try:
        if a.extra_input:
            for index,path in enumerate(a.extra_input):
                stage(f'extra_{index:03d}',certify+['--input',str(path)],3600)
        raw=0; batch=0
        while raw<a.candidates and totals(a.bank)['train']['puzzles']<a.certified:
            count=min(a.batch_size,a.candidates-raw)
            path=a.raw/f'practice_{batch:04d}.jsonl'
            stage(f'generate_{batch:04d}',['-m',ext,'generate','--site',str(a.site),'--output',str(path),
                  '--count',str(count),'--attempts',str(count*5),'--pieces',str(a.pieces),
                  '--seed',str(a.seed+batch)]+(['--demonstrations'] if a.demonstrations else []),1800)
            actual=sum(1 for line in path.open(encoding='utf8') if line.strip())
            if actual==0: raise RuntimeError('Generator produced no candidates')
            stage(f'certify_{batch:04d}',certify+['--input',str(path)],7200)
            raw+=actual;batch+=1;state['raw_candidates']=raw;save()
        state['status']='complete' if totals(a.bank)['train']['puzzles']>=a.certified else 'incomplete'
        save()
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));save();raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--site',type=Path,default=Path('external/downstack-practice'))
    p.add_argument('--extra-input',type=Path,nargs='*',default=[])
    p.add_argument('--candidates',type=int,default=10000)
    p.add_argument('--certified',type=int,default=5000)
    p.add_argument('--pieces',type=int,default=5)
    p.add_argument('--demonstrations',action='store_true',help='Certify backwards-generated board transitions directly')
    p.add_argument('--batch-size',type=int,default=250)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seed',type=int,default=42400)
    p.add_argument('--min-free-gb',type=float,default=5)
    p.add_argument('--max-rss-gb',type=float,default=8)
    a=p.parse_args()
    if min(a.candidates,a.certified,a.batch_size,a.threads,a.min_free_gb,a.max_rss_gb)<=0: p.error('Positive budgets required')
    run(a)


if __name__=='__main__': main()
