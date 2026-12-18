"""Supervise an existing full-state curriculum resume, then run final diagnostics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil
from curriculum.run_curriculum_v6 import atomic_json, read_json
from tetris_ai.collection_io import writer_lock

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--updates',type=int,default=25000)
    p.add_argument('--report-every',type=int,default=500)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with writer_lock(a.run/'training_supervisor.lock'):
        supervise(a)


def supervise(a):
    cfg=read_json(a.run/'config.json')
    command=[sys.executable,'-B','-u','-m','curriculum.run_curriculum_v6','train',
             '--bank',str(a.bank),'--weights',str(a.weights),'--output',str(a.run),
             '--resume','--updates',str(a.updates),'--report-every',str(a.report_every),
             '--threads','2','--cache','2','--detailed-metrics','--selection-priority','success']
    for name in ('train_n','eval_n','seed','batch','rate','margin','root_probability','retention','device','backend'):
        command.extend(['--'+name.replace('_','-'),str(cfg[name])])
    state=dict(pid=os.getpid(),phase='starting',command=command,target=a.updates,started=time.time())
    state_path=a.output/'status.json'
    def save():
        state.update(updated=time.time(),free_disk_gb=round(shutil.disk_usage(ROOT).free/2**30,2))
        atomic_json(state_path,state)
    save()
    for attempt in range(1,4):
        if shutil.disk_usage(ROOT).free<2*2**30: raise RuntimeError('Insufficient disk; preserve checkpoints')
        log=a.output/f'training_attempt{attempt}_{int(time.time())}.log'
        with log.open('x',encoding='utf8') as out:
            child=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            state.update(phase='training',attempt=attempt,child_pid=child.pid,log=str(log));save()
            while child.poll() is None:
                time.sleep(10)
                try: state['rss_mb']=round(psutil.Process(child.pid).memory_info().rss/2**20,1)
                except psutil.NoSuchProcess: break
                progress=a.run/'status.json'
                if progress.exists(): state['training']=read_json(progress)
                save()
                if state['rss_mb']>16000 or state['free_disk_gb']<1:
                    child.terminate();child.wait();state['phase']='resource_stop';save();return
            code=child.wait()
        state['exit_code']=code;save()
        if code==0: break
        if 'FloatingPointError' in log.read_text(encoding='utf8',errors='replace'):
            state['phase']='numerical_failure';save();return
        time.sleep(5)
    else:
        state['phase']='failed_after_retries';save();return
    state['phase']='post_training';save()
    # Post-training work is deliberately sequential: no second GPU-intensive job.
    command=[sys.executable,'-B','-u','-m','curriculum.diagnostics.summarize_acquisition',
             '--run',str(a.run),'--output',str(a.output/'results')]
    with (a.output/'analysis.log').open('a',encoding='utf8') as out:
        result=subprocess.run(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state.update(phase='complete' if result.returncode==0 else 'analysis_failed',analysis_exit_code=result.returncode);save()


if __name__=='__main__': main()
