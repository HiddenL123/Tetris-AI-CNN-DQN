"""Linux batch supervisor. Requires a pre-provisioned, lifecycle-guarded Pod.

Never creates or deletes resources. API credentials are read only from the environment.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

from .bundle import resume_arguments
from .common import atomic_json, inside, verify_files


def timestamp(value):
    d=datetime.fromisoformat(value.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('Timestamp needs timezone')
    return d.timestamp()


def deadline(config):
    for key in ('max_runtime_seconds','budget_usd','hourly_rate_ceiling','shutdown_reserve_seconds'):
        if not math.isfinite(config[key]) or config[key]<=0:
            raise ValueError('Positive finite limit required: '+key)
    start=timestamp(config['billing_started_at'])
    # Budget is an estimate from an approved all-in hourly ceiling, not a billing ledger.
    return min(timestamp(config['hard_deadline']),start+config['max_runtime_seconds'],
               start+config['budget_usd']/config['hourly_rate_ceiling']*3600)


class PodAPI:
    def __init__(self,pod_id,token,opener=urllib.request.urlopen):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',pod_id):raise ValueError('Invalid Pod id')
        if not token:raise ValueError('RUNPOD_API_KEY is required')
        self.url='https://api.runpod.io/v2/pods/'+pod_id
        self.token=token
        self.opener=opener

    def request(self,method,suffix='',body=None):
        request=urllib.request.Request(self.url+suffix,method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'})
        with self.opener(request,timeout=15) as response:
            raw=response.read()
            return json.loads(raw) if raw else {}

    def validate(self,config):
        pod=self.request('GET')
        if pod.get('locked'):raise ValueError('Pod is locked; shutdown cannot work')
        if pod.get('restarts',{}).get('policy')!='NEVER' or pod.get('restarts',{}).get('terminateOnExit',False):
            raise ValueError('Require restart policy NEVER, terminateOnExit false')
        stop=timestamp(pod['stopAt']) if pod.get('stopAt') else math.inf
        if stop>deadline(config):raise ValueError('Provider stopAt missing or later than permitted deadline')
        mounts=pod.get('mounts',{}).get('network',[])
        if not any(x.get('volumeId')==config['network_volume_id'] and x.get('path')==config['mount_path'] for x in mounts):
            raise ValueError('Required network volume mount not confirmed by API')
        if pod['cost']>config['hourly_rate_ceiling']:raise ValueError('Live price exceeds approved ceiling')
        return min(stop,deadline(config))

    def stop(self,attempts=4,sleep=time.sleep):
        for attempt in range(attempts):
            try:
                pod=self.request('GET')
                if pod.get('status') in ('EXITED','TERMINATED'):return True
                self.request('POST','/action',{'action':'stop'})
                # A fresh read proves the requested desired state; provider may still be stopping.
                pod=self.request('GET')
                if pod.get('status') in ('EXITED','TERMINATED'):return True
            except Exception:
                # Never log exception bodies or HTTP headers, which can contain sensitive data.
                pass
            sleep(min(2**attempt,8))
        return False


def stop_process(process,timeout=15):
    if process is None or process.poll() is not None:return
    if os.name=='posix':os.killpg(process.pid,signal.SIGTERM)
    else:process.terminate()
    try:process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
        else:process.kill()
        process.wait(timeout=5)


def run(config,api):
    child=monitor=backup=None
    final_attempted=False
    status={'reason':'startup_failure','training_returncode':None,'export_complete':False}
    root=Path(config['repository']).resolve()
    output=root/'cloud-results'
    interrupted=[]
    previous={}
    for sig in (signal.SIGTERM,signal.SIGINT):
        previous[sig]=signal.signal(sig,lambda number,frame:interrupted.append(number))
    try:
        end=api.validate(config)
        mount=Path(config['mount_path']).resolve()
        store=Path(config['export_store']).resolve()
        if not os.path.ismount(mount) or not root.is_relative_to(mount) or not store.is_relative_to(mount):
            raise ValueError('Repository and exports must reside on the verified persistent mount')
        if store.is_relative_to(root):raise ValueError('Export store must be outside repository')
        reserve=config['shutdown_reserve_seconds']
        if reserve<120 or time.time()>=end-reserve:raise ValueError('Insufficient shutdown/export reserve')
        manifest=json.loads((root/'migration-manifest.json').read_text())
        verify_files(root,manifest['files'])
        experiment=config['experiment']
        population=inside(root,experiment+'/population.json')
        state=json.loads(population.read_text())
        if state['completed']!=config['expected_completed']:raise ValueError('Unexpected resume round')
        if config['rounds']<state['completed']:raise ValueError('Cannot shorten run')
        output.mkdir(parents=True,exist_ok=True)
        atomic_json(output/'run-plan.json',config)
        env=os.environ.copy()
        # Training and monitoring have no need for control-plane credentials.
        for name in ('RUNPOD_API_KEY','AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY','AWS_SESSION_TOKEN'):
            env.pop(name,None)
        def launch(module,args,log):
            with (output/log).open('ab',buffering=0) as stream:
                return subprocess.Popen([sys.executable,'-u','-B','-m',module,*args],cwd=root,env=env,
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name=='posix')
        monitor=launch('tools.cloud.metrics',['--experiment',experiment,'--output','cloud-results/tensorboard','--watch'],'monitor.log')
        child=launch('tools.cloud.train',resume_arguments(state,config['rounds']),'training.log')
        last_backup=0
        interval=config.get('backup_interval_seconds',300)
        if interval<30:raise ValueError('Backup interval must be at least 30 seconds')
        while child.poll() is None:
            now=time.time()
            if interrupted:
                status['reason']='signal';break
            if now>=end-reserve:
                status['reason']='time_or_budget_limit';break
            atomic_json(output/'heartbeat.json',dict(time=now,deadline=end,pid=child.pid))
            if (backup is None or backup.poll() is not None) and now-last_backup>=interval:
                backup=launch('tools.cloud.export',['--root',str(root),'--experiment',experiment,'--store',str(store)],'backup.log')
                last_backup=now
            time.sleep(2)
        else:
            status['reason']='success' if child.returncode==0 else 'training_crash'
            if child.returncode==0:
                finished=json.loads(population.read_text())
                if finished['completed']!=config['rounds'] or not (population.parent/'confirmation.json').is_file():
                    raise RuntimeError('Training exited without final round/confirmation artifacts')
        stop_process(child)
        status['training_returncode']=child.returncode
        stop_process(monitor)
        stop_process(backup)
        final_attempted=True
        # Flush all recoverable metrics before the final snapshot.
        monitor=launch('tools.cloud.metrics',['--experiment',experiment,'--output','cloud-results/tensorboard'],'monitor.log')
        try:monitor.wait(timeout=min(30,max(1,end-time.time()-60)))
        except subprocess.TimeoutExpired:stop_process(monitor)
        atomic_json(output/'status.json',{k:v for k,v in status.items() if k!='export_complete'} |
                    {'export_status':'A published final snapshot manifest confirms export completion'})
        backup=launch('tools.cloud.export',['--root',str(root),'--experiment',experiment,'--store',str(store),'--final'],'backup.log')
        try:
            backup.wait(timeout=max(1,end-time.time()-45))
            status['export_complete']=backup.returncode==0
        except subprocess.TimeoutExpired:
            stop_process(backup)
    except Exception as exc:
        status['error_type']=type(exc).__name__
        if child is not None:status['reason']='supervisor_failure'
    finally:
        for proc in (child,monitor,backup):
            try:stop_process(proc)
            except Exception:pass
        # Also export after unexpected supervisor errors, not just normal child exits.
        if child is not None and not final_attempted:
            try:
                backup=launch('tools.cloud.export',['--root',str(root),'--experiment',experiment,
                              '--store',str(store),'--final'],'backup.log')
                backup.wait(timeout=max(1,end-time.time()-45))
                status['export_complete']=backup.returncode==0
            except Exception:
                try:stop_process(backup)
                except Exception:pass
        try:
            if output.exists():atomic_json(output/'status.json',status)
        finally:
            status['stop_confirmed']=api.stop()
            for sig,handler in previous.items():signal.signal(sig,handler)
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    a=p.parse_args()
    config=json.loads(a.config.read_text())
    pod_id=os.environ.get('RUNPOD_POD_ID','')
    if pod_id!=config['pod_id']:raise SystemExit('Configured Pod id must match RUNPOD_POD_ID')
    api=PodAPI(pod_id,os.environ.get('RUNPOD_API_KEY',''))
    result=run(config,api)
    print(json.dumps(result))
    if result['reason']!='success' or not result['export_complete'] or not result['stop_confirmed']:sys.exit(1)


if __name__=='__main__':
    main()
