"""Cloud lifecycle and integrity regression tests: no live APIs or paid resources."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tetris_ai.portable_paths import normalize_paths, relative_path
from tetris_ai.replay_cache import ReplayCache
from tools.cloud.bundle import resume_arguments
from tools.cloud.common import atomic_json, file_record, sha256, verify_files
from tools.cloud.download import download, windows_safe
from tools.cloud.export import snapshot
from tools.cloud.metrics import records, update
from tools.cloud.supervisor import PodAPI, deadline, run


def iso(value):return datetime.fromtimestamp(value,timezone.utc).isoformat()


def config(now=1000):
    return dict(billing_started_at=iso(now),hard_deadline=iso(now+3600),max_runtime_seconds=7200,
        budget_usd=1,hourly_rate_ceiling=2,shutdown_reserve_seconds=120,
        network_volume_id='vol',mount_path='/workspace')


class PortabilityTests(unittest.TestCase):
    def test_resume_repeats_interrupted_round_without_touching_previous_attempt(self):
        from rl.pbt import run_az_ranked_pbt as trainer
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.pth';source.write_bytes(b'trusted fixture')
            args=trainer.parse_args(['--source',str(source),'--output',str(root/'run'),
                '--rounds','1','--heuristics-only','--anchor-fraction','0','--device','cpu'])
            calls=[]
            def slot(a,number,old,teacher,tactical_teacher,pop,history,cnn,anchors,tactical,folder,round_no,phase):
                calls.append((round_no,number,old['rate']))
                folder.mkdir()
                return object(),dict(old)
            def evaluate(a,model,item,*rest,**kwargs):return item|{'score':[1,0,.1],'summary':{}}
            with patch.object(trainer,'engine'),patch.object(trainer,'load_entry',return_value=object()),\
                 patch.object(trainer,'train_slot',side_effect=slot),patch.object(trainer,'evaluate_member',side_effect=evaluate):
                trainer.run(args)
                previous=(root/'run/round_001_attempt01/round.json').read_bytes()
                interrupted=root/'run/round_002_attempt01';interrupted.mkdir()
                (interrupted/'partial.pth').write_bytes(b'preserve')
                args.resume=True;args.rounds=2
                trainer.run(args)
                self.assertEqual((root/'run/round_001_attempt01/round.json').read_bytes(),previous)
                self.assertEqual((interrupted/'partial.pth').read_bytes(),b'preserve')
                self.assertTrue((root/'run/round_002_attempt02/round.json').is_file())
                self.assertEqual([r for r,_,_ in calls],[1]*6+[2]*6)
                args.guide_weight=.1
                with self.assertRaisesRegex(ValueError,'Resume protocol changed'):trainer.run(args)

    def test_only_path_fields_normalize(self):
        value={'path':r'logs\run\model.pth','sha256':'abc','rate':1e-6,'name':r'a\b',
               'identity':{'anchor_bank':r'logs\bank'}}
        result=normalize_paths(value)
        self.assertEqual(result['path'],'logs/run/model.pth')
        self.assertEqual(result['name'],r'a\b')
        self.assertEqual(result['identity']['anchor_bank'],'logs/bank')
        self.assertEqual(value['path'],r'logs\run\model.pth')

    def test_reject_traversal_and_absolute_paths(self):
        for name in ('../x','/x','C:/x',r'C:\x',r'foo\..\x'):
            with self.subTest(name=name),self.assertRaises(ValueError):relative_path(name)
        for name in ('CON','a/file:secret','a/NUL.txt','a/foo.','a/foo '):
            with self.subTest(name=name),self.assertRaises(ValueError):windows_safe(name)

    def test_saved_protocol_reconstructs_arguments(self):
        s={'identity':{'source':{'path':r'logs\source.pth'},'output':r'logs\run',
           'guide_weight':.5,'simulations':64,'historical':[], 'confirmation_extra':[],
           'heuristics_only':False,'anchor_fraction':.25,'guide_sha256':'not-a-flag'}}
        args=resume_arguments(s)
        self.assertEqual(args[args.index('--source')+1],'logs/source.pth')
        self.assertNotIn('--guide-sha256',args)
        self.assertNotIn('--heuristics-only',args)
        self.assertEqual(args[args.index('--simulations')+1],'64')

    def test_hash_integrity_and_case_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'x').write_bytes(b'original')
            rec=file_record(root,root/'x');verify_files(root,[rec])
            with self.assertRaises(ValueError):verify_files(root,[rec,rec|{'path':'X'}])
            (root/'x').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_files(root,[rec])

    def test_cache_does_not_skip_replay_integrity(self):
        from rl.pbt.run_az_ranked_pbt import read_replay
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'shard.npz';p.write_bytes(b'fixture')
            item={'path':str(p),'sha256':sha256(p),'positions':1,'category':'normal'}
            cache=ReplayCache(1)
            with patch('rl.pbt.run_az_ranked_pbt.read_game',return_value=([(None,None,1.)],{})) as loader:
                self.assertEqual(read_replay([item],True,cache=cache),read_replay([item],True,cache=cache))
                self.assertEqual(loader.call_count,1)
                p.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'Changed replay shard'):read_replay([item],True,cache=cache)

    def test_cache_exact_values_and_eviction(self):
        cache=ReplayCache(.001)
        loader=Mock(return_value=[1,2,3])
        self.assertEqual(cache.get('a',loader),cache.get('a',loader))
        self.assertEqual(loader.call_count,1)
        for i in range(30):cache.get(str(i),lambda:[1]*15)
        self.assertLessEqual(cache.bytes,cache.limit)
        off=ReplayCache(0);off.get('a',loader);off.get('a',loader)
        self.assertEqual(loader.call_count,3)


class APITests(unittest.TestCase):
    def test_budget_uses_earliest_deadline(self):
        self.assertEqual(deadline(config()),2800)
        self.assertEqual(deadline(config()|{'hard_deadline':iso(1500)}),1500)
        for n in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):deadline(config()|{'budget_usd':n})

    def test_validate_provider_guard_and_mount(self):
        api=PodAPI('pod','dummy')
        pod={'locked':False,'restarts':{'policy':'NEVER','terminateOnExit':False},
             'stopAt':iso(2700),'mounts':{'network':[{'volumeId':'vol','path':'/workspace'}]},'cost':.5}
        api.request=Mock(return_value=pod)
        self.assertEqual(api.validate(config()),2700)
        for change in ({'locked':True},{'stopAt':None},{'restarts':{'policy':'ALWAYS'}},
                       {'mounts':{}},{'cost':3}):
            api.request.return_value=pod|change
            with self.assertRaises(ValueError):api.validate(config())

    def test_stop_uses_only_stop_action_and_readback(self):
        api=PodAPI('pod','dummy')
        api.request=Mock(side_effect=[{'status':'RUNNING'},{},{'status':'EXITED'}])
        self.assertTrue(api.stop(sleep=lambda _:None))
        self.assertEqual(api.request.call_args_list[1].args,('POST','/action',{'action':'stop'}))

    def test_stop_transient_retry_and_exhaustion(self):
        api=PodAPI('pod','dummy')
        api.request=Mock(side_effect=[OSError(),{'status':'EXITED'}])
        self.assertTrue(api.stop(sleep=lambda _:None))
        api.request=Mock(side_effect=OSError())
        self.assertFalse(api.stop(attempts=2,sleep=lambda _:None))
        self.assertEqual(api.request.call_count,2)

    def test_http_credentials_not_in_url_or_payload(self):
        response=Mock();response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
        response.read.return_value=b'{"status":"EXITED"}'
        opener=Mock(return_value=response)
        api=PodAPI('pod','dummy',opener)
        api.request('POST','/action',{'action':'stop'})
        req=opener.call_args.args[0]
        self.assertEqual(req.full_url,'https://api.runpod.io/v2/pods/pod/action')
        self.assertNotIn(b'dummy',req.data)
        self.assertEqual(req.get_header('Authorization'),'Bearer dummy')

    def test_startup_failure_still_stops(self):
        api=Mock();api.validate.side_effect=ValueError('unsafe startup');api.stop.return_value=True
        with tempfile.TemporaryDirectory() as tmp:
            result=run(config()|{'repository':tmp},api)
        self.assertEqual(result['reason'],'startup_failure')
        api.stop.assert_called_once()

    def supervisor_case(self,returncode,expired=False,signaled=False,exportcode=0):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'work';root.mkdir()
            exp=root/'logs/run';exp.mkdir(parents=True)
            atomic_json(exp/'population.json',{'completed':2,'identity':{'source':{'path':'source.pth'},
                'historical':[],'confirmation_extra':[],'output':'logs/run'}})
            atomic_json(root/'migration-manifest.json',{'files':[]})
            c=config()|{'repository':str(root),'mount_path':tmp,'export_store':str(Path(tmp)/'exports'),
                'experiment':'logs/run','expected_completed':2,'rounds':8}
            api=Mock();api.validate.return_value=2800;api.stop.return_value=True
            processes=[]
            def spawn(command,**kw):
                proc=Mock();proc.returncode=returncode if 'tools.cloud.train' in command else 0
                if returncode==0 and 'tools.cloud.train' in command:
                    saved=json.loads((exp/'population.json').read_text());saved['completed']=8
                    atomic_json(exp/'population.json',saved)
                    atomic_json(exp/'confirmation.json',[])
                if 'tools.cloud.export' in command:proc.returncode=exportcode
                proc.poll.return_value=proc.returncode;proc.wait.return_value=proc.returncode
                if (expired or signaled) and 'tools.cloud.train' in command:proc.poll.side_effect=[None,returncode]
                if signaled and 'tools.cloud.train' in command:
                    import signal
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
                processes.append(proc)
                return proc
            with patch('tools.cloud.supervisor.os.path.ismount',return_value=True),\
                 patch('tools.cloud.supervisor.time.time',side_effect=[1001,2700,2701,2702] if expired else None,return_value=1001),\
                 patch('tools.cloud.supervisor.subprocess.Popen',side_effect=spawn),\
                 patch('tools.cloud.supervisor.stop_process'):
                result=run(c,api)
            api.stop.assert_called_once()
            return result

    def test_success_exports_and_stops(self):
        result=self.supervisor_case(0)
        self.assertEqual(result['reason'],'success')
        self.assertTrue(result['export_complete'])

    def test_crash_exports_and_stops(self):
        self.assertEqual(self.supervisor_case(3)['reason'],'training_crash')

    def test_timeout_or_budget_stops(self):
        self.assertEqual(self.supervisor_case(1,True)['reason'],'time_or_budget_limit')

    def test_signal_exports_and_stops(self):
        result=self.supervisor_case(1,signaled=True)
        self.assertEqual(result['reason'],'signal')
        self.assertTrue(result['export_complete'])

    def test_export_failure_still_stops(self):
        result=self.supervisor_case(0,exportcode=2)
        self.assertFalse(result['export_complete'])
        self.assertTrue(result['stop_confirmed'])


class ExportTests(unittest.TestCase):
    def test_snapshot_download_roundtrip_and_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'work';root.mkdir()
            (root/'model.pth').write_bytes(b'weights')
            exp=root/'logs/run';exp.mkdir(parents=True)
            atomic_json(exp/'population.json',{'completed':2,'members':[{'entry':{'path':'model.pth','sha256':sha256(root/'model.pth')}}]})
            initial=[file_record(root,p) for p in (root/'model.pth',exp/'population.json')]
            atomic_json(root/'migration-manifest.json',{'files':initial})
            store=Path(tmp)/'exports'
            snapshot(root,'logs/run',store,final=True)
            fake=Mock()
            fake.get_object.side_effect=lambda Bucket,Key:{'Body':io.BytesIO((store/Key.removeprefix('exports/')).read_bytes())}
            def fetch(bucket,key,path):Path(path).write_bytes((store/key.removeprefix('exports/')).read_bytes())
            fake.download_file.side_effect=fetch
            out=download(fake,'vol','exports',Path(tmp)/'downloads')
            self.assertEqual((out/'model.pth').read_bytes(),b'weights')
            first=fake.download_file.call_count
            download(fake,'vol','exports',Path(tmp)/'downloads')
            self.assertEqual(fake.download_file.call_count,first)
            (out/'model.pth').write_bytes(b'user checkpoint')
            with self.assertRaises(FileExistsError):download(fake,'vol','exports',Path(tmp)/'downloads')

    def test_corrupt_manifest_is_rejected(self):
        fake=Mock()
        pointer=json.dumps({'manifest':'snapshots/x.json','sha256':'0'*64}).encode()
        fake.get_object.side_effect=[{'Body':io.BytesIO(pointer)},{'Body':io.BytesIO(b'{}')}]
        with tempfile.TemporaryDirectory() as tmp,self.assertRaises(ValueError):download(fake,'vol','exports',tmp)

    def test_historical_metrics_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'round_002_attempt01/slot1/training.json'
            atomic_json(p,{'updates':250,'teacher_summary':{'generated_app':.3},'games':[]})
            self.assertTrue(list(records(root)))
            out=root/'tb';out.mkdir();writer=Mock()
            update(root,out,writer);calls=writer.add_scalar.call_count
            update(root,out,writer)
            self.assertEqual(writer.add_scalar.call_count,calls)
            self.assertGreater(calls,0)


if __name__=='__main__':unittest.main()
