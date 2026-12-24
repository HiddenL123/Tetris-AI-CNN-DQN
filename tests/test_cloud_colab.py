"""Offline tests of Colab persistence; no Google or Runpod account needed."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from tools.cloud.colab import archive, latest, pack, publish, restore_latest, restore_zip
from tools.cloud.common import atomic_json, file_record, sha256


class ColabArchiveTests(unittest.TestCase):
    def fixture(self, root):
        root.mkdir()
        exp=root/'logs/run'
        exp.mkdir(parents=True)
        (root/'weights.pth').write_bytes(b'fixture weights')
        state=dict(completed=2,members=[dict(entry=dict(path='weights.pth',sha256=sha256(root/'weights.pth')))])
        atomic_json(exp/'population.json',state)
        files=[file_record(root,p) for p in (root/'weights.pth',exp/'population.json')]
        atomic_json(root/'migration-manifest.json',dict(schema=1,experiment='logs/run',completed=2,files=files))
        return exp,state

    def test_initial_and_latest_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); root=base/'root'; store=base/'drive'
            exp,state=self.fixture(root)
            initial=pack(root,base/'initial.zip')
            restored=base/'restored'
            self.assertEqual(restore_latest(store,restored,initial,sha256(initial))['completed'],2)
            state['completed']=3
            atomic_json(exp/'population.json',state)
            attempt=exp/'round_004_attempt01'
            attempt.mkdir()
            (attempt/'partial.txt').write_text('uncommitted')
            r=publish(root,'logs/run',store)
            self.assertEqual(latest(store),r)
            target=base/'next'
            self.assertEqual(restore_latest(store,target,initial)['completed'],3)
            self.assertFalse((target/'logs/run/round_004_attempt01').exists())
            self.assertEqual((target/'weights.pth').read_bytes(),b'fixture weights')
            with self.assertRaises(FileExistsError):restore_zip(initial,target)
            with self.assertRaises(RuntimeError):publish(restored,'logs/run',store)
            (store/'round004-orphan.zip').write_bytes(b'partial')
            self.assertEqual(latest(store),r)

    def test_corrupt_archive_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root=base/'root';store=base/'drive'
            self.fixture(root)
            initial=pack(root,base/'initial.zip')
            receipt=publish(root,'logs/run',store)
            with (store/receipt['archive']).open('ab') as f:f.write(b'corrupt')
            with self.assertRaises(ValueError):restore_latest(store,base/'restore',initial)

    def test_traversal_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);path=base/'bad.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('../evil',b'x')
                z.writestr('colab-manifest.json',json.dumps(dict(schema=1,files=[dict(path='../evil',size=1,sha256='bad')])))
            with self.assertRaises(ValueError):restore_zip(path,base/'root')
            self.assertFalse((base/'evil').exists())

    def test_final_snapshot_contains_results(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root=base/'root';store=base/'drive'
            exp,state=self.fixture(root)
            (exp/'confirmation.json').write_text('[]')
            (root/'cloud-results').mkdir()
            (root/'cloud-results'/'report.json').write_text('{}')
            publish(root,'logs/run',store)
            r=publish(root,'logs/run',store,final=True)
            self.assertEqual(latest(store),r)
            target=base/'restore'
            self.assertTrue(restore_latest(store,target,base/'unused.zip')['final'])
            self.assertTrue((target/'cloud-results/report.json').is_file())
            self.assertTrue((target/'logs/run/confirmation.json').is_file())


if __name__=='__main__':unittest.main()
