import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from tools.models import model_archive as archive


class ModelArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve()
        self.patch=patch.multiple(archive,ROOT=self.root,ARCHIVE=self.root/'best_models');self.patch.start()
        self.run=self.root/'logs'/'finished';self.run.mkdir(parents=True)
        (self.run/'status.json').write_text(json.dumps({'status':'complete'}))
        self.weight=self.run/'model_final.pth';self.weight.write_bytes(b'protected weights')

    def tearDown(self):
        self.patch.stop();self.temp.cleanup()

    def test_hardlink_preserves_file_and_cleanup_protects_archive_sources(self):
        archive.add('champion',self.weight)
        extra=self.run/'model_step1.pth';extra.write_bytes(b'obsolete')
        result=self.run/'results.json';result.write_text('{}')
        pool=self.run/'opponents';pool.mkdir();(pool/'model.pth').write_bytes(b'opponent')
        plan=archive.cleanup(self.run)
        self.assertEqual(len(plan['files']),1);self.assertTrue(extra.exists())
        archive.cleanup(self.run,True)
        self.assertFalse(extra.exists());self.assertTrue(self.weight.exists());self.assertTrue(result.exists())
        self.assertTrue((pool/'model.pth').exists())
        self.weight.unlink()
        self.assertEqual((self.root/'best_models/champion/model.pth').read_bytes(),b'protected weights')

    def test_rejects_incomplete_runs_and_broad_scope(self):
        archive.add('champion',self.weight)
        with self.assertRaises(ValueError):archive.cleanup(self.root/'logs',True)
        (self.run/'status.json').write_text(json.dumps({'status':'running'}))
        with self.assertRaises(ValueError):archive.cleanup(self.run,True)

    def test_explicitly_stopped_run_can_be_cleaned(self):
        archive.add('champion',self.weight)
        obsolete=self.run/'checkpoint_old.pt';obsolete.write_bytes(b'obsolete')
        (self.run/'status.json').write_text(json.dumps({'status':'stopped_early'}))
        archive.cleanup(self.run,True)
        self.assertFalse(obsolete.exists());self.assertTrue(self.weight.exists())

    def test_corrupt_archive_blocks_deletion_and_names_cannot_escape(self):
        with self.assertRaises(ValueError):archive.add('../outside',self.weight)
        archive.add('champion',self.weight)
        self.weight.write_bytes(b'changed')
        with self.assertRaises(ValueError):archive.cleanup(self.run,True)

    def test_launching_shell_is_ignored_but_independent_consumer_blocks(self):
        archive.add('champion',self.weight)
        process=SimpleNamespace(pid=987654,info={'cmdline':[str(self.run)]})
        with patch('psutil.process_iter',return_value=[process]), patch('psutil.Process') as current:
            current.return_value.parents.return_value=[process]
            self.assertEqual(archive.cleanup(self.run)['files'],[])
            current.return_value.parents.return_value=[]
            with self.assertRaises(ValueError):archive.cleanup(self.run,True)


if __name__=='__main__':unittest.main()
