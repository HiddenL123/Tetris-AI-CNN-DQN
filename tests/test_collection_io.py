import copy
from pathlib import Path
import tempfile
import unittest

from tetris_ai.collection_io import writer_lock, next_shard_index
from curriculum.external.run_external_curriculum import pin_import
from curriculum.run_curriculum_v6 import game_seed


class CollectionSafetyTests(unittest.TestCase):
    def test_orphan_shards_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(next_shard_index(root),0)
            (root/'game_0000000.json').write_text('{}')
            (root/'game_0000001.pt').write_bytes(b'orphan')
            (root/'game_0000002.pt.tmp').write_bytes(b'incomplete temporary')
            self.assertEqual(next_shard_index(root),2)
            self.assertEqual((root/'game_0000001.pt').read_bytes(),b'orphan')

    def test_exclusive_writer_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bank.lock'
            with writer_lock(path):
                with self.assertRaises(RuntimeError):
                    with writer_lock(path): pass
            with writer_lock(path): pass

    def test_immutable_batches_and_shared_settings(self):
        settings={}; sig=dict(input_sha256='one',teacher='fixed',depth=4,seed=7)
        pin_import(settings,sig,Path('batch1'),True)
        pin_import(settings,dict(sig,input_sha256='two'),Path('batch2'),True)
        self.assertEqual(len(settings['imports']),2)
        for changed in [dict(sig,input_sha256='changed'),dict(sig,depth=3)]:
            with self.assertRaises(ValueError): pin_import(copy.deepcopy(settings),changed,Path('batch1'),True)
        with self.assertRaises(ValueError): pin_import(settings,sig,Path('batch1'),False)

    def test_legacy_pin_is_not_silently_relaxed(self):
        sig=dict(input_sha256='one',teacher='fixed',depth=4)
        settings={}; pin_import(settings,sig,Path('input'))
        with self.assertRaises(ValueError): pin_import(settings,dict(sig,input_sha256='two'),Path('input'))
        with self.assertRaises(ValueError): pin_import(settings,sig,Path('input'),True)

    def test_scheduling_keeps_split_streams_distinct(self):
        natural=[game_seed(75101,s,0) for s in ('validation','test','train')]
        reordered=[game_seed(75101,s,0) for s in ('validation','train','test')]
        self.assertEqual(set(natural),set(reordered))
        self.assertEqual(len(set(natural)),3)
