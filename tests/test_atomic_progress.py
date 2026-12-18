from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
from rl.experiments.run_opponent_pilot import write_json


class AtomicProgressTests(unittest.TestCase):
    def test_transient_permission_error_retries_atomic_replace(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'status.json';target.write_text('{"old":true}')
            replace=Path.replace;calls=[]
            def locked_then_replace(source,destination):
                calls.append(1)
                if len(calls)<3:raise PermissionError('transient reader')
                return replace(source,destination)
            with patch.object(Path,'replace',locked_then_replace),patch('rl.experiments.run_opponent_pilot.time.sleep'):
                write_json(target,{'complete':True})
            self.assertEqual(len(calls),3)
            self.assertEqual(json.loads(target.read_text()),{'complete':True})

    def test_persistent_permission_error_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'status.json';target.write_text('{"old":true}')
            with patch.object(Path,'replace',side_effect=PermissionError('locked')) as replace,patch('rl.experiments.run_opponent_pilot.time.sleep'):
                with self.assertRaises(PermissionError):write_json(target,{'new':True})
            self.assertEqual(replace.call_count,6)
            self.assertEqual(json.loads(target.read_text()),{'old':True})


if __name__=='__main__':unittest.main()
