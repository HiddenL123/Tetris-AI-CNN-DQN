import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from external_clients.client_paths import calibration_path,session_path,recordings_path,migrate


class ClientPathsTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(calibration_path('jstris'),Path('client_data/jstris-calibration.json'))
        self.assertEqual(recordings_path('tetrio'),Path('client_data/tetrio-recordings'))
        self.assertEqual(session_path('jstris').parent,Path('client_data'))
        with self.assertRaises(ValueError):
            calibration_path('../other')

    def test_migration_preserves_training_and_exact_contents(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source=Path(tmp)/'logs'
            destination=Path(tmp)/'client_data'
            source.mkdir()
            names=['jstris-calibration.json','jstris-calibration-2.json',
                   'jstris-visual-debug-20261218-040539-778351.zip',
                   'tetrio-visual-20261218-040539']
            for name in names:
                (source/name).write_bytes(b'private')
            (source/'jstris-recordings').mkdir()
            (source/'jstris-recordings'/'record.zip').write_bytes(b'archive')
            (source/'training-run').mkdir()
            (source/'training-run'/'model.pth').write_bytes(b'weights')
            (source/'jstris-visual-training-notes.txt').write_bytes(b'notes')
            self.assertEqual(len(migrate(source,destination)),5)
            self.assertFalse(destination.exists())
            migrate(source,destination,apply=True)
            for name in names:
                self.assertEqual((destination/name).read_bytes(),b'private')
                self.assertFalse((source/name).exists())
            self.assertEqual((destination/'jstris-recordings'/'record.zip').read_bytes(),b'archive')
            self.assertEqual((source/'training-run'/'model.pth').read_bytes(),b'weights')
            self.assertTrue((source/'jstris-visual-training-notes.txt').exists())
            self.assertEqual(migrate(source,destination),[])

    def test_conflict_aborts_before_any_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'logs'
            destination=Path(tmp)/'client_data'
            source.mkdir()
            destination.mkdir()
            (source/'jstris-calibration.json').write_bytes(b'old')
            (source/'tetrio-calibration.json').write_bytes(b'old')
            (destination/'tetrio-calibration.json').write_bytes(b'new')
            with self.assertRaises(FileExistsError):
                migrate(source,destination,apply=True)
            self.assertTrue((source/'jstris-calibration.json').exists())
            self.assertEqual((destination/'tetrio-calibration.json').read_bytes(),b'new')


if __name__=='__main__':
    unittest.main()
