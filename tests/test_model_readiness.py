import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from external_clients.model_readiness import PreparedModel, fingerprint, session_model
from external_clients.visual_client import DetectionError, observe


class ModelReadinessTests(unittest.TestCase):
    def test_armed_session_reuses_prepared_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pth'
            path.write_bytes(b'weights')
            prepared = PreparedModel(object(), fingerprint(path), {'total_seconds': 1.})
            args = SimpleNamespace(model=path, prepared_model=prepared, require_prepared_model=True)
            with patch('external_clients.model_readiness.prepare_model') as load:
                self.assertIs(session_model(args), prepared)
                load.assert_not_called()
                path.write_bytes(b'new weights')
                with self.assertRaisesRegex(ValueError,'reload while disarmed'):
                    session_model(args)
                load.assert_not_called()

    def test_gui_cannot_load_after_arm(self):
        args = SimpleNamespace(model='model.pth', require_prepared_model=True)
        with patch('external_clients.model_readiness.prepare_model') as load:
            with self.assertRaisesRegex(ValueError,'not prepared'):
                session_model(args)
            load.assert_not_called()

    def test_cli_can_prepare_model(self):
        args = SimpleNamespace(model='model.pth')
        with patch('external_clients.model_readiness.prepare_model') as load:
            self.assertIs(session_model(args), load.return_value)
            load.assert_called_once()

    def test_mixed_initial_board_reports_fresh_game_requirement(self):
        cells = np.full((20,10),-1,dtype=np.int8)
        cells[19,0:4] = 0
        cells[3,3:7] = 4
        with patch('external_clients.visual_client.board_cells',return_value=cells):
            with self.assertRaisesRegex(DetectionError,'fresh empty game'):
                observe(None,{'board':None},np.zeros((20,10),bool))

    def test_invisible_initial_piece_has_distinct_error(self):
        cells = np.full((20,10),-1,dtype=np.int8)
        with patch('external_clients.visual_client.board_cells',return_value=cells):
            with self.assertRaisesRegex(DetectionError,'No visible active piece'):
                observe(None,{'board':None},np.zeros((20,10),bool))


if __name__ == '__main__':
    unittest.main()
