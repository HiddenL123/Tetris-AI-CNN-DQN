"""Model preparation before a separately authorized solo session."""
from dataclasses import dataclass
from pathlib import Path
import time


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    info = path.stat()
    if not path.is_file():
        raise ValueError('Select a model weights file')
    return str(path), info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class PreparedModel:
    model: object
    identity: tuple
    timings: dict

    def matches(self, path):
        try:
            return self.identity == fingerprint(path)
        except (OSError, ValueError):
            return False


def prepare_model(path, activity=lambda message: None):
    """Load on a disarmed worker, with separate stage timings."""
    identity = fingerprint(path)
    timings = {}
    started = time.perf_counter()
    activity('Loading PyTorch and model code (disarmed)')
    import torch
    from tetris_ai.model import load_multiplayer_weights
    timings['import_seconds'] = time.perf_counter()-started
    stage = time.perf_counter()
    activity('Initializing CPU runtime (disarmed)')
    torch.set_num_threads(2)
    timings['runtime_seconds'] = time.perf_counter()-stage
    stage = time.perf_counter()
    activity('Loading model weights (disarmed)')
    model = load_multiplayer_weights(Path(identity[0]), 'cpu').eval()
    timings['weights_seconds'] = time.perf_counter()-stage
    if fingerprint(path) != identity:
        raise ValueError('Model file changed during loading; load again')
    timings['total_seconds'] = time.perf_counter()-started
    return PreparedModel(model, identity, timings)


def session_model(args, activity=lambda message: None):
    """Never reload a GUI-prepared model after the user arms playback."""
    prepared = getattr(args, 'prepared_model', None)
    if prepared is not None:
        if not prepared.matches(args.model):
            raise ValueError('Prepared model no longer matches selected weights; reload while disarmed')
        return prepared
    if getattr(args, 'require_prepared_model', False):
        raise ValueError('Model is not prepared; load it while disarmed')
    return prepare_model(args.model, activity)
