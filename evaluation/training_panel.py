"""Matched, equal-speed CNN games for quick validation, without ladder writes."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation.run_ladder import load_policy, play
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES


def training_panel(root=Path('best_models')):
    paths = json.loads((root/'training_opponents.json').read_text(encoding='utf-8-sig'))
    archive = json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    entries = []
    for filename in paths:
        path = Path(filename)
        name = path.parent.name
        # The roster uses the newer name for this archived snapshot.
        key = 'old_seed2_160k' if name == 'dqn_seed2_160k' and name not in archive else name
        expected = archive[key]['files']['weights']['sha256']
        if digest(path) != expected:
            raise ValueError(f'Archive hash mismatch for {name}')
        entries.append(dict(name=name, path=filename, kind='cnn', id=expected))
    if not entries or any(len({e[k] for e in entries}) != len(entries) for k in ('name','id')):
        raise ValueError('Training panel must contain distinct named CNN weights')
    return entries


def evaluate_panel(model, entries, episodes, seed, cap, player_pps, *, track_offense=False):
    device = next(model.parameters()).device
    training = model.training
    python_state, numpy_state = random.getstate(), np.random.get_state()
    games = []
    try:
        model.eval()
        devices = [device.index] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            for entry in entries:
                other = load_policy(entry, device)
                for profile in PROFILES:
                    for value in range(seed, seed+episodes):
                        for seat in ('first','second'):
                            a,b = (model,other) if seat=='first' else (other,model)
                            options = dict(track_offense=True) if track_offense else {}
                            outcome, details = play(a,b,profile,value,cap=cap,player_pps=player_pps,**options)
                            if seat=='second':
                                outcome = {'win':'loss','loss':'win'}.get(outcome,outcome)
                            games.append(dict(seed=value, profile=profile, opponent=entry['name'],
                                              seat=seat, outcome=outcome, prediction_kind='match',
                                              **details[seat]))
                del a,b,other
    finally:
        model.train(training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return games
