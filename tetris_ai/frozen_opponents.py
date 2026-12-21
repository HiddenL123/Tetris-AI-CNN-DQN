"""Fixed, version-aware opponents with checkpointed selection RNG and weights."""
import hashlib
import random
from pathlib import Path

import torch
from .model import build_model,checkpoint_model_config


class FrozenOpponents:
    def __init__(self, state, device):
        self.state = state
        self.models = []
        # Loading opponents must not advance the learner's initialization RNG.
        with torch.random.fork_rng(devices=[]):
            for entry in state['entries']:
                model = build_model(entry['format_version'],entry.get('architecture','classic'),checkpoint_model_config(entry))
                model.load_state_dict(entry['state_dict'])
                model.recovery_weight = entry['recovery_weight']
                self.models.append(model.to(device).eval().requires_grad_(False))

    @classmethod
    def from_config(cls, config, device):
        probability = float(config['probability'])
        paths = config.get('models', [])
        if not 0 <= probability <= 1 or (probability > 0 and not paths):
            raise ValueError('Frozen opponents require a probability in [0,1] and models when positive')
        entries = []
        names=config.get('names')
        if names is not None and len(names)!=len(paths):raise ValueError('Opponent names must match paths')
        for i,filename in enumerate(paths):
            path = Path(filename).resolve()
            entry = torch.load(path, map_location='cpu', weights_only=True)
            if entry.get('format_version') not in (4, 5):
                raise ValueError('Frozen training opponents must use observation version 4 or 5')
            entry.update(name=names[i] if names is not None else path.stem, source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            entries.append(entry)
        if len({e['name'] for e in entries}) != len(entries):
            raise ValueError('Frozen opponent filenames must have distinct stems')
        state = dict(probability=probability, entries=entries, rng=random.Random(config.get('seed', 61042)),
                     active=None, started=0, selected={e['name']: 0 for e in entries})
        return cls(state, device)

    @property
    def active_model(self):
        index = self.state['active']
        return None if index is None else self.models[index]

    @property
    def active_name(self):
        index = self.state['active']
        return None if index is None else self.state['entries'][index]['name']

    def choose(self, env):
        self.state['started'] += 1
        self.state['active'] = None
        if self.state['rng'].random() < self.state['probability']:
            index = self.state['rng'].randrange(len(self.models))
            self.state['active'] = index
            self.state['selected'][self.active_name] += 1
        env.set_opponent_model(self.active_model)
        return self.active_model

    def summary(self):
        return dict(probability=self.state['probability'], started=self.state['started'],
                    selected=dict(self.state['selected']), active=self.active_name,
                    models=[{k: e[k] for k in ('name', 'source', 'sha256', 'format_version')}
                            for e in self.state['entries']])
