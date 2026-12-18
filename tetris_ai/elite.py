"""Opt-in, checkpointed opponent draws and linear generated-attack reward."""
from collections import Counter
import json
import math
import random

import numpy as np
import torch
from .model import load_multiplayer_weights
from .rating import digest

MAX_LR = 3e-6


def check_lr(rate, groups):
    if not 0 < rate <= MAX_LR or not groups or any(float(g['lr']) != rate for g in groups):
        raise ValueError(f'Expected identical Adam rates of {rate} within (0, {MAX_LR}]')


def guard_optimizer(optimizer, rate):
    check_lr(rate, optimizer.param_groups)
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: check_lr(rate, opt.param_groups))


def bonus(board, before, coefficient):
    delta = board.generated - before
    if delta < 0 or board.generated != board.sent + board.cancelled:
        raise ValueError('Invalid generated attack accounting')
    return coefficient * delta


def validate_pool(entries):
    if not entries or not math.isclose(sum(e['probability'] for e in entries), 1., abs_tol=1e-10):
        raise ValueError('Opponent probabilities must sum to one')
    if len({e['name'] for e in entries}) != len(entries):
        raise ValueError('Duplicate opponent name')
    ids = set()
    for e in entries:
        if not 0 < e['probability'] <= 1 or not 0 < e['speed'] < math.inf:
            raise ValueError('Invalid probability or speed')
        if e['kind']=='cnn':
            if e['sha256'] in ids or digest(e['path']) != e['sha256']:
                raise ValueError('Duplicate or changed CNN: '+e['name'])
            ids.add(e['sha256'])
        elif e['kind']!='heuristic' or e['name'] not in ('balanced','aggressive','defensive'):
            raise ValueError('Unknown heuristic')


class Opponents:
    def __init__(self, spec, seed, device, state):
        self.entries = spec['pool']
        validate_pool(self.entries)
        self.coefficient = spec['attack_weight']
        if not 0 <= self.coefficient < math.inf:
            raise ValueError('Invalid generated attack coefficient')
        self.state = state
        if not state:
            state.update(rng=random.Random(seed+191711), active=None,
                         counts={e['name']: Counter() for e in self.entries})
        # Keep one frozen instance per identity. Only the draw RNG and counters
        # are checkpointed. The immutable roster is pinned by hash in config.
        py, np_state = random.getstate(), np.random.get_state()
        self.models = {}
        try:
            with torch.random.fork_rng(devices=[] if str(device)=='cpu' else [torch.cuda.current_device()]):
                for e in self.entries:
                    if e['kind']=='cnn':
                        model = load_multiplayer_weights(e['path'],device).eval().requires_grad_(False)
                        self.models[e['name']] = model
        finally:
            random.setstate(py)
            np.random.set_state(np_state)

    def select(self, env, resume=False):
        if not resume:
            chosen = self.state['rng'].choices(self.entries, weights=[e['probability'] for e in self.entries])[0]
            self.state['active'] = chosen['name']
        e = next(x for x in self.entries if x['name']==self.state['active'])
        self.counter = self.state['counts'][e['name']]
        env.exposure_counts = self.counter
        model = self.models[e['name']] if e['kind']=='cnn' else None
        if not resume:
            self.counter['started'] += 1
            env.style = e['name']
            env.enemy_pps = env.player_pps * e['speed']
        elif env.style != e['name'] or env.enemy_pps != env.player_pps * e['speed']:
            raise ValueError('Restored opponent differs from checkpoint')
        env.set_opponent_model(model)
        return model

    def record(self, env, before, sent_before, extra):
        c = self.counter
        c['placements'] += 1
        c['transitions'] += 1
        c['generated'] += env.player.generated-before
        c['sent'] += env.player.sent-sent_before
        c['attack_bonus'] += extra
        for key in ('base','recovery','total'):
            c[key] += env.last_reward_parts[key]
        if env.outcome:
            c[env.outcome] += 1
            c['games'] += 1

    def report(self, run, log, step):
        rows = {}
        for e in self.entries:
            name = e['name']
            c = self.state['counts'][name]
            n = c['placements']
            other = c['opponent_placements']
            if c['cnn_decisions' if e['kind']=='cnn' else 'heuristic_decisions'] != other:
                raise ValueError('Wrong opponent action path: '+name)
            decided = c['win']+c['loss']
            stats = {k:c[k] for k in ('started','games','placements','transitions','win','loss','capped','draw')}
            stats.update(probability=e['probability'], speed_multiplier=e['speed'],
                         cnn_decisions=c['cnn_decisions'],heuristic_decisions=c['heuristic_decisions'],
                         opponent_placements=other,
                         opponent_generated_app=c['opponent_generated']/other if other else None,
                         opponent_sent_app=c['opponent_sent']/other if other else None,
                         win_rate=c['win']/decided if decided else None,
                         wins_all=c['win']/c['games'] if c['games'] else None,
                         generated_app=c['generated']/n if n else None, sent_app=c['sent']/n if n else None)
            for key in ('base','recovery','attack_bonus','total'):
                stats[key+'_per_piece'] = c[key]/n if n else None
            log.log(step, {'exposure/'+name:stats})
            rows[name] = {**e, **stats}
        if sum(r['transitions'] for r in rows.values()) != step:
            raise ValueError('Replay exposure does not match learner step')
        tmp = run/'exposure.tmp'
        tmp.write_text(json.dumps(dict(step=step, active=self.state['active'], opponents=rows),indent=2))
        tmp.replace(run/'exposure.json')
