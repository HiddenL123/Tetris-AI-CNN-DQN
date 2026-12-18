"""Deterministic demonstration sampling independent of gameplay and replay RNG."""
import math
from pathlib import Path
import random

from curriculum.run_curriculum_v6 import Bank, read_json
from curriculum.legacy.run_curriculum_v5 import loss_node


def open_bank(path, weight, signature=None):
    if not 0 < weight < math.inf:
        raise ValueError('Require a finite positive tactical weight')
    bank = Bank(Path(path), cache=4)
    actual = bank.signature()
    if actual != read_json(Path(path)/'complete.json')['signature'] or signature not in (None, actual):
        raise ValueError('Tactical bank signature mismatch')
    if not bank.refs['train']:
        raise ValueError('Empty tactical training split')
    return bank


def sample_loss(bank, model, device, seed, step, margin):
    rng = random.Random(f'tactical:{seed}:{step}')
    row = bank.get(rng.choice(bank.refs['train']))
    nodes = row['nodes']
    index = 0 if len(nodes)==1 or rng.random()<.5 else rng.randrange(1,len(nodes))
    return loss_node(model,nodes[index],device,margin), row.get('augmentation',{}).get('category','original')
