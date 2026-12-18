"""Create a weights-only frozen-champion residual model; never overwrite sources."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import torch
from tetris_ai.context_spatial import ChampionResidualV2


def migrate(source,destination,config=None,seed=42):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination.exists() or source==destination:raise FileExistsError(destination)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=ChampionResidualV2.from_checkpoint(source,**(config or {}))
    revision=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    files=['tetris_ai/context_spatial.py','tetris_ai/model.py','tools/models/migrate_context_spatial.py']
    code={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    metadata=dict(source=str(source),source_sha256=before,seed=seed,git_revision=revision,code_sha256=code,
                  initialization='frozen original classic_onehot + zero-output correction',
                  training='Weights only. Fresh optimizer, replay, target=online and step0 required.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as f:
        torch.save(dict(format_version=model.observation_version,architecture=model.architecture,
            model_config=model.model_config,scalar_feature_dim=model.scalar_feature_dim,
            recovery_weight=model.recovery_weight,state_dict=model.state_dict(),migration=metadata),f)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=before:raise RuntimeError('Source changed during migration')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--model-config',type=Path);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();print(json.dumps(migrate(a.source,a.destination,json.loads(a.model_config.read_text()) if a.model_config else None,a.seed),indent=2))
