import argparse
from pathlib import Path
import torch
from .context_spatial_v2 import ChampionResidualV2,save_weights,load_weights

def main():
    p=argparse.ArgumentParser(description='Create a protected-source, weights-only residual checkpoint')
    p.add_argument('source',type=Path); p.add_argument('destination',type=Path)
    p.add_argument('--width',type=int,default=64); p.add_argument('--encoding',choices=['onehot','flat','mask','hybrid'],default='mask')
    p.add_argument('--no-cross',action='store_true'); p.add_argument('--self-attention',action='store_true'); p.add_argument('--auxiliary',action='store_true'); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); torch.manual_seed(a.seed)
    if a.destination.exists(): p.error('Destination already exists')
    m=ChampionResidualV2.from_checkpoint(a.source,width=a.width,encoding=a.encoding,cross_attention=not a.no_cross,self_attention=a.self_attention,auxiliary=a.auxiliary)
    a.destination.parent.mkdir(parents=True,exist_ok=True); save_weights(m,a.destination); load_weights(a.destination)
    print('Saved weights-only checkpoint:',a.destination,m.config)
if __name__=='__main__': main()
