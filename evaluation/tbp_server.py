"""Run a frozen model as an offline TBP engine (stdin/stdout)."""
import argparse
import contextlib
import json
import sys
from types import SimpleNamespace
import numpy as np
import torch
from curriculum.distillation.run_dynamic_policy import engine
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.rules import PROFILES
from tetris_ai.tbp import PIECES,encode_move,resolve_move,after_geometry,possible_bags,piece_for
from tetris_ai.tbp_policy import LocalPolicy,policy_args

class Game:
    def __init__(self,rules):
        self.rules=rules;self.active=False;self.turn=0

    def start(self,msg):
        rows=msg['board']
        if len(rows)!=40 or any(len(r)!=10 for r in rows):raise ValueError('Expected TBP 40x10 board')
        if any(c is not None and c not in PIECES+'G' for row in rows for c in row):
            raise ValueError('Unknown cell')
        if any(c is not None for row in rows[22:] for c in row):raise ValueError('Occupied rows above model height')
        self.geometry=[[int(c is not None) for c in row] for row in rows[:22][::-1]]
        self.hold=-1 if msg['hold'] is None else PIECES.index(msg['hold'])
        self.queue=[PIECES.index(p) for p in msg['queue']]
        self.combo=int(msg['combo'])-1;self.b2b=bool(msg['back_to_back'])
        if self.combo< -1:raise ValueError('Negative TBP combo')
        self.stream=list(self.queue);self.offset=0;self.turn=0;self.active=True

    def board(self):
        if not self.active or len(self.queue)<6:raise ValueError('Need active piece plus five public previews')
        b=VersusBoard(self.rules,seed=0)
        b.board=[r[:] for r in self.geometry];b.current_piece=self.queue[0];b.queue=self.queue[1:6]
        b.held_piece=self.hold;b.combo=self.combo;b.back_to_back=int(self.b2b)
        b.current_pos=[3,0];b.current_rotation=0;b.hold_used=False;b.last_move=None
        b.game_over=not b.is_valid_position(b._get_rotated_piece(0),b.current_pos)
        # At a midgame start the bag phase is not transmitted by TBP.
        # Infer possible remainder sets from observed public pieces, and
        # select a deterministic compatible hypothesis, never a private tail.
        states=possible_bags(self.stream[:self.offset+6])
        remaining=set(sorted(states,key=lambda s:(len(s),tuple(sorted(s))))[0])
        return b,SimpleNamespace(queue=list(b.queue),remaining=remaining,
            sample=lambda count,rng:sample_remaining(remaining,count,rng))

    def play(self,move):
        b,_=self.board()
        _,result,_=resolve_move(b,[move])
        if result is None:raise ValueError('Invalid play')
        action,_=result
        g=after_geometry(b,action)
        lines=int((np.asarray(b.board).sum()+4-np.asarray(g).sum())//10)
        self.geometry=g;self.combo=self.combo+1 if lines else -1
        if lines:self.b2b=lines==4 or move['spin']!='none'
        draws=1+int(action[2] and self.hold==-1)
        if action[2]:self.hold=b.current_piece
        self.queue=self.queue[draws:];self.offset+=draws;self.turn+=1

def sample_remaining(remaining,count,rng):
    out=[];r=sorted(remaining)
    while len(out)<count:
        rng.shuffle(r);out.extend(r);r=list(range(7))
    return out[:count]

def main():
    p=argparse.ArgumentParser(description=__doc__);policy_args(p)
    p.add_argument('--profile',choices=list(PROFILES),default='balanced')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();wire=sys.stdout
    def send(msg):wire.write(json.dumps(msg,separators=(',',':'))+'\n');wire.flush()
    with contextlib.redirect_stdout(sys.stderr):
        torch.set_num_threads(a.threads);engine();policy=LocalPolicy(a);game=Game(PROFILES[a.profile])
        try:
            send(dict(type='info',name='Tetris AI '+a.policy,version='tbp-mvp-1',author='Tetris AI',features=[]))
            for line in sys.stdin:
                try:
                    msg=json.loads(line);kind=msg.get('type')
                    if kind=='quit':break
                    if kind=='rules':send(dict(type='ready'))
                    elif kind=='start':game.start(msg)
                    elif kind=='stop':game.active=False
                    elif kind=='new_piece':
                        if not game.active:raise ValueError('No active game')
                        piece=PIECES.index(msg['piece']);game.queue.append(piece);game.stream.append(piece)
                    elif kind=='play':game.play(msg['move'])
                    elif kind=='suggest':
                        b,t=game.board()
                        move=policy.pick(b,t,a.seed+game.turn) if not b.game_over else None
                        send(dict(type='suggestion',moves=[] if move is None else [encode_move(b,move[0])]))
                except Exception as e:
                    print(repr(e),file=sys.stderr,flush=True)
                    send(dict(type='error',reason='invalid_state_or_engine_error'))
        finally:policy.close()

if __name__=='__main__':main()
