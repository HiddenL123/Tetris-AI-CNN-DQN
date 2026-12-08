"""Per-game clear totals from the engine's resolved line/spin classification."""
from dataclasses import dataclass,field

CLEAR_TYPES=('single','double','triple','tetris',
             'tspin_single','tspin_double','tspin_triple',
             'mini_single','mini_double','mini_triple')


@dataclass
class ClearCounts:
    counts: dict=field(default_factory=lambda:dict.fromkeys(CLEAR_TYPES,0))

    def record(self,lines,spin):
        if lines==0:return
        if spin not in ('No','T Full','T Mini'):raise ValueError('Unknown engine spin classification')
        if not 1<=lines<=4 or (spin!='No' and lines>3):raise ValueError('Invalid line/spin combination')
        key=('single','double','triple','tetris')[lines-1]
        if spin=='T Full':key='tspin_'+key
        elif spin=='T Mini':key='mini_'+key
        self.counts[key]+=1

    def snapshot(self):
        return dict(self.counts)

    def display_lines(self):
        c=self.counts
        return (f"Single {c['single']}  Double {c['double']}  Triple {c['triple']}  Tetris {c['tetris']}",
                f"T-spin: single {c['tspin_single']}  double {c['tspin_double']}  triple {c['tspin_triple']}",
                f"Mini: single {c['mini_single']}  double {c['mini_double']}  triple {c['mini_triple']}")
