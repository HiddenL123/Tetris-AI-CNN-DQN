"""Placement counters shared by competitive and empty-opponent benchmarks."""
from collections import Counter
from .learning import board_health

CLEARS = ('single','double','triple','tetris','full_1','full_2','full_3',
          'mini_1','mini_2','mini_3','mini_0','full_0')


class Tracker:
    def __init__(self):
        self.moves = self.drought = 0
        self.stats = Counter()
        self.sizes = Counter()

    def observe(self, board):
        self.moves += 1
        s = self.stats
        n, spin, chain = board.last_lines, board.last_spin, board.back_to_back
        if n == 4:
            s['tetris'] += 1
        elif spin in ('T Full','T Mini'):
            s[('full_' if spin=='T Full' else 'mini_')+str(n)] += 1
        elif n:
            s[CLEARS[n-1]] += 1
        if n:
            s['combo_attack'] += board.rules.combo[min(max(0,board.combo),len(board.rules.combo)-1)]
            if chain >= 2:
                s['b2b_attack'] += board.rules.b2b_bonus
            excavated = getattr(board,'last_excavated',0)
            s['excavated_lines'] += excavated
            s['clean_lines'] += n-excavated
            s['excavating_clears' if excavated else 'clean_clears'] += 1
        self.sizes[str(board.last_attack)] += 1
        self.drought = 0 if board.last_attack else self.drought+1
        s['max_drought'] = max(s['max_drought'],self.drought)
        s['b2b_active'] += int(chain>0)
        s['max_chain'] = max(chain,s['max_chain'])
        health = board_health(board.board[board.hidden_rows:])
        for k in ('holes','height'):
            s['peak_'+k] = max(s['peak_'+k],health[k])

    def finish(self, board, moves):
        if moves != self.moves or board.generated != board.sent+board.cancelled or (
                sum(int(k)*v for k,v in self.sizes.items()) != board.generated):
            raise ValueError('Inconsistent placement or attack totals')
        return dict(self.stats, sizes=dict(self.sizes), survived=not board.game_over,
                    pieces=moves, lines=board.lines_cleared, generated=board.generated,
                    sent=board.sent,cancelled=board.cancelled,received=board.received)


def summarize(games):
    from tetris_ai.evaluation import summarize as outcomes
    totals = Counter()
    sizes = Counter()
    for g in games:
        totals.update({k:v for k,v in g.items() if isinstance(v,(float,int))})
        sizes.update(g['sizes'])
    n = totals['pieces']
    if not n:
        raise ValueError('No placements recorded')
    result = outcomes(games)
    result.update({k+'_app':totals[k]/n for k in ('generated','sent','cancelled')})
    result.update({k+'_per100':100*totals[k]/n for k in CLEARS})
    result.update(pieces=n, survival=totals['survived']/len(games),
                  mean_peak_height=totals['peak_height']/len(games),
                  generated_per_line=totals['generated']/totals['lines'] if totals['lines'] else None,
                  combo_attack=totals['combo_attack'], b2b_attack=totals['b2b_attack'],
                  combo_app=totals['combo_attack']/n, b2b_app=totals['b2b_attack']/n,
                  b2b_uptime=totals['b2b_active']/n, attack_sizes=dict(sizes),
                  mean_longest_chain=totals['max_chain']/len(games),
                  longest_chain=max(g.get('max_chain',0) for g in games),
                  max_drought=max(g.get('max_drought',0) for g in games),
                  excavated_lines=totals['excavated_lines'], clean_lines=totals['clean_lines'],
                  excavating_clears_per100=100*totals['excavating_clears']/n,
                  clean_clears_per100=100*totals['clean_clears']/n)
    return result
