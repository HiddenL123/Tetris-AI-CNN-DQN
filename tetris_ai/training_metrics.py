"""Checkpointable, bounded rolling statistics over completed training episodes."""
from collections import deque


class EpisodeWindow:
    def __init__(self, size=100):
        if size < 1:
            raise ValueError('Episode window must be positive')
        self.size = size
        self.episodes = deque(maxlen=size)
        self.pending = dict(steps=0, seconds=0., updates=0, base=0., recovery=0.)

    def step(self, parts, seconds):
        self.pending['steps'] += 1
        self.pending['seconds'] += seconds
        for key in ('base', 'recovery'):
            self.pending[key] += parts.get(key, 0.)

    def update(self, loss, td_error, base_q):
        self.pending['updates'] += 1
        for key, value in dict(loss=loss, td_error=td_error, base_q=base_q).items():
            self.pending['optimizer_'+key] = self.pending.get('optimizer_'+key, 0.) + value

    def finish(self, metrics, guided=False, frozen=False):
        record = dict(self.pending)
        record.update({k: metrics.get(k, 0.) for k in
                       ('pieces', 'sent', 'cancelled', 'peak_holes', 'peak_height', 'recovery_start')})
        record.update(win=int(metrics['outcome']=='win'), loss=int(metrics['outcome']=='loss'),
                      capped=int(metrics['outcome']=='capped'), guided=int(guided), frozen=int(frozen))
        self.episodes.append(record)
        self.pending = dict(steps=0, seconds=0., updates=0, base=0., recovery=0.)
        return self.summary()

    def summary(self):
        rows = self.episodes
        if not rows:
            return {}
        def total(key): return sum(r.get(key, 0.) for r in rows)
        n = len(rows); pieces = total('pieces'); decided = total('win') + total('loss')
        game = {k: total(k)/n for k in ('pieces', 'sent', 'cancelled', 'peak_holes', 'peak_height')}
        game.update(win_rate=total('win')/decided if decided else None,
                    loss_fraction=total('loss')/n, cap_fraction=total('capped')/n,
                    attack_per_piece=total('sent')/pieces if pieces else None)
        # Diagnostics are weighted by actual placements/updates, not by episode length equally.
        learn = {k: total('optimizer_'+k)/total('updates') for k in ('loss', 'td_error', 'base_q')} if total('updates') else {}
        reward = {k+'_per_piece': total(k)/total('steps') for k in ('base', 'recovery')} if total('steps') else {}
        context = dict(episodes=n, decided_games=decided, guided_fraction=total('guided')/n,
                       recovery_fraction=total('recovery_start')/n, cnn_opponent_fraction=total('frozen')/n)
        prefix = f'last_{self.size}_episodes'
        return {prefix: game, prefix+'_learning': learn, prefix+'_reward': reward,
                prefix+'_context': context,
                prefix+'_performance': dict(steps_per_second=total('steps')/total('seconds')) if total('seconds') else {}}
