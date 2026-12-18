"""Opt-in, thread-local wall-clock instrumentation; no control changes."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter_ns

_active = ContextVar('observation_timing', default=None)


class TimingCollector:
    def __init__(self):
        self.stack = []
        self.stages = {}

    def call(self, stage, fn, *args, **kwargs):
        # Distinguish the same operation during movement, verification,
        # startup, planning and background video. No per-call journal writes.
        path = '/'.join([frame[0] for frame in self.stack] + [stage])
        frame = [stage, 0]
        self.stack.append(frame)
        start = perf_counter_ns()
        failed = True
        try:
            result = fn(*args, **kwargs)
            failed = False
            return result
        finally:
            elapsed = perf_counter_ns() - start
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            stats = self.stages.setdefault(path, [0,0,0,0,0])
            stats[0] += 1
            stats[1] += elapsed
            stats[2] += max(0, elapsed-frame[1])
            stats[3] = max(stats[3], elapsed)
            stats[4] += int(failed)

    def summary(self):
        return {path: dict(calls=n, total_ms=round(total/1e6,3),
                           self_ms=round(own/1e6,3),
                           mean_ms=round(total/n/1e6,3),
                           max_ms=round(maximum/1e6,3), errors=errors)
                for path,(n,total,own,maximum,errors) in sorted(self.stages.items())}


def timed_call(stage, fn, *args, **kwargs):
    collector = _active.get()
    if collector is None:
        return fn(*args, **kwargs)
    return collector.call(stage, fn, *args, **kwargs)


def profiled(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            return timed_call(stage,fn,*args,**kwargs)
        return wrapped
    return decorate


@contextmanager
def timing_session(emit, stream='session'):
    """Collect only when requested; summarize even after a failed observation."""
    if emit is None:
        yield
        return
    collector = TimingCollector()
    token = _active.set(collector)
    started = perf_counter_ns()
    try:
        yield
    finally:
        _active.reset(token)
        try:
            emit('stage_timing_summary', stream=stream,
                 elapsed_ms=round((perf_counter_ns()-started)/1e6,3),
                 stages=collector.summary())
        except Exception:
            # Diagnostic sinks cannot be allowed to change session behavior.
            pass
