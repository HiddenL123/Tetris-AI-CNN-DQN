"""Opt-in recovery-start schedule, applied only between training matches."""
import math


def validate_schedule(stages):
    if not isinstance(stages,list) or not stages:
        raise ValueError('Recovery curriculum requires nonempty stages')
    previous=-1
    for stage in stages:
        if set(stage)!= {'step','probability','min_lines','max_lines'}:
            raise ValueError('Invalid recovery stage fields')
        step,low,high=(stage[k] for k in ('step','min_lines','max_lines'))
        p=stage['probability']
        if any(type(x) is not int for x in (step,low,high)) or step<=previous:
            raise ValueError('Recovery stage steps must increase')
        if not 1<=low<=high<=8 or not math.isfinite(p) or not 0<=p<=1:
            raise ValueError('Invalid recovery probability or line range')
        previous=step
    return stages


def apply_schedule(env, stages, step):
    active=None
    for stage in stages:
        if step>=stage['step']:active=stage
    if active is not None:
        env.recovery_probability=active['probability']
        env.recovery_lines=(active['min_lines'],active['max_lines'])
    return active
