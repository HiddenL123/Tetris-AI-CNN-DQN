"""One-parameter penalized Bradley–Terry fit against fixed opponent ratings."""
import math
SCALE = 400 / math.log(10)


def estimate(rows, prior_sd=600.):
    # rows: (opponent Elo, wins, losses). No caps/draws in likelihood.
    rows = list(rows)
    n = sum(w+l for _,w,l in rows)
    if not n:
        return None, None
    if prior_sd <= 0 or any(not math.isfinite(r) or min(w,l)<0 for r,w,l in rows):
        raise ValueError('Invalid frozen rating data')
    def derivatives(r):
        g=(r-1000)/prior_sd**2
        h=1/prior_sd**2
        for opponent,w,l in rows:
            z=max(-700.,min(700.,(r-opponent)/SCALE))
            p=1/(1+math.exp(-z))
            g+=((w+l)*p-w)/SCALE
            h+=(w+l)*p*(1-p)/SCALE**2
        return g,h
    lo,hi=1000.,1000.
    span=400.
    while derivatives(lo)[0]>0: lo-=span; span*=2
    span=400.
    while derivatives(hi)[0]<0: hi+=span; span*=2
    for _ in range(70):
        mid=(lo+hi)/2
        if derivatives(mid)[0]>0: hi=mid
        else: lo=mid
    r=(lo+hi)/2
    return r,1/math.sqrt(derivatives(r)[1])
