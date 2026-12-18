"""Read-only local LR probe for Adam. Call between optimizer steps with fixed batches.
Closures must return scalar losses without backward(), sampling, or target updates.
"""
import math
import torch


def diagnose_lr(model, optimizer, dqn_loss, tactical_loss=None,
                rates=(0, 1e-7, 3e-7, 1e-6, 3e-6), max_grad_norm=None):
    if type(optimizer) is not torch.optim.Adam:
        raise TypeError('Expected torch.optim.Adam')
    if len(optimizer.param_groups) != 1:
        raise ValueError('Probe assumes one Adam parameter group')
    group = optimizer.param_groups[0]
    if group.get('maximize') or group.get('decoupled_weight_decay'):
        raise ValueError('Only standard minimizing Adam is supported')
    if any(not math.isfinite(r) or r < 0 or r > 3e-6 for r in rates):
        raise ValueError('Rates must be between 0 and 3e-6')
    p = [x for x in group['params'] if x.requires_grad]
    if not p:
        raise ValueError('No trainable parameters')
    modes = [(m, m.training) for m in model.modules()]
    original = [x.detach().clone() for x in p]
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    def dot(a, b):
        return sum((x.detach().double() * y.detach().double()).sum().item()
                   for x, y in zip(a, b) if x is not None and y is not None)
    def grads(loss, graph=False):
        return torch.autograd.grad(loss, p, allow_unused=True, create_graph=graph)
    def restore_buffers():
        with torch.no_grad():
            for b, saved in buffers:
                b.copy_(saved)
    try:
        model.eval()
        with torch.enable_grad():
            loss = dqn_loss()
            g = grads(loss)
            gg = dot(g, g)
            clip = min(1., max_grad_norm / (math.sqrt(gg) + 1e-6)) if max_grad_norm is not None else 1.
            b1, b2 = group['betas']
            direction = []
            with torch.no_grad():
                for x, grad in zip(p, g):
                    if grad is None:
                        direction.append(torch.zeros_like(x))
                        continue
                    state = optimizer.state.get(x, {})
                    step = int(state.get('step', 0)) + 1
                    a = grad.detach() * clip + group['weight_decay'] * x
                    m = b1 * state.get('exp_avg', torch.zeros_like(x)) + (1-b1)*a
                    v = b2 * state.get('exp_avg_sq', torch.zeros_like(x)) + (1-b2)*a.square()
                    if group['amsgrad']:
                        v = torch.maximum(v, state.get('max_exp_avg_sq', torch.zeros_like(x)))
                    direction.append((m/(1-b1**step)) / ((v/(1-b2**step)).sqrt()+group['eps']))
            slope = dot(g, direction)
            baseline = float(loss.detach())
            del loss, g
            restore_buffers()
            alignment = tactical_slope = tactical_baseline = None
            if tactical_loss is not None:
                t = tactical_loss()
                tactical_baseline = float(t.detach())
                tg = grads(t)
                # Recompute DQN gradient on identical fixed data.
                restore_buffers()
                dg = grads(dqn_loss())
                denom = math.sqrt(dot(tg,tg)*dot(dg,dg))
                alignment = dot(tg,dg)/denom if denom else None
                tactical_slope = -dot(tg,direction)
                del t, tg, dg
            restore_buffers()
            curvature = None
            hvp_error = None
            try:
                graph_g = grads(dqn_loss(), graph=True)
                terms = [(a*b).sum() for a,b in zip(graph_g,direction) if a is not None and a.requires_grad]
                if terms:
                    hv = grads(sum(terms))
                    curvature = dot(hv,direction)
                    del hv
                del graph_g, terms
            except RuntimeError as exc:
                hvp_error = str(exc)
            optimum = slope/curvature if curvature is not None and curvature > 0 and slope > 0 else None
            rows = []
            with torch.no_grad():
                for lr in sorted(set(rates)):
                    for x, saved, d in zip(p, original, direction):
                        x.copy_(saved - lr*d)
                    restore_buffers()
                    dl = float(dqn_loss()) - baseline
                    restore_buffers()
                    tl = float(tactical_loss()) - tactical_baseline if tactical_loss is not None else None
                    rows.append(dict(lr=lr, dqn_change=dl, tactical_change=tl,
                                     predicted_change=-lr*slope + .5*lr*lr*curvature if curvature is not None else None))
            return dict(dqn_loss=baseline, tactical_loss=tactical_baseline,
                        adam_descent_slope=slope, directional_curvature=curvature,
                        local_optimal_lr=optimum, capped_optimal_lr=min(optimum,3e-6) if optimum is not None else None,
                        gradient_cosine=alignment, tactical_directional_derivative=tactical_slope,
                        hvp_error=hvp_error, sweep=rows)
    finally:
        with torch.no_grad():
            for x, saved in zip(p, original):
                x.copy_(saved)
            restore_buffers()
        for m, mode in modes:
            m.training = mode


if __name__ == '__main__':
    import json
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(2.)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    result = diagnose_lr(model, optimizer, lambda: model.weight.square().sum(),
                         lambda: (model.weight-3).square().sum())
    assert abs(result['local_optimal_lr'] - 2.) < 1e-6
    assert abs(result['gradient_cosine'] + 1.) < 1e-9
    assert model.weight.item() == 2. and not optimizer.state
    print(json.dumps(result, indent=2))
