"""Unassisted, fixed-seed evaluation shared by the CLI and training monitor."""
import statistics
import torch
from .multiplayer import BattleMatch, OPPONENTS
from .rules import PROFILES


def summarize(results):
    if not results:
        raise ValueError("Cannot summarize zero games")
    return dict(
        games=len(results),
        **{name: sum(r["outcome"] == outcome for r in results)
           for name, outcome in (("wins", "win"), ("losses", "loss"),
                                 ("draws", "draw"), ("capped", "capped"))},
        win_rate=statistics.mean(r["outcome"] == "win" for r in results),
        mean_pieces=statistics.mean(r["pieces"] for r in results),
        median_pieces=statistics.median(r["pieces"] for r in results),
        mean_lines=statistics.mean(r["lines"] for r in results),
        mean_sent=statistics.mean(r["sent"] for r in results),
        zero_clear_fraction=statistics.mean(r["lines"] == 0 for r in results),
        mean_peak_holes=statistics.mean(r["peak_holes"] for r in results),
        opening_q_bias=statistics.mean(r["opening_base_q"]-r["base_return"] for r in results),
        terminal_q_mae=statistics.mean(abs(r["terminal_base_q"]-r["terminal_base_reward"])
                                     for r in results),
    )


def selection_score(summary):
    """Prefer wins, then consistent survival, then outgoing damage. Caps aren't wins."""
    return (summary["win_rate"], summary["median_pieces"], summary["mean_sent"])


def evaluate_model(model, episodes=20, seed=1000, max_pieces=1000, render=False,
                   profile="all", opponent="all", player_pps=1., discount=.99,
                   verbose=True):
    if episodes <= 0 or max_pieces <= 0 or not 0 < discount <= 1:
        raise ValueError("Positive episode count/cap and discount in (0,1] required")
    if profile not in ("all", *PROFILES) or opponent not in ("all", *OPPONENTS):
        raise ValueError("Unknown evaluation profile/opponent")
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    results = []
    try:
        with torch.no_grad():
            for rule in (PROFILES if profile == "all" else [profile]):
                for style in (OPPONENTS if opponent == "all" else [opponent]):
                    group = []
                    for episode in range(episodes):
                        # BattleMatch owns its RNGs; evaluation must not reseed training.
                        env = BattleMatch(rule, style, seed+episode, max_pieces, player_pps,
                                          recovery_weight=model.recovery_weight,
                                          observation_version=model.observation_version)
                        done, base_return, multiplier = False, 0., 1.
                        opening_q = None
                        while not done:
                            entries = list(env.get_next_states().items())
                            values = model.batch_predict([v[0] for _, v in entries], device)
                            index = max(range(len(values)), key=values.__getitem__)
                            action, (state, sequence) = entries[index]
                            base_q = values[index] + (float(state[1][-1])
                                                      if model.observation_version >= 4 else 0.)
                            if opening_q is None:
                                opening_q = base_q
                            _, done = env.step(action, sequence, mode="realistic", render=render)
                            base_return += multiplier * env.last_reward_parts["base"]
                            multiplier *= discount
                        result = dict(seed=seed+episode, **env.metrics(), base_return=base_return,
                                      opening_base_q=opening_q, terminal_base_q=base_q,
                                      terminal_base_reward=env.last_reward_parts["base"])
                        results.append(result)
                        group.append(result)
                        if verbose:
                            print(result, flush=True)
                    if verbose:
                        print(f"{rule}/{style}: {summarize(group)}", flush=True)
    finally:
        model.train(training)
    return results
