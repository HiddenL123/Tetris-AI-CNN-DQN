"""Unassisted, fixed-seed evaluation shared by the CLI and training monitor."""
import statistics
import time
import torch
from .multiplayer import BattleMatch, OPPONENTS
from .rules import PROFILES


def summarize(results):
    if not results:
        raise ValueError("Cannot summarize zero games")
    wins=sum(r['outcome']=='win' for r in results)
    losses=sum(r['outcome']=='loss' for r in results)
    decided=wins+losses
    win_rate=wins/decided if decided else None
    return dict(
        games=len(results),
        **{name: sum(r["outcome"] == outcome for r in results)
           for name, outcome in (("wins", "win"), ("losses", "loss"),
                                 ("draws", "draw"), ("capped", "capped"))},
        win_rate=win_rate,
        win_rate_decided=win_rate,
        decided_games=decided,
        win_fraction_all=wins/len(results),
        mean_pieces=statistics.mean(r["pieces"] for r in results),
        median_pieces=statistics.median(r["pieces"] for r in results),
        mean_lines=statistics.mean(r["lines"] for r in results),
        mean_sent=statistics.mean(r["sent"] for r in results),
        zero_clear_fraction=statistics.mean(r["lines"] == 0 for r in results),
        mean_peak_holes=statistics.mean(r["peak_holes"] for r in results),
        opening_q_bias=(statistics.mean(r["opening_base_q"]-r["base_return"] for r in results)
                        if all(r.get('prediction_kind','q')=='q' for r in results) else None),
        terminal_q_mae=(statistics.mean(abs(r["terminal_base_q"]-r["terminal_base_reward"])
                                     for r in results)
                        if all(r.get('prediction_kind','q')=='q' for r in results) else None),
    )


def selection_score(summary):
    """Preserve historical win-count ranking and saved selection-score compatibility.

    Reported win_rate excludes caps/draws; checkpoint ranking is intentionally
    unchanged by that reporting convention. PBT has its own count-based gate.
    """
    return (summary['wins']/summary['games'], summary["median_pieces"], summary["mean_sent"])


def evaluate_model(model, episodes=20, seed=1000, max_pieces=1000, render=False,
                   profile="all", opponent="all", player_pps=1., discount=.99,
                   verbose=True, planner=None, opponent_blind=False, measure_search=False):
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
                        planning_calls = planning_changes = planning_expanded = 0
                        decision_ms=[]; tsd=tst=tetris=0; rollout_rounds=0
                        search_profile={k:0. for k in ('candidate_ms','inference_ms','simulation_ms','cache_ms','cache_hits','evaluated_candidates','predictions',
                                             'pathless_candidates','root_duplicates','geometry_cache_hits','geometry_cache_misses',
                                             'sample_hits','sample_misses','frontier_duplicates','graph_hits','graph_nodes','expansion_hits','expansion_misses',
                                             'unique_boards','unique_public_states','unique_sampled_states',
                                             'reroot_matches','reroot_nodes','reroot_inputs','reroot_q_hits','reroot_edges','reroot_visits',
                                             'retained_nodes','retained_bytes')}
                        session_cache=None
                        if planner is not None:
                            from .bag_search import PublicBagTracker, choose
                            tracker=PublicBagTracker(env.player.current_piece,env.player.queue)
                            from . import native_search
                            if planner.get('method')=='mcts' and native_search.v13_enabled('persistent'):
                                from .mcts_search import EvaluationCache
                                session_cache=EvaluationCache(128)
                        while not done:
                            decision_start=time.perf_counter() if measure_search else None
                            entries = list(env.get_next_states().items())
                            if planner is None:
                                states=[v[0] for _,v in entries]
                                if opponent_blind:
                                    from .bag_search import blind_states
                                    states=blind_states(states)
                                values = model.batch_predict(states, device)
                                index = max(range(len(values)), key=values.__getitem__)
                                chosen_q=values[index]
                            else:
                                index, info=choose(env.player,entries,model,tracker,device,
                                                   seed=123000+env.pieces*100,cache=session_cache,**planner)
                                chosen_q=info['selected_q']
                                planning_calls+=1
                                planning_changes+=int(index!=info['baseline'])
                                planning_expanded+=info['expanded']
                                rollout_rounds+=info.get('completed_rounds',0)
                                if measure_search:
                                    for k in search_profile:search_profile[k]+=info.get(k,0)
                            if measure_search:decision_ms.append((time.perf_counter()-decision_start)*1000.)
                            action, (state, sequence) = entries[index]
                            draws=1+int(action[2] and env.player.held_piece==-1)
                            base_q = chosen_q + (float(state[1][-1])
                                                      if model.observation_version >= 4 else 0.)
                            if opening_q is None:
                                opening_q = base_q
                            _, done = env.step(action, sequence, mode="realistic", render=render)
                            if measure_search:
                                p=env.player
                                tsd+=int(p.last_spin=="T Full" and p.last_lines==2)
                                tst+=int(p.last_spin=="T Full" and p.last_lines==3)
                                tetris+=int(p.last_lines==4)
                            if planner is not None and not done:
                                tracker.advance(env.player.queue,draws)
                            base_return += multiplier * env.last_reward_parts["base"]
                            multiplier *= discount
                        result = dict(seed=seed+episode, **env.metrics(), base_return=base_return,
                                      opening_base_q=opening_q, terminal_base_q=base_q,
                                      terminal_base_reward=env.last_reward_parts["base"])
                        if getattr(model,'algorithm',None)=='ppo':
                            result.update(prediction_kind='policy_logit',opening_base_q=None,terminal_base_q=None,
                                          observation_adapter='opponent_blind_policy')
                        if planner is not None or opponent_blind:
                            result.update(observation_adapter='mask_opponent_summaries',
                                          planner=planner,planning_calls=planning_calls,
                                          planning_changes=planning_changes,planning_expanded=planning_expanded)
                        if measure_search:
                            ordered=sorted(decision_ms)
                            result.update(decision_ms_mean=statistics.mean(ordered),
                                decision_ms_p95=ordered[min(len(ordered)-1,int(.95*len(ordered)))],
                                decision_ms_total=sum(ordered),decision_ms=decision_ms,
                                tsd=tsd,tst=tst,tetris=tetris,completed_mcts_rounds=rollout_rounds,search_profile=search_profile)
                        results.append(result)
                        group.append(result)
                        if verbose:
                            print(result, flush=True)
                    if verbose:
                        print(f"{rule}/{style}: {summarize(group)}", flush=True)
    finally:
        model.train(training)
    return results
