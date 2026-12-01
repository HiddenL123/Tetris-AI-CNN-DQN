"""Train the candidate-placement CNN. Run with --help for options."""
import argparse
import random
import shutil
from pathlib import Path
from datetime import datetime
from time import perf_counter
import numpy as np
import torch
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.multiplayer import BattleMatch, OPPONENTS, heuristic_choice
from tetris_ai.learning import UpdateMetrics
import json
from tetris_ai.rules import PROFILES
from tetris_ai.model import MultiplayerCNN
from tetris_ai import native_search
from tetris_ai.logs import CustomTensorBoard
from tetris_ai.evaluation import evaluate_model, summarize, selection_score



def save_weights(path, model):
    torch.save({"format_version": model.observation_version, "state_dict": model.state_dict(),
                "recovery_weight": model.recovery_weight}, path)

def save_checkpoint(path, agent, env, candidates, config, pool=None, opponent=None, training_state=None):
    torch.save(dict(format_version=agent.model.observation_version, online=agent.model.state_dict(),
        target=agent.target_model.state_dict(), optimizer=agent.model.optimizer.state_dict(),
        replay=agent.memory.state_dict(), step=agent.step, epsilon_val=agent.epsilon_val,
        env=env, candidates=candidates, config=config, training_state=training_state,
        pool=pool or [], opponent=opponent.state_dict() if opponent is not None else None,
        python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), path)


def validate(agent, args, run, log, training_state):
    """Observe the current policy without changing the training match or RNGs."""
    started = perf_counter()
    games = evaluate_model(agent.model, episodes=args.eval_episodes, seed=args.eval_seed,
                           max_pieces=args.eval_max_pieces, profile="all",
                           opponent=args.eval_opponent, player_pps=args.player_pps,
                           discount=agent.discount, verbose=False)
    summary = summarize(games)
    summary["seconds"] = perf_counter()-started
    folder = run / "validation"
    folder.mkdir(exist_ok=True)
    (folder / f"step{agent.step}.json").write_text(json.dumps(
        dict(step=agent.step, summary=summary, games=games), indent=2))
    save_weights(run / f"model_step{agent.step}.pth", agent.model)
    log.log(agent.step, {"validation": summary})
    for rule in PROFILES:
        for style in (OPPONENTS if args.eval_opponent == "all" else [args.eval_opponent]):
            group = [game for game in games if game["profile"] == rule and game["opponent"] == style]
            log.log(agent.step, {f"validation_{rule}_{style}": summarize(group)})
    score = selection_score(summary)
    previous = training_state.get("best_validation_score")
    if previous is None or score > tuple(previous):
        training_state["best_validation_score"] = score
        training_state["best_validation_step"] = agent.step
        save_weights(run / "model_best.pth", agent.model)
    training_state["last_validation_step"] = agent.step
    print(f"validation step={agent.step} {summary}", flush=True)


def train(args):
    if args.search_backend is not None:
        native_search.set_backend(args.search_backend)
    args.search_backend = native_search.backend()
    args.search_library = str(native_search.library_path()) if args.search_backend == 'native' else None
    print(f"Search backend: {args.search_backend}", flush=True)
    for name in ("steps", "threads", "memory", "warmup", "batch_size", "train_every", "log_every"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.pool_size < 1 or args.self_play_every < 0 or not 0 <= args.self_play_probability <= 1:
        raise ValueError("Invalid self-play settings")
    if args.memory < max(args.warmup, args.batch_size):
        raise ValueError("Replay capacity must accommodate warmup and batch size")
    if not 0 <= args.recovery_weight <= 1 or not 0 <= args.recovery_probability <= 1:
        raise ValueError("Recovery settings must be in [0,1]")
    if not 0 <= args.teacher_probability <= 1 or args.teacher_steps < 0:
        raise ValueError("Invalid teacher settings")
    if not 0 < args.epsilon_decay_steps < args.epsilon_final_steps:
        raise ValueError("Epsilon schedule needs 0 < decay steps < final steps")
    if args.eval_every < 0 or args.eval_episodes <= 0 or args.eval_max_pieces <= 0:
        raise ValueError("Invalid validation settings")
    checkpoint = None
    if args.resume:
        # Full checkpoints contain Python objects; only resume trusted local files.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        version = checkpoint.get("format_version")
        if version not in (4, 5):
            raise ValueError("Only version-4/5 training checkpoints can resume")
        if args.observation_version is not None and args.observation_version != version:
            raise ValueError("Cannot change observation version when resuming; start a fresh experiment")
        args.observation_version = version
    else:
        args.observation_version = args.observation_version or 4
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.output or ("logs/cnn-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    run.mkdir(parents=True, exist_ok=True)
    agent = DDQNAgent(device=device, mem_size=args.memory, replay_start_size=args.warmup,
                      discount=.99, update_target_every=1000, model=MultiplayerCNN(args.observation_version),
                      candidate_batch_size=args.candidate_batch_size,
                      epsilon_val=[(0,1.),(args.epsilon_decay_steps,.1),(args.epsilon_final_steps,.05)])
    env = BattleMatch(profile=args.profile, opponent=args.opponent, seed=args.seed,
                      max_pieces=args.max_pieces, player_pps=args.player_pps, vary=args.vary_rules,
                      recovery_weight=args.recovery_weight,recovery_probability=args.recovery_probability,
                      discount=agent.discount,observation_version=args.observation_version)
    pool = []
    opponent = None
    candidates = env.get_next_states()
    training_state = {"updates":UpdateMetrics(), "rewards":UpdateMetrics(),
                      "teacher_episode":random.random()<args.teacher_probability,
                      "episode_teacher_moves":0}
    if args.resume:
        # Full training checkpoints contain Python RNG/environment objects. Only load your own files.
        old = checkpoint["config"]
        # Restore training controls so resumption cannot silently change the experiment.
        for key in ("batch_size", "train_every", "warmup", "self_play_every", "pool_size", "self_play_probability",
                    "memory", "profile", "opponent", "max_pieces", "player_pps", "vary_rules",
                    "recovery_weight", "recovery_probability", "teacher_probability", "teacher_steps",
                    "epsilon_decay_steps", "epsilon_final_steps"):
            setattr(args, key, old[key])
        for key in ("candidate_batch_size", "eval_every", "eval_episodes", "eval_seed",
                    "eval_max_pieces", "eval_opponent"):
            if key in old:
                setattr(args, key, old[key])
        agent.candidate_batch_size=args.candidate_batch_size
        agent.replay_start_size=args.warmup
        pool=checkpoint.get("pool", [])
        if checkpoint.get("opponent") is not None:
            opponent=MultiplayerCNN(args.observation_version).to(device).eval()
            opponent.load_state_dict(checkpoint["opponent"])
            opponent.requires_grad_(False)
        agent.discount = old.get("discount", .99)
        agent.model.load_state_dict(checkpoint["online"])
        agent.target_model.load_state_dict(checkpoint["target"])
        agent.model.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.memory.load_state_dict(checkpoint["replay"])
        agent.step = checkpoint["step"]
        agent.epsilon_val = checkpoint["epsilon_val"]; agent._step_epsilon()
        env, candidates = checkpoint["env"], checkpoint["candidates"]
        training_state=checkpoint["training_state"]
        previous_best=Path(args.resume).parent / "model_best.pth"
        if training_state.get("best_validation_score") is not None:
            if previous_best.is_file() and previous_best.resolve() != (run / "model_best.pth").resolve():
                shutil.copy2(previous_best,run / "model_best.pth")
            elif not previous_best.is_file():
                # A moved checkpoint may not have its best weights alongside it.
                training_state.pop("best_validation_score",None)
                training_state.pop("best_validation_step",None)
        random.setstate(checkpoint["python_rng"]); np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device != "cpu" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    agent.model.recovery_weight=args.recovery_weight
    (run/"config.json").write_text(json.dumps(vars(args),indent=2))
    log = CustomTensorBoard(str(run))
    interval_started, interval_step = perf_counter(), agent.step
    try:
        while agent.step < args.steps:
            entries = list(candidates.items())
            teacher_move = training_state["teacher_episode"] and env.pieces < args.teacher_steps
            if teacher_move:
                teacher_action,_=heuristic_choice(candidates,"defensive")
                index=next(i for i,(action,_) in enumerate(entries) if action==teacher_action)
                training_state["episode_teacher_moves"]+=1
            elif random.random() < agent.epsilon:
                index = random.randrange(len(entries))
            else:
                values = agent.model.batch_predict([v[0] for _, v in entries], device)
                index = int(np.argmax(values))
            action, (state, sequence) = entries[index]
            reward, done = env.step(action, sequence, opponent_model=opponent)
            following = {} if done else env.get_next_states()
            agent.add_to_memory(state, [v[0] for v in following.values()], reward, done)
            training_state["rewards"].add(**env.last_reward_parts,
                                           positive_base=float(env.last_reward_parts["base"]>0),
                                           teacher_fraction=float(teacher_move))
            if agent.step % args.train_every == 0 and len(agent.memory)>=max(args.warmup,args.batch_size):
                q,td=agent.train(args.batch_size)
                training_state["updates"].add(q=q,td_error=td,loss=agent.last_loss,
                                               target=agent.last_target,base_q=agent.last_base_q)
            agent.increment_step()
            if done:
                metrics=env.metrics()
                metrics["teacher_moves"]=training_state["episode_teacher_moves"]
                log.log(agent.step, {"episode": {key: value for key,value in metrics.items() if isinstance(value,(int,float))},
                                    "result": {"win": int(env.outcome=="win"), "loss": int(env.outcome=="loss"),
                                               "capped": int(env.outcome=="capped")}})
                category = "guided" if metrics["teacher_moves"] else "recovery" if metrics["recovery_start"] else "unassisted"
                log.log(agent.step, {f"episode_{category}": {"pieces":env.pieces,"lines":env.player.lines_cleared,
                                                           "sent":env.player.sent,"win":int(env.outcome=="win"),
                                                           "peak_holes":env.peak_holes}})
                opponent_kind = "self_play" if opponent is not None else f"heuristic_{env.style}"
                log.log(agent.step, {f"episode_{category}_{opponent_kind}": {
                    "pieces":env.pieces,"lines":env.player.lines_cleared,
                    "sent":env.player.sent,"win":int(env.outcome=="win")}})
                env.reset()
                training_state["teacher_episode"]=random.random()<args.teacher_probability
                training_state["episode_teacher_moves"]=0
                opponent = None
                if pool and random.random() < args.self_play_probability:
                    opponent=MultiplayerCNN(args.observation_version).to(device).eval()
                    opponent.load_state_dict(random.choice(pool))
                    opponent.requires_grad_(False)
                following = env.get_next_states()
            candidates = following
            if args.self_play_every and agent.step % args.self_play_every == 0:
                pool.append({k:v.detach().cpu().clone() for k,v in agent.model.state_dict().items()})
                pool=pool[-args.pool_size:]
            if agent.step % args.log_every == 0:
                elapsed=perf_counter()-interval_started
                log.log(agent.step, {"epsilon": agent.epsilon,
                                     "training":training_state["updates"].drain(),
                                     "reward":training_state["rewards"].drain(),
                                     "performance":{"steps_per_second":(agent.step-interval_step)/max(elapsed,1e-9)}})
                print(f"step={agent.step} epsilon={agent.epsilon:.3f} replay={len(agent.memory)} "
                      f"steps/s={(agent.step-interval_step)/max(elapsed,1e-9):.2f}", flush=True)
                interval_started, interval_step = perf_counter(), agent.step
            if args.eval_every and agent.step % args.eval_every == 0:
                started=perf_counter()
                validate(agent,args,run,log,training_state)
                interval_started += perf_counter()-started
            if args.save_every and agent.step % args.save_every == 0:
                save_checkpoint(run / "checkpoint_latest.pt", agent, env, candidates, vars(args), pool, opponent, training_state)
                save_weights(run / f"model_step{agent.step}.pth", agent.model)
        if args.eval_every and training_state.get("last_validation_step") != agent.step:
            validate(agent,args,run,log,training_state)
        save_checkpoint(run / "checkpoint_latest.pt", agent, env, candidates, vars(args), pool, opponent, training_state)
        save_weights(run / "model_final.pth", agent.model)
    finally:
        log.close()
    print(f"Saved CNN and resumable training state to {run}")
    return run

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--memory", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--candidate-batch-size", type=int, default=256, help="Maximum next-action inference batch")
    p.add_argument("--train-every", type=int, default=4)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=100000)
    p.add_argument("--output")
    p.add_argument("--resume")
    p.add_argument("--search-backend", choices=["auto", "python", "native"], default=None,
                   help="Placement search; defaults to TETRIS_SEARCH_BACKEND or auto")
    p.add_argument("--observation-version",type=int,choices=[4,5],default=None,
                   help="4 by default; 5 opts into projected chain/garbage features; resume uses saved version")
    p.add_argument("--eval-every", type=int, default=0, help="Unassisted validation interval; 0 disables")
    p.add_argument("--eval-episodes", type=int, default=5, help="Validation games per rules/opponent pair")
    p.add_argument("--eval-seed", type=int, default=20000, help="Validation seed range; reserve other seeds for final testing")
    p.add_argument("--eval-max-pieces", type=int, default=300)
    p.add_argument("--eval-opponent", choices=["all", *OPPONENTS], default="balanced")
    p.add_argument("--recovery-weight", type=float, default=1., help="Bounded potential shaping; 0 disables")
    p.add_argument("--recovery-probability", type=float, default=.3, help="Fraction of matches with reachable garbage starts")
    p.add_argument("--teacher-probability", type=float, default=.25, help="Fraction of matches with initial heuristic guidance")
    p.add_argument("--teacher-steps", type=int, default=32, help="Maximum guided placements in selected matches")
    p.add_argument("--epsilon-decay-steps", type=int, default=50000, help="Reach epsilon 0.1")
    p.add_argument("--epsilon-final-steps", type=int, default=100000, help="Reach epsilon 0.05")
    p.add_argument("--profile", choices=["mixed", *PROFILES], default="mixed")
    p.add_argument("--opponent", choices=["mixed", *OPPONENTS], default="mixed")
    p.add_argument("--vary-rules", action="store_true")
    p.add_argument("--max-pieces", type=int, default=1000)
    p.add_argument("--player-pps", type=float, default=1.)
    p.add_argument("--self-play-every", type=int, default=10000, help="Snapshot interval; 0 disables")
    p.add_argument("--pool-size", type=int, default=4)
    p.add_argument("--self-play-probability", type=float, default=.3)
    return p

if __name__ == "__main__":
    train(parser().parse_args())
