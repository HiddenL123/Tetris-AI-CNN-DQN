"""Train the candidate-placement CNN. Run with --help for options."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import math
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
from tetris_ai.model import MultiplayerCNN,build_model,canonical_model_config,checkpoint_model_config
from tetris_ai import native_search
from tetris_ai.logs import CustomTensorBoard
from tetris_ai.evaluation import evaluate_model, summarize, selection_score
from tetris_ai.frozen_opponents import FrozenOpponents
from tetris_ai.curriculum import validate_schedule, apply_schedule
from tetris_ai.training_metrics import EpisodeWindow



def save_weights(path, model):
    torch.save({"format_version": model.observation_version, "state_dict": model.state_dict(),
                "architecture":getattr(model,'architecture','classic'),
                "model_config":getattr(model,'model_config',{}),
                "recovery_weight": model.recovery_weight}, path)

def save_checkpoint(path, agent, env, candidates, config, pool=None, opponent=None, training_state=None):
    if config.get('elite_spec'):
        opponent = None  # Restored from the hash-pinned pool and active identity.
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(format_version=agent.model.observation_version, online=agent.model.state_dict(),
        architecture=getattr(agent.model,'architecture','classic'),
        model_config=getattr(agent.model,'model_config',{}),
        target=agent.target_model.state_dict(), optimizer=agent.model.optimizer.state_dict(),
        replay=agent.memory.state_dict(), step=agent.step, epsilon_val=agent.epsilon_val,
        env=env, candidates=candidates, config=config, training_state=training_state,
        pool=pool or [], opponent=opponent.state_dict() if opponent is not None else None,
        opponent_observation_version=opponent.observation_version if opponent is not None else None,
        opponent_architecture=getattr(opponent,'architecture','classic') if opponent is not None else None,
        opponent_model_config=getattr(opponent,'model_config',{}) if opponent is not None else None,
        opponent_recovery_weight=opponent.recovery_weight if opponent is not None else None,
        python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), temporary)
    temporary.replace(path)


def save_best_state(run, agent, env, candidates, args, pool, opponent, training_state):
    training_state['best_checkpoint_step'] = agent.step
    save_checkpoint(run/'checkpoint_best.pt', agent, env, candidates, vars(args), pool, opponent, training_state)
    (run/'best_checkpoint.json').write_text(json.dumps(dict(step=agent.step,
        validation_score=training_state.get('best_validation_score'),
        learning_rates=[g['lr'] for g in agent.model.optimizer.param_groups]), indent=2))


def validate(agent, args, run, log, training_state):
    """Observe the current policy without changing the training match or RNGs."""
    started = perf_counter()
    if args.eval_opponent == 'panel':
        from evaluation.training_panel import evaluate_panel
        games = evaluate_panel(agent.model, args.eval_panel, args.eval_episodes, args.eval_seed,
                               args.eval_max_pieces, args.player_pps)
    else:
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
        for style in sorted({game["opponent"] for game in games}):
            group = [game for game in games if game["profile"] == rule and game["opponent"] == style]
            log.log(agent.step, {f"validation_{rule}_{style}": summarize(group)})
    score = selection_score(summary)
    previous = training_state.get("best_validation_score")
    improved = previous is None or score > tuple(previous)
    if improved:
        training_state["best_validation_score"] = score
        training_state["best_validation_step"] = agent.step
        save_weights(run / "model_best.pth", agent.model)
    training_state["last_validation_step"] = agent.step
    print(f"validation step={agent.step} {summary}", flush=True)
    return improved


def train(args):
    spec = getattr(args, 'elite_spec', None)
    mcts=getattr(args,'mcts_policy',None)
    if mcts and (spec or args.branch_opponents or args.self_play_every or args.self_play_probability or args.teacher_probability):raise ValueError('MCTS V1 requires independent frozen/heuristic opponents and no heuristic teacher')
    if spec:
        from tetris_ai.elite import Opponents, bonus, check_lr, guard_optimizer
        from tetris_ai.rating import digest
        if args.branch_opponents or args.self_play_every or args.self_play_probability or args.teacher_probability:
            raise ValueError('Elite experiment requires independent branches without self-play or teacher')
        if not args.resume and (args.learning_rate != spec['lr'] or digest(args.init_weights) != spec['source_hash']):
            raise ValueError('Elite initialization differs from plan')
    if args.eval_episodes is None:
        args.eval_episodes = 1 if args.eval_opponent == 'panel' else 5
    if args.resume and args.init_weights:
        raise ValueError('--init-weights is a fresh optimizer/replay start, not --resume')
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate<=0):
        raise ValueError('Learning rate must be positive and finite')
    if args.resume and args.learning_rate is not None:
        raise ValueError('Resume restores Adam rate; use explicit --branch-config for rate changes')
    if args.init_epsilon is not None and (not args.init_weights or not 0<=args.init_epsilon<=1):
        raise ValueError('--init-epsilon requires --init-weights and a value in [0,1]')
    requested_config=json.loads(Path(args.model_config).read_text()) if args.model_config else None
    branch_config = None
    if args.branch_opponents:
        if not args.resume or not args.output:
            raise ValueError('--branch-opponents requires --resume and a separate --output directory')
        if Path(args.output).resolve() == Path(args.resume).resolve().parent:
            raise ValueError('An opponent experiment must not overwrite its source run')
        if (Path(args.output) / 'checkpoint_latest.pt').exists():
            raise ValueError('Branch output already contains a checkpoint; resume it without --branch-opponents')
        branch_config = json.loads(Path(args.branch_opponents).read_text())
        allowed = {'probability', 'models', 'seed', 'learning_rate', 'eval_every', 'save_best_checkpoint',
                   'replay_retention_fraction', 'recovery_curriculum'}
        if set(branch_config)-allowed:
            raise ValueError(f'Unknown branch settings: {sorted(set(branch_config)-allowed)}')
        if 'recovery_curriculum' in branch_config:
            validate_schedule(branch_config['recovery_curriculum'])
        if 'learning_rate' in branch_config:
            lr = float(branch_config['learning_rate'])
            if not math.isfinite(lr) or lr <= 0:
                raise ValueError('Branch learning_rate must be positive and finite')
        if 'eval_every' in branch_config:
            interval = branch_config['eval_every']
            if type(interval) is not int or interval <= 0:
                raise ValueError('Branch eval_every must be a positive integer')
        if 'save_best_checkpoint' in branch_config and type(branch_config['save_best_checkpoint']) is not bool:
            raise ValueError('Branch save_best_checkpoint must be a boolean')
        if 'replay_retention_fraction' in branch_config:
            fraction = float(branch_config['replay_retention_fraction'])
            if not math.isfinite(fraction) or not 0 < fraction < 1:
                raise ValueError('Branch replay_retention_fraction must be between zero and one')
    if getattr(args,'search_engine',None) is not None:
        native_search.set_engine(args.search_engine)
    if args.search_backend is not None:
        native_search.set_backend(args.search_backend)
    args.search_backend = native_search.backend()
    args.search_library = str(native_search.library_path()) if args.search_backend == 'native' else None
    args.engine_config=native_search.engine_config()
    print(f"Search engine: {args.engine_config}", flush=True)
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
        saved_engine=checkpoint['config'].get('engine_config')
        if saved_engine is None:
            if getattr(args,'search_engine',None)=='fast':
                raise ValueError('Old checkpoint: use reference engine or start a new weights-only run')
            native_search.set_engine('reference')
            args.engine_config=native_search.engine_config()
            print('Legacy full-state resume: reference engine',flush=True)
        elif saved_engine!=args.engine_config:
            raise ValueError('Resume engine configuration changed; use the original engine or a weights-only restart')
        if checkpoint['config'].get('mcts_policy')!=mcts:raise ValueError('Resume must preserve MCTS policy settings')
        if mcts and (args.steps<checkpoint['step'] or args.memory!=checkpoint['config']['memory'] or args.search_backend!=checkpoint['config']['search_backend'] or args.seed!=checkpoint['config']['seed']):raise ValueError('MCTS resume requires original seed, memory and backend and a nondecreasing total step budget')
        if checkpoint['config'].get('elite_spec') != spec:
            raise ValueError('Full resume must use the same experiment and opponent roster')
        if spec:
            check_lr(spec['lr'],checkpoint['optimizer']['param_groups'])
            if 'elite' not in checkpoint['training_state'] or checkpoint['step'] > args.steps:
                raise ValueError('Invalid elite continuation state')
        version = checkpoint.get("format_version")
        if version not in (4, 5):
            raise ValueError("Only version-4/5 training checkpoints can resume")
        if args.observation_version is not None and args.observation_version != version:
            raise ValueError("Cannot change observation version when resuming; start a fresh experiment")
        args.observation_version = version
        architecture=checkpoint.get('architecture','classic')
        if args.architecture is not None and args.architecture!=architecture:
            raise ValueError('Cannot change architecture when resuming a full checkpoint')
        args.architecture=architecture
        saved_config=checkpoint_model_config(checkpoint)
        if requested_config is not None and canonical_model_config(architecture,requested_config)!=saved_config:
            raise ValueError('Cannot change model_config on full-state resume')
        args.model_config=saved_config
    else:
        initial_weights=None
        if args.init_weights:
            initial_weights=torch.load(args.init_weights,map_location='cpu',weights_only=True)
            if initial_weights.get('algorithm')=='ppo' or initial_weights.get('format_version') not in (4,5):
                raise ValueError('DQN initialization requires version4/5 DQN weights')
            version=initial_weights['format_version'];architecture=initial_weights.get('architecture','classic')
            if args.architecture not in (None,architecture) or args.observation_version not in (None,version):
                raise ValueError('Initialization weights must match architecture and observation version')
            args.architecture=architecture;args.observation_version=version
            saved_config=checkpoint_model_config(initial_weights)
            if requested_config is not None and canonical_model_config(architecture,requested_config)!=saved_config:
                raise ValueError('Initialization weights must match model_config')
            requested_config=saved_config
            args.recovery_weight=initial_weights['recovery_weight']
        args.observation_version = args.observation_version or 4
        args.architecture=args.architecture or 'classic'
        args.model_config=canonical_model_config(args.architecture,requested_config)
        if args.architecture=='champion_residual_v2' and initial_weights is None:
            raise ValueError('Residual training requires migrated champion weights via --init-weights')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.output or ("logs/cnn-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    if mcts and not args.resume and run.exists() and any(run.iterdir()):raise FileExistsError(run)
    run.mkdir(parents=True, exist_ok=True)
    latest = Path(spec['state_file']) if spec else run/'checkpoint_latest.pt'
    agent = DDQNAgent(device=device, mem_size=args.memory, replay_start_size=args.warmup,
                      discount=.99, update_target_every=1000, model=build_model(args.observation_version,args.architecture,args.model_config),
                      candidate_batch_size=args.candidate_batch_size,
                      epsilon_val=([(0,args.init_epsilon),(args.epsilon_final_steps,args.init_epsilon)]
                                   if args.init_epsilon is not None else [(0,1.),(args.epsilon_decay_steps,.1),(args.epsilon_final_steps,.05)]))
    if args.learning_rate is not None:
        for group in agent.model.optimizer.param_groups:group['lr']=args.learning_rate
    if spec and args.resume:
        for group in agent.model.optimizer.param_groups:group['lr']=spec['lr']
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
    if not args.resume and initial_weights is not None:
        import hashlib
        agent.model.load_state_dict(initial_weights['state_dict'])
        agent.target_model.load_state_dict(agent.model.state_dict())
        training_state['weights_only_origin']=dict(path=str(Path(args.init_weights).resolve()),
            sha256=hashlib.sha256(Path(args.init_weights).read_bytes()).hexdigest(),fresh_optimizer=True,
            fresh_replay=True,target_initialized_from_online=True,metadata=initial_weights.get('migration'))
    if args.resume:
        # Full training checkpoints contain Python RNG/environment objects. Only load your own files.
        old = checkpoint["config"]
        if "eval_opponent" not in old and args.eval_opponent == 'panel':
            args.eval_opponent = 'balanced'
            args.eval_episodes = 5
        # Restore training controls so resumption cannot silently change the experiment.
        for key in ("batch_size", "train_every", "warmup", "self_play_every", "pool_size", "self_play_probability",
                    "memory", "profile", "opponent", "max_pieces", "player_pps", "vary_rules",
                    "recovery_weight", "recovery_probability", "teacher_probability", "teacher_steps",
                    "epsilon_decay_steps", "epsilon_final_steps"):
            setattr(args, key, old[key])
        for key in ("candidate_batch_size", "eval_every", "eval_episodes", "eval_seed",
                    "eval_max_pieces", "eval_opponent", "eval_panel", "save_best_checkpoint"):
            if key in old:
                setattr(args, key, old[key])
        agent.candidate_batch_size=args.candidate_batch_size
        agent.replay_start_size=args.warmup
        pool=checkpoint.get("pool", [])
        if checkpoint.get("opponent") is not None and not checkpoint.get('training_state', {}).get('frozen_opponents'):
            opponent=build_model(checkpoint.get('opponent_observation_version') or args.observation_version,
                                    checkpoint.get('opponent_architecture') or 'classic',
                                    checkpoint.get('opponent_model_config')).to(device).eval()
            opponent.load_state_dict(checkpoint["opponent"])
            opponent.recovery_weight=checkpoint.get('opponent_recovery_weight', args.recovery_weight)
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
    elite = None
    if spec:
        guard_optimizer(agent.model.optimizer,spec['lr'])
        elite = Opponents(spec,args.seed,device,training_state.setdefault('elite',{}))
        opponent = elite.select(env,resume=bool(args.resume))
        if not args.resume:
            candidates = env.get_next_states()
    frozen = None
    if branch_config is not None:
        if args.self_play_every or args.self_play_probability or pool or opponent is not None or 'frozen_opponents' in training_state:
            raise ValueError('Branch from a heuristic-only checkpoint; frozen and dynamic pools cannot be combined')
        frozen = FrozenOpponents.from_config(branch_config, device)
        training_state['frozen_opponents'] = frozen.state
        training_state['opponent_branch_origin'] = dict(source=str(Path(args.resume).resolve()), step=agent.step)
        # Finish the restored match unchanged. Selection starts at the next reset.
    elif 'frozen_opponents' in training_state:
        frozen = FrozenOpponents(training_state['frozen_opponents'], device)
        opponent = frozen.active_model
        env.set_opponent_model(opponent)
    if mcts:
        from tetris_ai.bag_search import PublicBagTracker,blind_states
        from tetris_ai.mcts_search import choose as mcts_choose
        from tetris_ai.adaptive_search import settings as adaptive_settings
        if args.resume:
            if 'mcts_tracker' not in training_state or frozen is None:raise ValueError('Missing MCTS continuation state')
            if any(g['lr']!=1e-6 for g in agent.model.optimizer.param_groups):raise ValueError('MCTS V1 rate must be 1e-6')
        else:
            from evaluation.training_panel import training_panel
            panel=training_panel()
            frozen=FrozenOpponents.from_config(dict(probability=mcts['opponent_probability'],
                models=[p['path'] for p in panel],names=[p['name'] for p in panel],seed=args.seed+33),device)
            training_state['frozen_opponents']=frozen.state
            opponent=frozen.choose(env);candidates=env.get_next_states()
            training_state['mcts_tracker']=PublicBagTracker(env.player.current_piece,env.player.queue)
        search_rng=training_state.setdefault('mcts_rng',random.Random(args.seed+29))
        search_stats=training_state.setdefault('mcts_stats',dict(calls=0,changes=0,expanded=0,rounds=0,seconds=0.,depths={}))
    if frozen is not None:
        args.frozen_opponents = frozen.summary()
        print(f'Frozen opponent configuration: {args.frozen_opponents}', flush=True)
    if branch_config is not None:
        overrides = {}
        if 'recovery_curriculum' in branch_config:
            training_state['recovery_curriculum'] = branch_config['recovery_curriculum']
        if 'replay_retention_fraction' in branch_config:
            agent.memory.enable_retention(float(branch_config['replay_retention_fraction']))
            overrides['replay_retention_fraction'] = dict(previous=0., new=agent.memory.retained['fraction'])
        if 'learning_rate' in branch_config:
            overrides['learning_rate'] = dict(previous=[g['lr'] for g in agent.model.optimizer.param_groups],
                                              new=float(branch_config['learning_rate']))
            for group in agent.model.optimizer.param_groups:
                group['lr'] = float(branch_config['learning_rate'])
        for key in ('eval_every', 'save_best_checkpoint'):
            if key in branch_config:
                overrides[key] = dict(previous=getattr(args, key), new=branch_config[key])
                setattr(args, key, branch_config[key])
        if overrides:
            training_state['branch_overrides'] = overrides
            print(f'Explicit branch overrides: {overrides}', flush=True)
    tactical = spec.get('tactical') if spec else None
    if tactical:
        from rl.tactical_retention import open_bank, sample_loss
        from curriculum.run_curriculum_v6 import atomic_json as write_retention
        bank = open_bank(tactical['path'], tactical['weight'], tactical['signature'])
        stats = training_state.setdefault('tactical',dict(updates=0, categories={}, loss_sum=0.))
    args.learning_rates = [g['lr'] for g in agent.model.optimizer.param_groups]
    args.recovery_curriculum = training_state.get('recovery_curriculum')
    args.replay_retention = agent.memory.retention_summary()
    if args.replay_retention is not None:
        print(f'Replay retention: {args.replay_retention}', flush=True)
    if args.save_best_checkpoint and not args.eval_every:
        raise ValueError('Saving the best full state requires validation to be enabled')
    if args.eval_every and args.eval_opponent == 'panel':
        from evaluation.training_panel import training_panel
        panel = training_panel()
        if getattr(args,'eval_panel',panel) != panel:
            raise ValueError('Training validation roster differs from saved checkpoint')
        args.eval_panel = panel
    agent.model.recovery_weight=args.recovery_weight
    rolling = training_state.get('episode_window')
    window_size = args.episode_window or (rolling.size if rolling is not None else 100)
    if rolling is None or rolling.size != window_size:
        rolling = EpisodeWindow(window_size)
        training_state['episode_window'] = rolling
    args.episode_window = window_size
    (run/"config.json").write_text(json.dumps(vars(args),indent=2))
    if args.save_best_checkpoint:
        if training_state.get('best_validation_step') == agent.step:
            save_best_state(run, agent, env, candidates, args, pool, opponent, training_state)
        elif args.resume and branch_config is None:
            previous_full_best = Path(args.resume).parent/'checkpoint_best.pt'
            if (previous_full_best.is_file() and
                    training_state.get('best_checkpoint_step') == training_state.get('best_validation_step') and
                    previous_full_best.resolve() != (run/'checkpoint_best.pt').resolve()):
                shutil.copy2(previous_full_best, run/'checkpoint_best.pt')
                previous_meta = previous_full_best.parent/'best_checkpoint.json'
                if previous_meta.is_file():
                    shutil.copy2(previous_meta, run/'best_checkpoint.json')
    log = CustomTensorBoard(args.tensorboard_dir or str(run))
    if elite:
        log.writer.add_text('exposure/roster',json.dumps(spec,indent=2),agent.step)
        elite.report(run,log,agent.step)
    interval_started, interval_step = perf_counter(), agent.step
    try:
        while agent.step < args.steps:
            turn_started = perf_counter()
            entries = list(candidates.items())
            teacher_move = training_state["teacher_episode"] and env.pieces < args.teacher_steps
            if teacher_move:
                teacher_action,_=heuristic_choice(candidates,"defensive")
                index=next(i for i,(action,_) in enumerate(entries) if action==teacher_action)
                training_state["episode_teacher_moves"]+=1
            elif random.random() < agent.epsilon:
                index = random.randrange(len(entries))
            elif mcts and search_rng.random()<mcts['fraction']:
                options=adaptive_settings(env.player,max_depth=mcts['depth'],root_width=mcts['roots'],
                    scenarios=mcts['scenarios'],simulations=mcts['simulations'])
                # Deterministic compute budgets during learning, not wall-clock cutoffs.
                # Periodic full-depth probes also cover non-opening positions.
                if search_stats['calls']%10==0:options['depth']=mcts['depth']
                index,info=mcts_choose(env.player,entries,agent.model,training_state['mcts_tracker'],device,
                    seed=search_rng.randrange(2**31),batch_size=mcts['batch_size'],**options)
                search_stats['calls']+=1;search_stats['changes']+=int(index!=info['baseline'])
                search_stats['expanded']+=info['expanded'];search_stats['rounds']+=info['completed_rounds']
                search_stats['seconds']+=info['elapsed_ms']/1000.
                depth=str(info['depth']);search_stats['depths'][depth]=search_stats['depths'].get(depth,0)+1
            else:
                states=[v[0] for _,v in entries]
                values = agent.model.batch_predict(blind_states(states) if mcts else states, device)
                index = int(np.argmax(values))
            action, (state, sequence) = entries[index]
            if mcts:
                draws=1+int(action[2] and env.player.held_piece==-1)
                state=blind_states([state])[0]
            if elite:
                before, sent_before = env.player.generated, env.player.sent
            reward, done = env.step(action, sequence, opponent_model=opponent,mode='realistic' if mcts else 'fast')
            if elite:
                extra = bonus(env.player,before,elite.coefficient)
                reward += extra
                env.last_reward_parts.update(attack_bonus=extra,total=reward)
            following = {} if done else env.get_next_states()
            next_states=[v[0] for v in following.values()]
            if mcts:
                if not done:training_state['mcts_tracker'].advance(env.player.queue,draws)
                next_states=blind_states(next_states)
            agent.add_to_memory(state,next_states,reward,done)
            if elite:
                elite.record(env,before,sent_before,extra)
            training_state["rewards"].add(**env.last_reward_parts,
                                           positive_base=float(env.last_reward_parts["base"]>0),
                                           teacher_fraction=float(teacher_move))
            if agent.step % args.train_every == 0 and len(agent.memory)>=max(args.warmup,args.batch_size):
                if tactical:
                    agent.model.train()
                    aux, category = sample_loss(bank,agent.model,device,args.seed,agent.step,tactical['margin'])
                    value = aux.detach().item()
                    if not math.isfinite(value):
                        raise ValueError('Nonfinite tactical loss')
                    q,td=agent.train(args.batch_size, auxiliary_loss=tactical['weight']*aux)
                    stats['updates'] += 1
                    stats['loss_sum'] += value
                    counts = stats['categories']
                    counts[category] = counts.get(category,0)+1
                    if stats['updates']==1 or stats['updates']%100==0 or agent.step+args.train_every>=args.steps:
                        mean = stats['loss_sum']/stats['updates']
                        log.log(agent.step+1,{'retention':dict(mean_loss=mean,weighted_mean=mean*tactical['weight'])})
                        write_retention(run/'tactical_retention.json',dict(stats,step=agent.step+1,td_loss=agent.last_loss))
                else:
                    q,td=agent.train(args.batch_size)
                training_state["updates"].add(q=q,td_error=td,loss=agent.last_loss,
                                               target=agent.last_target,base_q=agent.last_base_q)
                rolling.update(agent.last_loss, td, agent.last_base_q)
            agent.increment_step()
            rolling.step(env.last_reward_parts, perf_counter()-turn_started)
            if done:
                metrics=env.metrics()
                metrics["teacher_moves"]=training_state["episode_teacher_moves"]
                log.log(agent.step, rolling.finish(metrics, guided=bool(metrics['teacher_moves']),
                                                   frozen=opponent is not None))
                if training_state.get('recovery_curriculum'):
                    stage = apply_schedule(env, training_state['recovery_curriculum'], agent.step)
                    if stage is not None:
                        print(f'Curriculum: {stage}', flush=True)
                env.reset()
                if mcts:training_state['mcts_tracker']=PublicBagTracker(env.player.current_piece,env.player.queue)
                training_state["teacher_episode"]=random.random()<args.teacher_probability
                training_state["episode_teacher_moves"]=0
                opponent = None
                if elite:
                    opponent = elite.select(env)
                elif frozen is not None:
                    opponent = frozen.choose(env)
                elif pool and random.random() < args.self_play_probability:
                    opponent=build_model(args.observation_version,args.architecture,args.model_config).to(device).eval()
                    opponent.load_state_dict(random.choice(pool))
                    opponent.recovery_weight=args.recovery_weight
                    opponent.requires_grad_(False)
                following = env.get_next_states()
            candidates = following
            if args.self_play_every and agent.step % args.self_play_every == 0:
                pool.append({k:v.detach().cpu().clone() for k,v in agent.model.state_dict().items()})
                pool=pool[-args.pool_size:]
            if elite and (agent.step % args.save_every == 0 or agent.step == args.steps):
                elite.report(run,log,agent.step)
            if agent.step % args.log_every == 0:
                elapsed=perf_counter()-interval_started
                log.log(agent.step, {'controls': dict(epsilon=agent.epsilon,
                    learning_rate=agent.model.optimizer.param_groups[0]['lr'])})
                training_state['updates'].drain()
                training_state['rewards'].drain()
                print(f"step={agent.step} epsilon={agent.epsilon:.3f} replay={len(agent.memory)} "
                      f"steps/s={(agent.step-interval_step)/max(elapsed,1e-9):.2f}", flush=True)
                if mcts:
                    (run/'mcts_training.json').write_text(json.dumps(dict(step=agent.step,**search_stats),indent=2))
                    log.log(agent.step,{'mcts':{k:v for k,v in search_stats.items() if k!='depths'}})
                if frozen is not None:
                    (run/'opponent_usage.json').write_text(json.dumps(frozen.summary(), indent=2))
                retention = agent.memory.retention_summary()
                if retention is not None:
                    (run/'replay_retention.json').write_text(json.dumps(retention, indent=2))
                interval_started, interval_step = perf_counter(), agent.step
            if args.eval_every and agent.step % args.eval_every == 0:
                started=perf_counter()
                improved = validate(agent,args,run,log,training_state)
                if improved and args.save_best_checkpoint:
                    save_best_state(run, agent, env, candidates, args, pool, opponent, training_state)
                interval_started += perf_counter()-started
            if args.save_every and agent.step % args.save_every == 0:
                if elite:
                    save_weights(run / f"model_step{agent.step}.pth", agent.model)
                save_checkpoint(latest, agent, env, candidates, vars(args), pool, opponent, training_state)
                if not elite:
                    save_weights(run / f"model_step{agent.step}.pth", agent.model)
        if args.eval_every and training_state.get("last_validation_step") != agent.step:
            improved = validate(agent,args,run,log,training_state)
            if improved and args.save_best_checkpoint:
                save_best_state(run, agent, env, candidates, args, pool, opponent, training_state)
        if not elite or agent.step % args.save_every:
            save_checkpoint(latest, agent, env, candidates, vars(args), pool, opponent, training_state)
        save_weights(run / "model_final.pth", agent.model)
        if mcts:(run/'mcts_training.json').write_text(json.dumps(dict(step=agent.step,**search_stats),indent=2))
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
    p.add_argument('--episode-window', type=int, choices=[100,1000], default=None,
                   help='Rolling completed-episode window for training metrics; fresh default100, resume preserves saved window')
    p.add_argument("--save-every", type=int, default=100000)
    p.add_argument("--output")
    p.add_argument('--tensorboard-dir', help='Optional dedicated chart directory; checkpoints still use --output')
    p.add_argument("--resume")
    p.add_argument('--init-weights', help='Weights-only warm start with fresh Adam, target=online, empty replay and step0; not a full resume')
    p.add_argument('--init-epsilon', type=float, help='Explicit constant exploration for a weights-only warm start; otherwise retain default fresh schedule')
    p.add_argument('--learning-rate', type=float, help='Fresh-run Adam rate; full resume restores saved rate instead')
    p.add_argument('--model-config', help='JSON file configuring the opt-in context-spatial architectures; resume must match saved config')
    p.add_argument('--architecture',choices=['classic','classic_small','classic_onehot','residual_context','blind_onehot','blind_piece_mask','context_spatial_v2','champion_residual_v2','combined_pruned_v1'],default=None,
                   help='CNN architecture; fresh default classic, resume restores saved architecture')
    p.add_argument('--branch-config', '--branch-opponents', dest='branch_opponents',
                   help='Explicit resume experiment JSON: fixed opponents and optional learning_rate/eval_every/save_best_checkpoint/replay_retention_fraction; requires a new output directory')
    p.add_argument('--save-best-checkpoint', action='store_true', help='Keep a resumable checkpoint_best.pt when validation improves')
    p.add_argument("--search-engine", choices=["fast", "reference"], default=None,
                   help="Shared engine profile; legacy full-state resume uses reference")
    p.add_argument("--search-backend", choices=["auto", "python", "native"], default=None,
                   help="Placement search; defaults to TETRIS_SEARCH_BACKEND or auto")
    p.add_argument("--observation-version",type=int,choices=[4,5],default=None,
                   help="4 by default; 5 opts into projected chain/garbage features; resume uses saved version")
    p.add_argument("--eval-every", type=int, default=0, help="Unassisted validation interval; 0 disables")
    p.add_argument("--eval-episodes", type=int, help="Seeds per rules/opponent pair (default 1 for swapped CNN panel, 5 for heuristics)")
    p.add_argument("--eval-seed", type=int, default=20000, help="Validation seed range; reserve other seeds for final testing")
    p.add_argument("--eval-max-pieces", type=int, default=300)
    p.add_argument("--eval-opponent", choices=["panel", "all", *OPPONENTS], default="panel",
                   help="Default panel uses best_models/training_opponents.json in both seats. 'all' selects all heuristics.")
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
