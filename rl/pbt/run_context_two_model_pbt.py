"""Continue ranked PBT from the two best completed Context-Spatial candidates."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from evaluation.run_final_validation import digest, metrics
from rl.pbt.run_dqn_pbt import prune_checkpoint
from tetris_ai.ranked_pbt import audited_copy
from tetris_ai.pbt import score


RANK1 = ROOT / "best_models/context-ranked-pbt-20261206_rank1/checkpoint.pt"
RANK2 = ROOT / "best_models/context-ranked-pbt-20261206_rank2/checkpoint.pt"
WEIGHT1 = ROOT / "best_models/context-ranked-pbt-20261206_rank1/model.pth"
WEIGHT2 = ROOT / "best_models/context-ranked-pbt-20261206_rank2/model.pth"


def load_weight(entry, label, confirmation, seed, pool, out):
    folder = out / ("confirmation" if confirmation else "selection") / label
    folder.mkdir(parents=True, exist_ok=True)
    run_stage(
        out,
        json.loads((out / "status.json").read_text()),
        ("confirm_" if confirmation else "select_") + label,
        [
            sys.executable,
            "-u",
            "-m",
            "rl.experiments.run_opponent_pilot",
            "--panel-model",
            str(entry["weight"]),
            "--panel-opponents",
            str(pool),
            "--panel-seed",
            str(seed),
            "--panel-episodes",
            "2" if confirmation else "1",
            "--panel-max-pieces",
            "500" if confirmation else "300",
            "--output",
            str(folder / "results.json"),
        ],
        folder,
    )
    data = json.loads((folder / "results.json").read_text())
    expected = 78 if confirmation else 33
    if not data["complete"] or len(data["games"]) != expected:
        raise RuntimeError("Incomplete panel")
    summary = metrics(data["games"])
    return list(score(data["games"])), summary


def supervise(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    if shutil.disk_usage(out.parent).free < 6 * 2 ** 30:
        raise OSError("Need at least6GiB free for two full-state PBT branches")

    out.mkdir(parents=True)
    status = dict(status="running", stage="preflight", supervisor_pid=os.getpid(), stages={}, members={})
    write_json(out / "status.json", status)

    pooldir = out / "opponents"
    pooldir.mkdir()
    pool_names = (
        "pilot_primary_10k_classic",
        "pilot_primary_10k_residual",
        "pilot_secondary_5k_classic",
        "v4_final",
        "v5_final",
    )
    for name in pool_names:
        shutil.copy2(ROOT / "best_models" / name / "model.pth", pooldir / (name + ".pth"))

    training_pool = [str(pooldir / (name + ".pth")) for name in pool_names if name != "v5_final"]
    confirmation_pool = training_pool + [str(pooldir / "v5_final.pth")]
    training_pool_path = out / "training_opponents.json"
    confirmation_pool_path = out / "confirmation_opponents.json"
    write_json(training_pool_path, training_pool)
    write_json(confirmation_pool_path, confirmation_pool)

    write_json(out / "protocol.json", dict(
        sources=[str(RANK1), str(RANK2)],
        start_steps=[150000, 160000],
        rounds=[170000, 180000],
        population=2,
        copying="At170k, evaluate rank1/rank2; copy the selected winner into the loser while retaining recipient streams.",
        opponents="25% fixed archived CNNs;75% mixed heuristics",
        selection=dict(seed=113000, games=33, cap=300),
        confirmation=dict(seeds=[113100, 113101], games=78, cap=500),
        caveat="PBT copying and LR changes are combined; this is a continuation diagnostic, not isolated-cause evidence.",
    ))

    def run(name, command, folder, minimum=1.5):
        if shutil.disk_usage(out).free < minimum * 2 ** 30:
            raise OSError(f"Less than{minimum}GiB free before {name}")
        run_stage(out, status, name, [sys.executable, "-u", *command], folder)

    try:
        members = [
            dict(name="rank1", step=150000, rate=1e-5, checkpoint=str(RANK1), weight=str(WEIGHT1),
                 chart_dir=str(out / "charts/rank1")),
            dict(name="rank2", step=160000, rate=3e-6, checkpoint=str(RANK2), weight=str(WEIGHT2),
                 chart_dir=str(out / "charts/rank2")),
        ]

        for member in members:
            folder = out / member["name"] / "round_170000"
            run(
                "train_" + member["name"] + "_170000",
                [
                    "rl/run_train.py",
                    "--resume", member["checkpoint"],
                    "--output", str(folder),
                    "--steps", "170000",
                    "--save-every", "0",
                    "--device", "cuda",
                    "--threads", "2",
                    "--search-backend", "auto",
                    "--tensorboard-dir", member["chart_dir"],
                ],
                folder,
            )
            member["checkpoint"] = str(folder / "checkpoint_latest.pt")
            member["weight"] = str(folder / "model_final.pth")
            member["step"] = 170000

        for member in members:
            member["score"], member["selection"] = load_weight(
                member, member["name"], False, 113000, training_pool_path, out
            )
        write_json(out / "round_170000.json", dict(members=members))

        ranked = sorted(members, key=lambda item: (item["score"], item["name"]), reverse=True)
        winner, loser = ranked[0], ranked[1]

        import torch

        loser_ck = torch.load(loser["checkpoint"], map_location="cpu", weights_only=False)
        winner_ck = torch.load(winner["checkpoint"], map_location="cpu", weights_only=False)
        copied, audit = audited_copy(
            loser_ck,
            winner_ck,
            winner["rate"],
            170000,
        )
        audit.update(winner=winner["name"], loser=loser["name"])
        copy_folder = out / loser["name"] / "exploit_170000"
        copy_folder.mkdir(parents=True)
        torch.save(copied, copy_folder / "checkpoint_latest.pt")
        write_json(copy_folder / "copy_audit.json", audit)
        prune_checkpoint(loser["checkpoint"], out)

        final_members = []
        for member in members:
            if member["name"] == loser["name"]:
                resume = str(copy_folder / "checkpoint_latest.pt")
                rate = winner["rate"]
            else:
                resume = member["checkpoint"]
                rate = member["rate"]
            folder = out / member["name"] / "round_180000"
            run(
                "train_" + member["name"] + "_180000",
                [
                    "rl/run_train.py",
                    "--resume", resume,
                    "--output", str(folder),
                    "--steps", "180000",
                    "--save-every", "0",
                    "--device", "cuda",
                    "--threads", "2",
                    "--search-backend", "auto",
                    "--tensorboard-dir", member["chart_dir"],
                ],
                folder,
            )
            final_members.append(dict(
                name=member["name"],
                step=180000,
                rate=rate,
                ancestor=winner["name"] if member["name"] == loser["name"] else member["name"],
                checkpoint=str(folder / "checkpoint_latest.pt"),
                weight=str(folder / "model_final.pth"),
                chart_dir=member["chart_dir"],
            ))
            prune_checkpoint(resume, out)

        summary = {}
        for member in final_members:
            _, member_summary = load_weight(
                member, member["name"], True, 113100, confirmation_pool_path, out
            )
            summary[member["name"]] = member_summary
        write_json(out / "summary.json", dict(
            winner_at_170000=winner["name"],
            loser_at_170000=loser["name"],
            members=final_members,
            confirmation=summary,
        ))

        status.update(status="complete", stage="complete", child_pid=None)
    except BaseException as error:
        status.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(out / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    supervise(args)
