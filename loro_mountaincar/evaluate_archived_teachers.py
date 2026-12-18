"""Evaluate existing local DDQN snapshots on the same resets as action lookup."""
import csv
import gymnasium as gym
import numpy as np
import torch

from analyze_teacher_lookup import SPLITS, rollouts
from analyze_teacher_prefix import OUT, RESULTS, write_csv
from run_step5_boundary import DEVICE, ROOT, SEED, check, enforce_environment, sha
from train import ExperimentConfig, load_pretrained_ddqn


def indexed_models():
    folder = RESULTS / "step7_gpu251"
    with (folder / "model_snapshots.csv").open(encoding="utf-8") as f:
        snapshots = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    with (folder / "offline_models.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["stage"] != "6" or not r["arm"].startswith(("32b_30_", "32b_10_", "7bcut_10_", "7b_30_")):
                continue
            check(int(r["seed"]) == SEED, "archived training seed")
            yield r["arm"], 0, r["path"], r["model_sha256"]
            p = f'results/step6_gpu251/local/{r["arm"]}/r1_main/models/b270.d3'
            yield r["arm"], 270, p, snapshots[p]


@torch.no_grad()
def main():
    enforce_environment(ExperimentConfig(seed=SEED, device="cuda"))
    envs = [gym.make("MountainCar-v0") for _ in range(64)]
    reports, summary = [], []
    try:
        for arm, block, rel, digest in indexed_models():
            path = ROOT / rel
            check(sha(path) == digest, "archive digest")
            model = load_pretrained_ddqn(path, DEVICE)
            check(model.impl.device == DEVICE, "inference device")
            for split, seeds in SPLITS.items():
                spec = dict(arm=arm, train_seed=SEED, online_blocks=block, split=split)
                def policy(states):
                    return model.predict(np.asarray(states, dtype=np.float32))
                rows = sorted(rollouts(envs, policy, seeds), key=lambda r: r["seed"])
                check([row["seed"] for row in rows] == list(seeds), "start set")
                reports.extend({**spec, **row} for row in rows)
                summary.append(dict(**spec, n=len(rows), reached=sum(r["reached"] for r in rows),
                                    mean_capped_steps=float(np.mean([r["steps"] for r in rows])),
                                    path=rel, sha256=digest))
            print(arm, block, summary[-2]["reached"], summary[-1]["reached"], flush=True)
            check(sha(path) == digest, "model file changed")
    finally:
        for env in envs:
            env.close()
    check(len(summary) == 32, "expected eight configurations at two checkpoints on two sets")
    OUT.mkdir(exist_ok=True)
    write_csv("ddqn_summary.csv", summary)
    write_csv("ddqn_episodes.csv", reports)


if __name__ == "__main__":
    main()
