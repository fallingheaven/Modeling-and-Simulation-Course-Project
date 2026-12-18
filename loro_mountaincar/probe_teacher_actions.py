"""Measure action agreement of frozen original LORO snapshots with archived Qwen.

Use physical pre-action states for policy comparison. Post-action state agreement
only checks the shifted training pairs; the latter states depend on the labels.
The 10-episode models leave episodes 11-30 out of offline optimization.
"""
import csv
import json
from functools import lru_cache

import numpy as np
import torch

from analyze_teacher_lookup import SCALE, lookup
from analyze_teacher_prefix import OUT, RESULTS, load_prefix, write_csv
from run_step5_boundary import DEVICE, ROOT, SEED, check, enforce_environment, sha
from train import ExperimentConfig, load_pretrained_ddqn

INDEX = RESULTS / "step7_gpu251"
INPUTS = {"pre": "observations", "post": "next_observations"}


def read_index(name):
    with (INDEX / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def teacher(name, steps):
    data = load_prefix(name, steps)
    return {k: v.reshape(-1, 2 if k != "actions" else 1) for k, v in data.items()}


def statistics(y, predicted, velocity):
    check(y.shape == predicted.shape == velocity.shape, "batch mismatch")
    counts = np.bincount(3*y + predicted, minlength=9).reshape(3, 3)
    totals, correct = counts.sum(axis=1), counts.diagonal()
    check(totals[0] > 0 and totals[2] > 0, "missing directional label")
    left, right = correct[0] / totals[0], correct[2] / totals[2]
    swing = np.where(velocity < 0, 0, 2)
    return dict(n=len(y), matches=int(correct.sum()), agreement=float(correct.sum()/len(y)),
                left_recall=float(left), right_recall=float(right), balanced_lr=float((left+right)/2),
                teacher_swing=float(np.mean(swing == y)), predicted_swing=float(np.mean(swing == predicted)),
                **{f"true{i}_pred{j}": int(counts[i, j]) for i in range(3) for j in range(3)})


def groups():
    for row in read_index("inventory.csv"):
        if row["segment"] != "1" or row["mode"] != "main":
            continue
        arm = row["arm"]
        if row["group"] == "short" and arm in ("llm", "random"):
            yield row, "7b" if arm == "llm" else "random", 10, 200, ("7b",)
        if row["group"] == "matrix" and arm.startswith(("32b_", "7bcut_")):
            size, n, _ = arm.split("_")
            refs = ("32b", "7b") if n == "10" else ("32b",)
            yield row, "32b" if size == "32b" else "7b", int(n), 100, refs


def baseline_rows(name, n, steps):
    data = teacher(name, steps)
    x, y = data["observations"], data["actions"].ravel()
    size = n * steps
    # Never give a baseline the result of the held-out action at prediction time.
    predictions = {"always_right": np.full_like(y[size:], 2)}
    for method, key in (("knn5", "observations"), ("knn5_shifted_keys", "next_observations")):
        xy = (data[key][:size] / SCALE).T.copy()
        predictions[method] = np.concatenate([lookup(x[i:i+128], xy, y[:size], 5)
                                              for i in range(size, len(x), 128)])
    for method, pred in predictions.items():
        yield dict(source=name, reference=name, episodes=n, steps_per_episode=steps,
                   method=method, input="pre", split="held_out",
                   **statistics(y[size:], pred, x[size:, 1]))


@torch.no_grad()
def main():
    enforce_environment(ExperimentConfig(seed=SEED, device="cuda"))
    idx = {r["path"]: r["sha256"] for r in read_index("model_snapshots.csv")}
    results, controls, matched_rng = [], set(), {}
    for run, source, n, steps, refs in groups():
        folder = run["path"]
        provenance = ROOT / folder / "provenance.json"
        check(sha(provenance) == run["provenance_sha256"], "experiment hash")
        record = json.loads(provenance.read_text(encoding="utf-8"))
        check(int(run["online_seed"]) == int(run["seed"]) + 10000 and
              int(run["buffer"]) == 0 and record["config"]["target_update_interval"] == 200,
              "online settings")
        if n == 10 and steps == 100:
            rng = (record["start_rng"], record["ready_rng"])
            check(matched_rng.setdefault(run["start_updates"], rng) == rng, "initial RNG mismatch")
        blocks = sorted({0, 1, 10, 50, 100, 200, int(run["online_blocks"])} |
                        ({270} if steps == 100 else set()))
        for block in blocks:
            rel = f"{folder}/models/b{block}.d3"
            check(sha(ROOT / rel) == idx[rel], "snapshot hash")
            model = load_pretrained_ddqn(ROOT / rel, DEVICE)
            check(model.impl.device == DEVICE, "inference device")
            for name in refs:
                data = teacher(name, steps)
                labels = data["actions"].ravel()
                velocity = data["observations"][:, 1]
                size = n * steps
                if n < 30:
                    controls.add((name, n, steps))
                for timing, key in INPUTS.items():
                    actions = model.predict(data[key]).reshape(-1)
                    for split, s in (("prefix", slice(0, size)), ("held_out", slice(size, None))):
                        if not labels[s].size:
                            continue
                        results.append(dict(source=source, reference=name, episodes=n,
                                            steps_per_episode=steps, train_seed=run["seed"],
                                            offline_updates=run["start_updates"], block=block,
                                            input=timing, split=split,
                                            **statistics(labels[s], actions[s], velocity[s]),
                                            path=rel, sha256=idx[rel]))
    check(len(set(r["path"] for r in results)) == 132, "unexpected number of checkpoints")
    baselines = [row for args in sorted(controls) for row in baseline_rows(*args)]
    OUT.mkdir(exist_ok=True)
    write_csv("action_agreement.csv", results)
    write_csv("action_baselines.csv", baselines)
    print(f"Saved {len(results)} comparisons and {len(baselines)} controls.")


if __name__ == "__main__":
    main()
