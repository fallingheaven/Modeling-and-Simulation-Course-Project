"""Score the pinned authors' MountainCar curves. Never execute downloaded Python."""
import argparse
import hashlib
import json
import pickle
import pickletools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".runs/step5"
OUTPUT = ROOT / "results/step5_gpu251/author_audit"
REV = "2fb45b45b832070b7da13f36ce64c07ef47f6220"
MAIN = "data/cache_MountainCar_Neps_10.pkl"
AUX = "data/cache_MountainCar_on_policy_pretrain_exp.pkl"
AUX_RAND = AUX.replace(".pkl", "_rand.pkl")
HASHES = {
    MAIN: "951b0da78bf422c3fac1b79650fc8f501ff7cb49",
    AUX: "61ad00c7d939e8679f83a6891e1453740ae73986",
    AUX_RAND: "61ad00c7d939e8679f83a6891e1453740ae73986",
    "online_main.py": "3ae2387acf9570ea416cd2894d35502cf254d617",
    "on_policy_pretrain_exp.py": "66869724fc84f8c04e3d9096a6eac4477c9e65b0",
    "visualization.ipynb": "5a611a1caaff5bd9ae3b692a903d6e24e723c043",
}
LABELS = {"llm": -45453, "mix": -59752, "online": -57616,
          "policy": -60000, "random": -516516}


def cache(data):
    # Only primitive containers and doubles occur in these pinned cache files.
    allowed = {"SETITEMS", "MEMOIZE", "MARK", "SHORT_BINUNICODE", "EMPTY_LIST",
               "PROTO", "APPENDS", "STOP", "EMPTY_DICT", "BINFLOAT", "FRAME"}
    for opcode, _, pos in pickletools.genops(data):
        if opcode.name not in allowed:
            raise ValueError((opcode.name, pos))
    if pos + 1 != len(data):
        raise ValueError("Trailing data")
    return pickle.loads(data)


def verify_inputs():
    files, sources = {}, {}
    for filename, blob in HASHES.items():
        if filename == MAIN:
            path = ROOT / filename
        elif filename == "online_main.py":
            path = ROOT / ".runs/author_repo_audit" / filename
        else:
            path = LOCAL / (Path(filename).name + ".source")
        data = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != blob:
            raise ValueError(f"Unexpected source version: {filename}")
        sources[filename] = {"url": f"https://github.com/duongnhatthang/LORO-legacy/blob/{REV}/{filename}",
                             "git_blob": actual, "sha256": hashlib.sha256(data).hexdigest(),
                             "bytes": len(data)}
        files[filename] = data
    if files[AUX] != files[AUX_RAND]:
        raise ValueError("Expected shared auxiliary cache")
    return cache(files[MAIN]), cache(files[AUX]), sources


def extract(main, aux):
    frames, summaries, checks = [], [], []
    for condition, label in LABELS.items():
        matrix = []
        for i in range(5):
            key = {"llm": f"pretrain_7b_3000_{i}", "online": f"online_{i}",
                   "mix": f"finetune_7b_{i}", "policy": f"pretrain_10_eps_3000_steps_{i}",
                   "random": f"pretrain_10_eps_3000_steps_{i}_rand"}[condition]
            arr = np.asarray((aux if condition in {"policy", "random"} else main)[key])
            n = 0 if condition == "online" else 10
            if condition in ("llm", "mix"):
                # Qwen-7B first 10 measured returns are all -200.
                display = np.r_[np.full(10, -200.), arr[:290]]
            else:
                display = arr[:300]
            if len(display) != 300 or not np.isfinite(display).all():
                raise ValueError(key)
            if np.min(display[n:]) < -200 or np.max(display) > -1:
                raise ValueError("outside range: " + key)
            matrix.append(display)
            frames.append(pd.DataFrame(dict(condition=condition, round=i+1, key=key,
                point=np.arange(1, 301), reward=display,
                phase=np.where(np.arange(300)<n, "prefix", "online"))))
            summaries.append(dict(condition=condition, round=i+1, key=key,
                raw_length=len(arr), prefix_n=n, prefix_sum=display[:n].sum(),
                prefix_below_floor=int((display[:n] < -200).sum()),
                displayed_online_sum=display[n:].sum(), first_online=display[n],
                score=display.sum(), score_clip_prefix=np.maximum(display,-200).sum(),
                first_better_raw=(np.flatnonzero(arr > -200)[0]+1 if (arr > -200).any() else None),
                prior_online_blocks=(i*5990 if condition == "llm" else 0)))
        matrix = np.asarray(matrix)
        # Reproduce Python sum on the pointwise mean including its truncation.
        notebook = sum(np.mean(matrix, axis=0))
        if int(notebook) != label:
            raise ValueError((condition, int(notebook), label))
        checks.append(dict(condition=condition, exact_mean=matrix.sum(axis=1).mean(),
                           pointwise_python_sum=repr(float(notebook)), figure_label=label,
                           clip_prefix_diagnostic=np.maximum(matrix, -200).sum(axis=1).mean()))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main_cache, aux, sources = verify_inputs()
    points, per_round, scores = extract(main_cache, aux)
    if len(points) != 7500 or len(per_round) != 25:
        raise RuntimeError("incomplete")
    extra = []
    for n in [10, 20, 30]:
        for steps in [1000, 3000]:
            for suffix in ["", "_rand"]:
                raw = np.array([aux[f"pretrain_{n}_eps_{steps}_steps_{i}{suffix}"] for i in range(5)])
                prefix = raw[:, :n]
                extra.append(dict(episodes=n, steps=steps, dataset="random" if suffix else "policy",
                    low_prefix_count=int((prefix < -200).sum()), prefix_points=prefix.size,
                    min_prefix=float(prefix.min()), max_prefix=float(prefix.max()),
                    low_online_count=int((raw[:,n:] < -200).sum())))
    out = args.output_dir
    out.mkdir(parents=True)
    (out / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    points.to_csv(out / "paper_points.csv", index=False)
    per_round.to_csv(out / "paper_rounds.csv", index=False)
    scores.to_csv(out / "paper_scores.csv", index=False)
    pd.DataFrame(extra).to_csv(out / "all_auxiliary_ranges.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
