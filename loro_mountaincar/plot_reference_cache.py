"""Legacy five-point moving-average check of the MountainCar release cache.

This is a reference plot, not a new training run. It is useful for checking
that the local curve format and the released sequential-run behavior agree.
For the paper's mix prefix, figure labels, and actual round semantics use
audit_step5_cache.py and replot_loro_mountaincar.py. Historical output here
uses 300 online mix points and a row identifier in the seed column.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from train import plot_curves, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        default="data/cache_MountainCar_Neps_10.pkl",
    )
    parser.add_argument(
        "--output-dir",
        default="results/official_cache_reference",
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--pretrain-episodes", type=int, default=10)
    parser.add_argument(
        "--pretrain-steps",
        type=int,
        choices=[1000, 3000],
        default=3000,
        help="3000 matches Figure 2; 1000 matches the text/code default.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.cache).open("rb") as stream:
        cache = pickle.load(stream)

    rows: list[dict[str, object]] = []
    online_length = args.episodes - args.pretrain_episodes
    for run in range(5):
        loro_key = f"pretrain_7b_{args.pretrain_steps}_{run}"
        loro_online = list(cache[loro_key][:online_length])
        loro_curve = [-200.0] * args.pretrain_episodes + loro_online
        on_policy_curve = list(cache[f"online_{run}"][: args.episodes])
        mix_curve = list(cache[f"finetune_7b_{run}"][: args.episodes])
        for method, curve, phase in (
            ("loro", loro_curve, "official-cache"),
            ("on-policy", on_policy_curve, "official-cache"),
            ("loro-mix", mix_curve, "official-cache"),
        ):
            for episode, reward in enumerate(curve, start=1):
                rows.append(
                    {
                        "run": run,
                        "seed": 42069 + run,
                        "episode": episode,
                        "reward": float(reward),
                        "phase": phase,
                        "method": method,
                    }
                )

    curves = pd.DataFrame(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(output_dir / "curve_points.csv", index=False)
    summary = summarize(curves, output_dir)
    plot_curves(curves, output_dir)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "source": str(Path(args.cache).resolve()),
                "note": "Authors' released cache; not a local retraining run.",
                "episodes_plotted": args.episodes,
                "pretrain_steps": args.pretrain_steps,
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
