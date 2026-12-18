"""Combine result directories produced by independent train.py runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_state import atomic_csv, atomic_json
from train import plot_curves, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "runs",
        nargs="+",
        help="Directories containing curve_points.csv, or the CSV files directly.",
    )
    parser.add_argument("--label")
    parser.add_argument("--expected-episodes", type=int, default=300)
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Reject any input whose resolved training device is not CUDA",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {output_dir}")

    frames, run_rows = [], []
    source_paths = []
    source_metadata = []
    seen_weights = set()
    global_run = 0
    for source_index, item in enumerate(args.runs):
        path = Path(item)
        if path.is_dir():
            source_dir = path
            path = path / "curve_points.csv"
        else:
            source_dir = path.parent
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        metadata_path = source_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config = metadata["config"]
        method = config["method"]
        if args.require_gpu:
            resolved_device = metadata.get("fingerprint", {}).get(
                "resolved_device"
            )
            if not str(resolved_device).startswith("cuda"):
                raise ValueError(
                    f"{source_dir}: GPU-only aggregation rejected "
                    f"resolved_device={resolved_device!r}"
                )
        if args.expected_episodes != config["episodes"]:
            raise ValueError(
                f"{source_dir}: expected episodes={args.expected_episodes}, "
                f"metadata has {config['episodes']}"
            )
        if frame["run"].nunique() != config["runs"]:
            raise ValueError(f"{source_dir}: run count differs from metadata")
        if not {"run", "episode", "reward", "phase", "seed"}.issubset(frame.columns):
            raise ValueError(f"{source_dir}: missing required curve columns")
        if frame.duplicated(["run", "episode"]).any():
            raise ValueError(f"{source_dir}: duplicate (run, episode)")
        if not frame.reward.between(-200, -1).all():
            raise ValueError(f"{source_dir}: reward outside MountainCar range")

        expected_phases = None
        if method == "loro":
            expected_phases = (
                ["llm"] * config["pretrain_episodes"]
                + ["online"] * (args.expected_episodes - config["pretrain_episodes"])
            )
        external = metadata.get("fingerprint", {}).get(
            "external_pretrained_model"
        )
        if external:
            weight_sha = external["sha256"]
            identity = (config["seed"], weight_sha)
            if identity in seen_weights:
                raise ValueError("Duplicate independent seed/weight input")
            seen_weights.add(identity)

        for source_run, run_frame in frame.groupby("run", sort=True):
            run_frame = run_frame.sort_values("episode")
            if run_frame.episode.tolist() != list(
                range(1, args.expected_episodes + 1)
            ):
                raise ValueError(f"{source_dir}: incomplete episode numbering")
            if expected_phases is not None and run_frame.phase.tolist() != expected_phases:
                raise ValueError(f"{source_dir}: unexpected phase distribution")
            if method in {
                "loro", "on-policy", "random-pretrain",
                "on-policy-pretrain", "loro-mix",
            }:
                model_path = (
                    source_dir / "models" / f"round_{int(source_run)+1:02d}.d3"
                )
                if not model_path.is_file():
                    raise FileNotFoundError(model_path)

            seeded = run_frame.assign(
                source=str(source_dir.resolve()),
                source_index=source_index,
                source_run=int(source_run),
                run=global_run,
            )
            frames.append(seeded)
            run_rows.append(
                {
                    "source": source_dir.name,
                    "source_index": source_index,
                    "source_run": int(source_run),
                    "global_run": global_run,
                    "seed": int(run_frame.seed.iloc[0]),
                    "method": method,
                    "cumulative_return": float(run_frame.reward.sum()),
                    "final_10_mean": float(run_frame.reward.tail(10).mean()),
                    "pretrained_model_sha256": (
                        external["sha256"] if external else None
                    ),
                }
            )
            global_run += 1

        source_metadata.append(
            {
                "source_index": source_index,
                "source": source_dir.name,
                "path": str(source_dir.resolve()),
                "method": method,
                "seed": config["seed"],
                "runs": config["runs"],
                "independent_seeds": config["independent_seeds"],
                "pretrained_model": external,
                "fingerprint": metadata.get("fingerprint"),
            }
        )
        source_paths.append(str(path.resolve()))

    curves = pd.concat(frames, ignore_index=True)
    if args.label:
        curves["method"] = args.label
    curves["episode"] = curves["episode"].astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(output_dir / "curve_points.csv", curves)
    summary = summarize(curves, output_dir)
    plot_curves(curves, output_dir)
    per_run = pd.DataFrame(run_rows)
    atomic_csv(output_dir / "per_run.csv", per_run)
    source_summary = per_run.groupby(
        ["source_index", "source"], as_index=False
    ).agg(
        seed=("seed", "first"),
        rounds=("source_run", "nunique"),
        cumulative_return_mean=("cumulative_return", "mean"),
        cumulative_return_sample_std=("cumulative_return", "std"),
        final_10_mean=("final_10_mean", "mean"),
        pretrained_model_sha256=("pretrained_model_sha256", "first"),
    )
    atomic_csv(output_dir / "source_summary.csv", source_summary)
    aggregate = pd.DataFrame(
        [
            {
                "independent_weight_units": len(source_summary),
                "cumulative_return_mean": float(
                    source_summary.cumulative_return_mean.mean()
                ),
                "cumulative_return_sample_std": float(
                    source_summary.cumulative_return_mean.std(ddof=1)
                ) if len(source_summary) > 1 else np.nan,
                "final_10_mean": float(source_summary.final_10_mean.mean()),
            }
        ]
    )
    atomic_csv(output_dir / "aggregate_summary.csv", aggregate)
    atomic_json(
        output_dir / "metadata.json",
        {
            "label": args.label or "combined",
            "expected_episodes": args.expected_episodes,
            "sources": source_metadata,
            "source_paths": source_paths,
            "independent_weight_units": len(source_summary),
            "validation": "passed",
            "summary": summary.to_dict(orient="records"),
            "aggregate": aggregate.to_dict(orient="records")[0],
        },
    )
    print(summary.to_string(index=False))
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
