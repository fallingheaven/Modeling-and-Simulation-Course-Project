"""Reproduce the 5990-block MountainCar cache horizon with one continuing DDQN."""

import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd
from d3rlpy.logging import NoopAdapterFactory

from experiment_state import atomic_csv, atomic_json, fingerprint, load_checkpoint, save_checkpoint
from train import (OFFICIAL_DATA, ExperimentConfig, episode_returns, evaluate_online,
                   load_mdp_dataset, load_pretrained_ddqn, make_env_pair, resolve_device,
                   seed_everything)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/author_5990_shared_cpu"
DEFAULT_AUTHOR_PRETRAINED = (
    ROOT / ".runs/author_repo_audit/MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl"
)
BLOCKS = 5990
PREFIX = 290


def load_pretrained_model(path, device="cpu"):
    """Load a trusted checkpoint, preserving the native CUDA pickle on GPU."""
    import torch

    if path.suffix.lower() == ".d3":
        return load_pretrained_ddqn(path, device)

    if device.startswith("cuda"):
        with path.open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, d3rlpy.algos.DoubleDQN):
            raise TypeError(f"Expected DoubleDQN weights, got {type(model)!r}")
        return model

    original_load = torch.load

    def cpu_load(*args, **kwargs):
        kwargs["map_location"] = "cpu"
        return original_load(*args, **kwargs)

    torch.load = cpu_load
    try:
        with path.open("rb") as stream:
            model = pickle.load(stream)
    finally:
        torch.load = original_load
    if not isinstance(model, d3rlpy.algos.DoubleDQN):
        raise TypeError(f"Expected DoubleDQN weights, got {type(model)!r}")
    model._device = "cpu:0"
    model.impl._device = "cpu:0"
    return model


def summarize(out, rewards, initial, blocks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rewards or len(rewards) % blocks:
        raise ValueError("Long-horizon summary requires complete rounds")
    rounds = len(rewards) // blocks
    local = np.asarray(rewards).reshape(rounds, blocks)
    prefix_length = min(PREFIX, blocks)
    with (ROOT / "data/cache_MountainCar_Neps_10.pkl").open("rb") as stream:
        cache = pickle.load(stream)
    reference = np.asarray(
        [cache[f"pretrain_7b_3000_{i}"] for i in range(rounds)]
    )[:, :blocks]
    assert local.shape == reference.shape and np.all((-200 <= local) & (local <= -1))
    rows, curves = [], []
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for label, values, color in (("Local training", local, "#126380"),
                                 ("Author cache", reference, "#bd5e22")):
        plotted = np.column_stack(
            (np.tile(initial, (rounds, 1)), values[:, :prefix_length])
        )
        for i, (plot_row, full_row) in enumerate(zip(plotted, values), 1):
            improved = np.flatnonzero(full_row > -200)
            rows.append(dict(source=label, round=i, prefix_sum=plot_row.sum(),
                             first_improved_online=int(improved[0])+1 if improved.size else None,
                             improved_in_full=int(improved.size), last_100_mean=full_row[-100:].mean()))
            curves.extend((label, i, x, score) for x, score in enumerate(plot_row, 1))
        mean = plotted.mean(axis=0)
        axes[0].plot(np.arange(1, len(mean) + 1), mean,
                     color=color, lw=1, label=label)
        axes[1].plot(np.arange(1, blocks+1), pd.Series(values[0]).rolling(50, min_periods=1).mean(),
                     color=color, lw=1, label=label)
    for ax in axes:
        ax.set_ylabel("Evaluation return")
        ax.legend()
    axes[0].set_xlabel(f"Figure 2 point (mean across {rounds} sequential rounds)")
    axes[1].set_xlabel("Online block in first round (50-point moving average)")
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    detail = pd.DataFrame(rows)
    atomic_csv(out / "per_round.csv", detail)
    atomic_csv(out / "figure2_points.csv", pd.DataFrame(curves, columns=["source","round","point","reward"]))
    atomic_csv(out / "figure2_summary.csv", detail.groupby("source", as_index=False).agg(
        mean_cumulative_return=("prefix_sum", "mean")))


def run(out, resume, pretrained_path, stop_after_rounds, seed=42069,
        pretrain_steps=3000, protocol="author", blocks=BLOCKS, device="cpu"):
    if blocks <= 0:
        raise ValueError("blocks must be positive")
    cfg = ExperimentConfig(episodes=blocks+10, pretrain_steps=pretrain_steps,
                           seed=seed, device=device,
                           protocol=protocol, data_path=str(ROOT / OFFICIAL_DATA),
                           output_dir=str(out))
    config, inputs = asdict(cfg), fingerprint(cfg)
    resolved_device = resolve_device(device)
    if device == "cuda":
        import torch
        inputs.update(resolved_device=resolved_device, python=platform.python_version(),
                      os=platform.platform(), gpu=torch.cuda.get_device_name(0),
                      cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
        try:
            inputs["versions"]["scipy"] = version("scipy")
        except PackageNotFoundError:
            inputs["versions"]["scipy"] = None
    inputs["runner"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    inputs["blocks_per_round"] = blocks
    inputs["prefix_length"] = min(PREFIX, blocks)
    pretrained_path = pretrained_path.resolve()
    if not pretrained_path.is_file():
        raise FileNotFoundError(f"Pretrained model not found: {pretrained_path}")
    inputs["pretrained_model"] = dict(
        path=str(pretrained_path),
        sha256=hashlib.sha256(pretrained_path.read_bytes()).hexdigest(),
    )
    if inputs["torch_threads"] != 1:
        raise ValueError("Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1")
    checkpoint = out / "checkpoint.pkl"
    work = ROOT / ".runs" / out.name
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    data = load_mdp_dataset(cfg.data_path)
    initial = episode_returns(data)[:10]
    total = blocks * cfg.runs
    target = blocks * stop_after_rounds
    if resume:
        state = load_checkpoint(checkpoint, config, inputs)
        if len(state["rewards"]) > target:
            raise ValueError("Checkpoint is already beyond the requested round count")
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Nonempty output {out}; use --resume")
        seed_everything(cfg.seed)
        model = load_pretrained_model(pretrained_path, resolved_device)
        seed_everything(cfg.seed)
        state = dict(config=config, fingerprint=inputs, model=model, envs=make_env_pair(cfg, cfg.seed),
                     rewards=[], buffer=None)
        (out / "models").mkdir()
        model.save(str(out / "models/initial.d3"))
        pretrain_metadata_path = pretrained_path.parent / "metadata.json"
        pretrain_metadata = (
            json.loads(pretrain_metadata_path.read_text(encoding="utf-8"))
            if pretrain_metadata_path.is_file()
            else None
        )
        local_pretrain = pretrain_metadata is not None
        atomic_json(
            out / "pretrained_source.json",
            dict(
                source=(
                    "local pretraining" if local_pretrain else
                    "duongnhatthang/LORO-legacy coverage "
                    "b6c307ff25234776f4218d31a4500772a029eb87"
                ),
                relative_path=(
                    (str(pretrained_path.relative_to(ROOT))
                     if pretrained_path.is_relative_to(ROOT)
                     else str(pretrained_path))
                    if local_pretrain and sys.version_info >= (3, 9) else
                    str(pretrained_path)
                    if local_pretrain else
                    "models/MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl"
                ),
                local_path=str(pretrained_path),
                sha256=inputs["pretrained_model"]["sha256"],
                pretrain_seed=(
                    pretrain_metadata["config"]["seed"]
                    if local_pretrain else None
                ),
                pretrain_steps=(
                    pretrain_metadata["config"]["pretrain_steps"]
                    if local_pretrain else None
                ),
            ),
        )
        save_checkpoint(checkpoint, state)
    model, (env, eval_env), rewards = state["model"], state["envs"], state["rewards"]
    if device == "cuda":
        modules = model.impl.modules
        networks = (modules.q_funcs, modules.targ_q_funcs)
        if model.impl.device != resolved_device or any(
            str(param.device) != resolved_device for network in networks for param in network.parameters()
        ):
            raise RuntimeError("Online or target network is on the wrong device")
        atomic_json(out / "runtime.json", dict(
            fingerprint=inputs, model_class=type(model).__name__,
            optimizer=type(modules.optim).__name__,
            effective_target_update_interval=model.config.target_update_interval,
            batch_size=model.config.batch_size, gamma=model.config.gamma,
            learning_rate=model.config.learning_rate, device=model.impl.device,
            environment=env.spec.id, time_limit=env.spec.max_episode_steps,
            model_grad_step_at_entry=model.grad_step,
            completed_blocks_at_entry=len(rewards),
        ))
    explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
    logger = NoopAdapterFactory()
    def report(status):
        atomic_json(out / "progress.json", dict(status=status, completed_blocks=len(rewards),
                    total_blocks=total, completed_rounds=len(rewards)//blocks, blocks_per_round=blocks,
                    target_blocks=target, target_rounds=stop_after_rounds,
                    training_steps=cfg.max_episode_len*len(rewards), config=config, fingerprint=inputs))
    try:
        report("running")
        for offset in range(len(rewards), target):
            rnd, idx = divmod(offset, blocks)
            if idx == 0:
                state["buffer"] = d3rlpy.dataset.ReplayBuffer(
                    buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size), env=env)
            model.fit_online(env=env, buffer=state["buffer"], explorer=explorer, n_steps=200,
                             logger_adapter=logger, show_progress=False)
            rewards.append(evaluate_online(model, env, eval_env, cfg))
            point = idx + 1
            if point in (PREFIX, blocks):
                path = out / "models" / f"round_{rnd+1:02d}_block_{point}.d3"
                tmp = path.with_suffix(".tmp.d3")
                model.save(str(tmp))
                tmp.replace(path)
            if point % 50 == 0 or point in (1, PREFIX, blocks):
                if point == blocks:
                    state["buffer"] = None
                save_checkpoint(checkpoint, state)
                indices = np.arange(len(rewards))
                atomic_csv(out / "online_scores.csv", pd.DataFrame(
                    dict(round=1+indices//blocks, block=1+indices%blocks, reward=rewards)))
                report("running")
        summarize(out, rewards, initial, blocks)
        report("complete" if len(rewards) == total else "paused")
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pretrained-model", type=Path,
                        default=DEFAULT_AUTHOR_PRETRAINED)
    parser.add_argument("--stop-after-rounds", type=int, default=5,
                        choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--pretrain-steps", type=int, default=3000)
    parser.add_argument("--protocol", choices=["author", "legacy"], default="author")
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or DEFAULT_OUT.with_name(f"author_5990_shared_{args.device}")
    run(output_dir.resolve(), args.resume, args.pretrained_model,
        args.stop_after_rounds, args.seed, args.pretrain_steps,
        args.protocol, args.blocks, args.device)
