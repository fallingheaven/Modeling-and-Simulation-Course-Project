"""Independent MountainCar state bank and frozen linear readouts.

The supervised analysis never updates any DDQN parameters. Targets are computed
from observable state and deterministic dynamics, not from training rewards.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from run_step5_boundary import BASE, DEVICE, check

OUT = BASE / "features"
POLICIES = ("random", "right", "swing", "noisy")
TARGETS = ("position", "velocity", "energy", "coast_dx30", "swing_steps")
RIDGE = np.array([1e-8, 1e-6, 1e-4, 1e-2, 1.])
PER_TRAJECTORY = 64


def energy(x, v):
    # Continuous analogue of the -0.0025*cos(3*x) gravity term.
    return .5*v**2 + (.0025/3.)*(1+np.sin(3*x))


def reference_rollout(states, steps, coast):
    x, v = states.astype(np.float64).T.copy()
    done = np.zeros(len(states), dtype=bool)
    duration = np.zeros(len(states))
    for _ in range(steps):
        thrust = 0. if coast else np.where(v >= 0., .001, -.001)
        velocity = np.clip(v + thrust - .0025*np.cos(3*x), -.07, .07)
        position = np.clip(x + velocity, -1.2, .6)
        velocity[(position == -1.2) & (velocity < 0)] = 0.
        x, v = np.where(done, x, position), np.where(done, v, velocity)
        duration += ~done
        done |= (x >= .5) & (v >= 0.)
        if done.all():
            break
    return x, duration


def make_bank():
    env = gym.make("MountainCar-v0")
    rows = []
    try:
        for index, behavior in enumerate(POLICIES):
            for ep in range(64):
                seed = 810000 + 1000*index + ep
                split = "train" if ep < 32 else ("valid" if ep < 44 else "test")
                rng = np.random.default_rng(seed)
                obs, _ = env.reset(seed=seed)
                path = []
                for step in range(200):
                    action = 2 if obs[1] >= 0 else 0
                    if behavior == "random" or (behavior == "noisy" and rng.random() < .25):
                        action = int(rng.integers(3))
                    elif behavior == "right":
                        action = 2
                    path.append((step, float(obs[0]), float(obs[1]), action))
                    obs, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        break
                check(len(path) >= PER_TRAJECTORY, "episode too short")
                for k in np.linspace(0, len(path)-1, PER_TRAJECTORY, dtype=int):
                    rows.append((seed, behavior, split, *path[k]))
    finally:
        env.close()
    df = pd.DataFrame(rows, columns=["episode_seed", "behavior", "split", "step",
                                    "position", "velocity", "action"])
    x = df[["position", "velocity"]].to_numpy()
    df["energy"] = energy(*x.T)
    df["coast_dx30"] = reference_rollout(x, 30, True)[0] - x[:, 0]
    df["swing_steps"] = reference_rollout(x, 200, False)[1]
    check(df.groupby("episode_seed").split.nunique().max() == 1, "split leakage")
    return df


def direction_acc(reference, prediction):
    pos = reference > 0
    neg = reference < 0
    return float(.5 * ((prediction[pos] > 0).mean() + (prediction[neg] < 0).mean()))


class Probes:
    def __init__(self, frame):
        self.frame = frame
        self.states = frame[["position", "velocity"]].to_numpy(dtype=np.float32)
        self.targets = frame[list(TARGETS)].to_numpy(dtype=np.float64)
        self.train, self.valid, self.test = (frame.split.eq(s).to_numpy()
                                            for s in ("train", "valid", "test"))
        self.test_swing = self.test & frame.behavior.eq("swing").to_numpy()
        self.tensor = torch.as_tensor(self.states, device=DEVICE)

    def ridge(self, values):
        """Tune per target on validation episodes. No scaling from validation/test."""
        x = np.asarray(values, dtype=np.float64)
        y = self.targets
        tr, va, te = self.train, self.valid, self.test
        xm, xs = x[tr].mean(0), x[tr].std(0)
        keep = xs > 1e-7
        z = (x[:, keep] - xm[keep]) / xs[keep]
        ym = y[tr].mean(0)
        gram = (z[tr].T @ z[tr]) / tr.sum()
        d, v = np.linalg.eigh(gram)
        cross = (z[tr].T @ (y[tr]-ym)) / tr.sum()
        projected = v.T @ cross
        weights = np.stack([v @ (projected / (d.clip(min=0)[:, None]+lam)) for lam in RIDGE])
        preds = (z[va] @ weights) + ym
        loss = ((preds - y[va])**2).mean(axis=1)
        best = np.argmin(loss, axis=0)
        coef = np.stack([weights[idx, :, j] for j, idx in enumerate(best)], axis=1)
        actual = y[te]
        pred = z[te] @ coef + ym
        r2 = 1. - ((pred-actual)**2).sum(axis=0) / ((actual-actual.mean(0))**2).sum(axis=0)
        result = {f"r2_{k}": float(score) for k, score in zip(TARGETS, r2)}
        swing = self.test_swing[te]
        for name, actual_i, pred_i in zip(TARGETS, actual[swing].T, pred[swing].T):
            result[f"swing_mae_{name}"] = float(np.mean(np.abs(pred_i-actual_i)))
        result.update({f"lambda_{k}": float(RIDGE[idx]) for k, idx in zip(TARGETS, best)})
        result["direction_balanced"] = direction_acc(actual[:, 1], pred[:, 1])
        result["active"] = int(keep.sum())
        return result

    def geometry(self, values, ref=None):
        z = values.astype(np.float64)
        mean = z[self.train].mean(0)
        train = z[self.train] - mean
        gram = train.T @ train
        d, vec = np.linalg.eigh(gram)
        d = d.clip(min=0)
        check(d.sum() > 0, "constant representation")
        stats = dict(pc1_var=d[-1]/d.sum(), pc12_var=d[-2:].sum()/d.sum(),
                     participation_ratio=d.sum()**2 / np.sum(d**2),
                     activation_rms=np.sqrt(np.mean(z[self.test]**2)))
        if ref is not None:
            a = z[self.test] - z[self.test].mean(0)
            b = ref[self.test].astype(np.float64)
            b -= b.mean(0)
            stats["cka_untrained"] = np.sum((a.T @ b)**2) / (
                np.linalg.norm(a.T @ a)*np.linalg.norm(b.T @ b))
        scores = (z[self.test] - mean) @ vec[:, [-1, -2]]
        return stats, scores

    @torch.no_grad()
    def extract(self, model):
        qnet = model.impl.modules.q_funcs[0]
        check(str(next(qnet.parameters()).device) == DEVICE, "feature inference device")
        qnet.eval()
        h1 = qnet.encoder._layers[:2](self.tensor)
        h2 = qnet.encoder._layers[2:](h1)
        q = qnet._fc(h2)
        # Guard against accidentally probing a target net or a pre-activation layer.
        torch.testing.assert_close(q, qnet(self.tensor).q_value, rtol=1e-5, atol=1e-5)
        return h1.cpu().numpy(), h2.cpu().numpy(), q.cpu().numpy()

    def q_metrics(self, q):
        x, qt = self.states[self.test], q[self.test]
        acts = qt.argmax(1)
        ratios = np.bincount(acts, minlength=3)/len(acts)
        gap = np.sort(qt, axis=1)
        desired = np.where(x[:, 1] >= 0, 2, 0)
        swing = self.test_swing[self.test]
        return dict(q_mean=float(qt.mean()), maxq_mean=float(qt.max(1).mean()),
                    q_gap_median=float(np.median(gap[:, 2]-gap[:, 1])),
                    choose_left=ratios[0], choose_coast=ratios[1], choose_right=ratios[2],
                    action_concentration=ratios.max(), align_swing=float((acts[swing]==desired[swing]).mean()),
                    align_balanced=direction_acc(x[:, 1], acts-1),
                    align_all=float((acts==desired).mean()))


def coverage(corpus, frame):
    states, actions = corpus.observations, corpus.actions.reshape(-1)
    v = states[:, 1]
    ref = frame[(frame.split == "test") & (frame.behavior == "swing")]
    reference = ref[["position", "velocity"]].to_numpy()
    ref_action = ref.action.to_numpy()
    stats = dict(transitions=len(actions), pos_min=float(states[:,0].min()),
                 pos_max=float(states[:,0].max()), speed_abs=float(np.abs(v).mean()),
                 speed_peak=float(np.abs(v).max()), align=float((actions == np.where(v>=0, 2, 0)).mean()))
    for i, a in enumerate(["left", "coast", "right"]):
        stats[a] = int((actions == i).sum())
    # Common state/action bins over the actual Gymnasium domain.
    for nx, nv in [(18, 14), (36, 28), (72, 56)]:
        def encode(x):
            indices = np.floor((x.astype(np.float64)+[1.2,.07])/[1.8,.14]*[nx,nv])
            pos, vel = indices.clip([0, 0], [nx-1, nv-1]).astype(int).T
            return pos * nv + vel
        held = encode(reference)
        for prefix, obs in [("pre", states), ("post", corpus.next_observations)]:
            idx = encode(obs)
            stats[f"{prefix}_bins_{nx}"] = len(np.unique(idx))
            stats[f"{prefix}_state_{nx}"] = np.isin(held, idx).mean()
            stats[f"{prefix}_pair_{nx}"] = np.isin(3*held+ref_action, 3*idx+actions).mean()
    return stats
