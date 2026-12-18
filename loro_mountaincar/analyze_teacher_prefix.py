"""Compare archived MountainCar demonstrations with the same 100-step budget.

No learning, network requests, model loads, or changes to the published runs.
Each episode uses its original reset. At step 101 every arm switches to the
same velocity-sign controller. Its outcomes describe the states at handoff.
"""
import csv
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
INPUT = RESULTS / "step6_gpu251" / "author_audit"
OUT = RESULTS / "teacher_prefix"
# SHA-256 of the audited numeric arrays. Each observation precedes the action.
ARCHIVE = {
    "7b": (200, "230137f3f2fc041e85640707f368190da0ea05011151c9e37a6a5ad1f19ec2b3"),
    "32b": (100, "1ad702382642423dda3936ce9f2aa2515957b00bc3c724a1f0dc3dc3873659a5"),
}
SEED, N, K = 42069, 30, 100
ARMS = ("7b", "32b", "7b_shuffled", "32b_shuffled", "random", "right", "swing")


def load_prefix(name, steps=K):
    length, sha = ARCHIVE[name]
    if not 0 < steps <= length:
        raise ValueError(f"{name} has {length} steps per episode")
    path = INPUT / f"verified_{name}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"unexpected input for {name}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].reshape(N, length, *data[k].shape[1:])[:, :steps].copy()
                for k in ("observations", "actions", "next_observations")}


def swing(obs):
    return 0 if obs[1] < 0 else 2


def reference_states(env):
    """Independent successful rollouts for an empirical coverage diagnostic."""
    bank = []
    for seed in range(910000, 910064):
        obs, _ = env.reset(seed=seed)
        while True:
            action = swing(obs)
            bank.append((*obs, action))
            obs, _, done, limit, _ = env.step(action)
            if done:
                break
            if limit:
                raise RuntimeError(f"reference policy timed out at {seed}")
    return np.array(bank)


def coverage(bank, sample, scale):
    # Fraction of reference transitions falling in a cell visited by the sample.
    # Also report the state-only fraction, so action matching can be distinguished.
    def cells(points):
        bins = np.floor((points[:, :2] + [1.2, .07]) / (scale * np.array([.05, .005])))
        return np.column_stack((bins, points[:, 2])).astype(int)
    ref, train = cells(bank), cells(sample)
    fractions = []
    for size in (2, 3):
        seen = set(map(tuple, train[:, :size]))
        fractions.append(sum(tuple(row) in seen for row in ref[:, :size]) / len(ref))
    return fractions


def simulate(env, arm, data, actions):
    env.reset(seed=SEED)  # original collection performed a reset before episode one
    rows, samples = [], []
    for ep in range(N):
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs, data["7b"]["observations"][ep, 0])
        initial = float(obs[0])
        prefix, following = [], []
        for step in range(K):
            a = swing(obs) if arm == "swing" else int(actions[arm][ep, step])
            prefix.append((*obs, a))
            obs, reward, done, limit, _ = env.step(a)
            if done or limit or reward != -1:
                raise RuntimeError(f"{arm} ended before handoff")
            following.append(obs)
        prefix = np.asarray(prefix)
        samples.append(prefix)
        if arm in data:
            np.testing.assert_array_equal(prefix[:, :2], data[arm]["observations"][ep])
            np.testing.assert_array_equal(following, data[arm]["next_observations"][ep])
        x100, v100 = map(float, obs)
        elapsed = K
        while not (done or limit):
            obs, _, done, limit, _ = env.step(swing(obs))
            elapsed += 1
        v, a = prefix[:, 1], prefix[:, 2]
        rows.append(dict(arm=arm, episode=ep + 1, x0=initial, x100=x100, v100=v100,
                         leftward=int(sum(v < 0)), push_left_while_left=int(sum((v < 0) & (a == 0))),
                         push_right=int(sum(a == 2)), peak_speed=float(np.max(np.abs(np.array(following)[:, 1]))),
                         reached_after_handoff=int(done), truncated=int(limit), capped_steps=elapsed))
    return rows, np.concatenate(samples)


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prefix_inputs():
    data = {k: load_prefix(k) for k in ARCHIVE}
    np.testing.assert_array_equal(data["7b"]["observations"][:, 0], data["32b"]["observations"][:, 0])
    rng = np.random.default_rng(20261215)
    actions = {k: d["actions"] for k, d in data.items()}
    for k in data:
        shuffled = np.stack([rng.permutation(a) for a in actions[k]])
        np.testing.assert_array_equal(np.sort(shuffled, axis=1), np.sort(actions[k], axis=1))
        actions[k + "_shuffled"] = shuffled
    actions["random"] = rng.integers(3, size=(N, K))
    actions["right"] = np.full((N, K), 2)
    return data, actions


def main():
    data, actions = prefix_inputs()
    env = gym.make("MountainCar-v0")
    episodes, totals = [], []
    try:
        if env.spec.max_episode_steps != 200:
            raise ValueError("expected the 200-step time limit")
        bank = reference_states(env)
        for arm in ARMS:
            rows, sample = simulate(env, arm, data, actions)
            episodes.extend(rows)
            stats = dict(arm=arm, episodes=N, prefix_steps=len(sample), reference_steps=len(bank))
            for key in ("leftward", "push_left_while_left", "push_right", "reached_after_handoff"):
                stats[key] = sum(r[key] for r in rows)
            for key in ("peak_speed", "capped_steps"):
                stats["mean_" + key] = float(np.mean([r[key] for r in rows]))
            for name, scale in (("fine", .5), ("base", 1.), ("coarse", 2.)):
                stats["state_" + name], stats["state_action_" + name] = coverage(bank, sample, scale)
            totals.append(stats)
    finally:
        env.close()
    OUT.mkdir(exist_ok=True)
    write_csv("episodes.csv", episodes)
    write_csv("summary.csv", totals)
    print(f"Gymnasium {gym.__version__}, NumPy {np.__version__}, {len(bank)} reference steps")
    for t in totals:
        print(t["arm"], t["reached_after_handoff"], round(t["mean_capped_steps"], 2),
              round(t["state_action_base"], 4))


if __name__ == "__main__":
    main()
