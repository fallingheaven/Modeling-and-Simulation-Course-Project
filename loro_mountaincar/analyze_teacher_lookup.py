"""Can a simple state/action lookup policy use the archived demonstrations?

All evaluation resets are separate from collection and coverage diagnostics.
At test time the policy sees only current position and velocity, with neither
a continuation controller nor a Q network. This is a diagnostic, not LORO.
"""
import gymnasium as gym
import numpy as np

from analyze_teacher_prefix import (ARMS, K, N, OUT, load_prefix, prefix_inputs,
                                    simulate, write_csv)


SPLITS = {"initial": range(930000, 930064), "check": range(940000, 940320)}
# Full ranges of the two MountainCar-v0 observation dimensions.
SCALE = np.array([1.8, 0.14])


def lookup(states, xy, actions, k):
    """Vote by frequency, breaking vote ties with the nearest tied action."""
    z = np.asarray(states, dtype=np.float64) / SCALE
    d2 = (z[:, 0, None] - xy[0]) ** 2 + (z[:, 1, None] - xy[1]) ** 2
    if k == 1:
        return actions[d2.argmin(axis=1)]
    idx = np.argpartition(d2, k, axis=1)[:, :k+1]
    near_dist = np.take_along_axis(d2, idx, axis=1)
    order = np.lexsort((idx, near_dist), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    # If distances tie across the cutoff, prefer earlier rows deterministically.
    ordered = np.take_along_axis(d2, idx, axis=1)
    for row in np.flatnonzero(ordered[:, k-1] == ordered[:, k]):
        idx[row] = np.argsort(d2[row], kind="stable")[:k+1]
    votes = actions[idx[:, :k]]
    counts = np.stack([(votes == a).sum(axis=1) for a in range(3)], axis=1)
    winner = np.take_along_axis(counts, votes, axis=1).argmax(axis=1)
    return votes[np.arange(len(votes)), winner]


def evaluate(envs, samples, k, seeds):
    xy = (samples[:, :2] / SCALE).T.copy()
    actions = samples[:, 2].astype(int)
    yield from rollouts(envs, lambda states: lookup(states, xy, actions, k), seeds)


def rollouts(envs, policy, seeds):
    """Evaluate any greedy batched policy without updating the agent."""
    for start in range(0, len(seeds), len(envs)):
        batch = seeds[start:start+len(envs)]
        active = {i: envs[i].reset(seed=seed)[0] for i, seed in enumerate(batch)}
        for step in range(1, 201):
            if not active:
                break
            selected = policy(list(active.values()))
            if len(selected) != len(active):
                raise ValueError("policy batch size mismatch")
            for i, action in zip(list(active), selected):
                obs, _, done, limit, _ = envs[i].step(int(action))
                if done or limit:
                    yield dict(seed=batch[i], reached=int(done), truncated=int(limit), steps=step)
                    del active[i]
                else:
                    active[i] = obs
        if active:
            raise RuntimeError("environment exceeded 200 steps")


def configurations(env):
    data, actions = prefix_inputs()
    for arm in ARMS:
        _, sample = simulate(env, arm, data, actions)
        for episodes in (10, N):
            for k in (1, 5):
                yield arm, "standard", episodes, K, k, sample[:episodes*K]
        if arm in data:
            post = np.column_stack((data[arm]["next_observations"].reshape(-1, 2), sample[:, 2]))
            yield arm, "author_shift", N, K, 5, post
    # Check whether clipping 7B to the shorter 32B recording caused the failure.
    full = load_prefix("7b", 200)
    samples = np.column_stack((full["observations"].reshape(-1, 2), full["actions"].ravel()))
    for episodes in (10, N):
        yield "7b", "standard", episodes, 200, 5, samples[:episodes*200]


def main():
    envs = [gym.make("MountainCar-v0") for _ in range(32)]
    summaries, reports = [], []
    try:
        space = envs[0].observation_space
        np.testing.assert_allclose(space.high - space.low, SCALE)
        for arm, timing, n, length, k, samples in configurations(envs[0]):
            for split, seeds in SPLITS.items():
                spec = dict(arm=arm, timing=timing, episodes=n, per_episode=length, k=k, split=split)
                rows = sorted(evaluate(envs, samples, k, seeds), key=lambda r: r["seed"])
                if [r["seed"] for r in rows] != list(seeds):
                    raise ValueError("missing or repeated test reset")
                reports.extend({**spec, **row} for row in rows)
                summaries.append(dict(**spec, n=len(rows), reached=sum(r["reached"] for r in rows),
                                      mean_capped_steps=float(np.mean([r["steps"] for r in rows]))))
            print(arm, timing, n, length, k, summaries[-2]["reached"], summaries[-1]["reached"], flush=True)
    finally:
        for env in envs:
            env.close()
    OUT.mkdir(exist_ok=True)
    write_csv("lookup_summary.csv", summaries)
    write_csv("lookup_episodes.csv", reports)


if __name__ == "__main__":
    main()
