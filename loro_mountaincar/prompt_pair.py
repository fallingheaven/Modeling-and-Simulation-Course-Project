"""Common protocol and integrity checks for the two MountainCar prompts."""
import csv
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from mountaincar_core import build_user_prompt, get_system_prompt


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/prompt_ab"
DATA = BASE / "collection"
CACHE = ROOT / ".runs/prompt_ab"
WEIGHTS = ROOT / ".runs/qwen25/verified"
REFERENCE = ROOT / "results/step6_gpu251/author_audit/verified_7b.npz"
SEED, WIDTH, HORIZON = 42069, 10, 200
SEEDS = tuple(range(SEED, SEED+5))
ARMS = ("A", "B")
HINT = ("The engine is weak, so building enough momentum may require moving "
        "away from the flag before climbing toward it.")
# The released translator concatenates two literals without an intervening space.
ORIGINAL = get_system_prompt(200).replace("right. Ensure", "right.Ensure")
ANCHOR = " The goal is to reach the flag placed"
assert ORIGINAL.count(ANCHOR) == 1
PROMPTS = {"A": ORIGINAL, "B": ORIGINAL.replace(ANCHOR, " " + HINT + ANCHOR)}
GENERATION = dict(max_new_tokens=2000, do_sample=True, top_p=0.6, top_k=0, temperature=0.9)
STEPS = (0, 1, 10, 50, 100, 200, 290)
EXTRA = (500, 1000)


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    ensure(rows, f"no data for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def prompt(arm, obs):
    return [{"role": "system", "content": PROMPTS[arm]},
            {"role": "user", "content": build_user_prompt(obs)}]


def last_digit(text):
    return next((c for c in reversed(text) if c.isdigit()), "")


def parse(full, completion):
    # Match MountainCarAgent.extract_action in the release. Its two fallback
    # checks use capitalized words inside response.lower(), so both fail.
    digit = last_digit(full.split("[/INST]")[-1].strip())
    ok = digit in ("1", "2", "3")
    generated = last_digit(completion)
    return (int(digit) - 1 if ok else 1), not ok, generated not in ("1", "2", "3"), not generated


def reset(episode):
    env = gym.make("MountainCar-v0")
    env.reset(seed=SEED)
    for _ in range(episode):
        obs, _ = env.reset()
    return env, obs


def original_starts():
    ensure(digest(REFERENCE) == "230137f3f2fc041e85640707f368190da0ea05011151c9e37a6a5ad1f19ec2b3",
           "archived starts changed")
    with np.load(REFERENCE, allow_pickle=False) as ref:
        return ref["observations"][::HORIZON]


def pack(records):
    """Build true pre/post arrays in episode order. Preserve both boundary flags."""
    return dict(observations=np.array([(r["x"], r["v"]) for r in records], dtype=np.float32),
                next_observations=np.array([(r["x_next"], r["v_next"]) for r in records], dtype=np.float32),
                actions=np.array([r["action"] for r in records], dtype=np.int64),
                rewards=np.array([r["reward"] for r in records], dtype=np.float32),
                terminated=np.array([r["terminated"] for r in records], dtype=np.bool_),
                truncated=np.array([r["truncated"] for r in records], dtype=np.bool_),
                episodes=np.array([r["episode"] for r in records], dtype=np.int16))


def validate(data, episodes):
    starts = original_starts()
    lengths = []
    i = 0
    for episode in episodes:
        env, obs = reset(episode)
        try:
            np.testing.assert_array_equal(obs, starts[episode-1])
            for step in range(1, HORIZON+1):
                ensure(episode == data["episodes"][i], "episode order")
                np.testing.assert_array_equal(obs, data["observations"][i])
                obs, r, end, limit, _ = env.step(int(data["actions"][i]))
                np.testing.assert_array_equal(obs, data["next_observations"][i])
                ensure(data["rewards"][i] == r == -1 and end == data["terminated"][i]
                       and limit == data["truncated"][i], "reward or boundary mismatch")
                i += 1
                if end or limit:
                    lengths.append(step)
                    break
        finally:
            env.close()
    ensure(i == len(data["actions"]) and len(lengths) == len(episodes), "unmatched transitions")
    return lengths


def load_group(arm, group):
    meta = read(DATA / f"{arm}{group}.json")
    path = DATA / f"{arm}{group}.npz"
    ensure(meta["data_sha256"] == digest(path), "rollout file changed")
    ensure(meta["protocol"] == digest(DATA / "protocol.json"), "collection protocol changed")
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    start = group * WIDTH + 1
    lengths = validate(data, range(start, start+WIDTH))
    ensure(lengths == meta["lengths"], "episode count or lengths")
    return data


def corpus(data):
    from dataset_utils import TransitionCorpus
    return TransitionCorpus(data["observations"], data["next_observations"], data["actions"],
                            data["rewards"], np.logical_or(data["terminated"], data["truncated"]).astype(np.float32))
