"""Five actual 300-point windows, separating shared and new-per-round DDQNs."""
import argparse

import numpy as np
import pandas as pd

from analyze_step5_boundaries import difference
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import ARMS, BASE, ROOT, SEED, SEEDS, WIDTH, check, read, sha, source
from run_step5_short import FRESH, OFFSET, location
from step5_metrics import (SUMMARY, completed, display, fixed_eval, matched_pair, paired_stats,
                           same_model, summary_window, valid_rewards)
from train import OFFICIAL_DATA

OUT = SUMMARY / "short"


def verify_collection(path, prefix):
    with np.load(path / "random_data.npz", allow_pickle=False) as data:
        obs, a, r, end = (data[k] for k in ("observations","actions","rewards","terminals"))
        stops = np.flatnonzero(end)
        lengths = np.diff(np.r_[-1, stops])
        check(len(stops) == 10 and stops[-1] == len(r)-1 and (lengths <= 200).all(), "episode lengths")
        np.testing.assert_array_equal(-lengths, prefix)
        check((r == -1).all() and np.isin(a, [0,1,2]).all(), "random data range")
        # Each stored position is post-action. For t>=1, use a_t to step from x_t to x_(t+1).
        pos, v = obs[:-1].astype(np.float64).T
        v = np.clip(v + .001*(a[1:]-1) - .0025*np.cos(3*pos), -.07, .07)
        pos = np.clip(pos + v, -1.2, .6)
        v[(pos == -1.2) & (v < 0)] = 0.
        mask = end[:-1] == 0
        np.testing.assert_allclose(np.column_stack((pos,v))[mask], obs[1:][mask], atol=2e-7, rtol=0)
        return len(a)


def verify(arm, seed, k, mode):
    path = location(arm, seed, k, mode)
    is_shared = arm in ARMS
    n = 300 if arm == "online" else WIDTH
    end = path / f"models/b{n}.d3"
    p, audit = completed(path, n, "curve.csv", f"models/b{n}.d3", "run_step5_short.py")
    expected = dict(arm=arm, seed=seed, online_seed=seed+OFFSET, mode=mode, segment=k,
                    online_blocks=n, target_update_interval=200 if is_shared else 1000)
    check(audit["config"] == expected, "short config")
    fp, initial = audit["fingerprint"], path / "models/b0.d3"
    check(fp["dataset_sha256"] == sha(ROOT / OFFICIAL_DATA) and
          audit["start_model_sha256"] == sha(initial), "initial model or dataset")
    prefix = audit["initial_returns"]
    if k > 1:
        prev = location(arm, seed, k-1)
        previous = read(prev / "progress.json")
        check(previous["checkpoint_sha256"] == fp["parent_sha256"] ==
              sha(prev / "checkpoint.pkl"), "history")
    if is_shared:
        orig, _, _ = source(arm, seed)
        init = orig / "models/initial.d3"
        check(fp["initial_sha256"] == sha(init) and audit["buffer_count"] == 0, "shared init")
        np.testing.assert_array_equal(prefix, [-200.] * 10)
        if mode == "reset" or k == 1:
            same_model(init, initial)
            check(audit["start_step"] == 3000, "offline init")
        else:
            same_model(prev / "models/b290.d3", initial)
            check(audit["start_step"] == previous["grad_step"], "shared updates")
    else:
        check(mode == "main", "fresh arm reset")
        if arm in ("online","mix"):
            check(audit["start_step"] == 0 and audit["buffer_count"] == (0 if arm == "online" else 2000),
                  "new DDQN")
            np.testing.assert_array_equal(prefix, [] if arm == "online" else [-200.]*10)
        elif arm == "split":
            check(audit["start_step"] == audit["before_fit_step"] + 3000 and
                  0 < audit["before_fit_step"] <= 2000 and 0 < audit["buffer_count"] <= 2000,
                  "online bootstrap")
        else:
            check(audit["start_step"] == 3000 and audit["before_fit_step"] == 0 and
                  verify_collection(path, prefix) == audit["buffer_count"], "random bootstrap")
    if audit["buffer_count"] == 0:
        same_model(initial, path / "models/b1.d3")
    raw = pd.read_csv(path / "curve.csv")
    np.testing.assert_array_equal(raw.point, np.arange(1, 301))
    np.testing.assert_array_equal(raw.phase, ["prefix"]*(300-n) + ["online"]*n)
    online = valid_rewards(raw.reward.to_numpy()[-n:], n)
    np.testing.assert_array_equal(raw.reward, display(prefix, online))
    metrics = summary_window(prefix, online)
    check(p["score"] == metrics["score"] and p["first_online"] == online[0], "short display")
    return audit, metrics, raw, end


def get_fixed(arm, seed, k, mode, end, early):
    if k in (1, 5) and mode == "main" and arm in ARMS:
        chosen = early[(early.arm == arm) & (early.training_seed == seed) & (early.segment == k)]
        check(len(chosen) == 64, "missing early fixed data")
        check((chosen.block == 290).all(), "early end")
        fixed = chosen.drop(columns=["phase","pretrain_step","arm","segment","block"]).rename(
            columns={"eval_seed":"seed"}).assign(run=arm, model_sha256=sha(end))
    else:
        fixed = fixed_eval(end, arm, seed)
    return fixed.assign(segment=k, mode=mode, online_seed=seed+OFFSET)


def rollup(rows):
    main = rows[rows["mode"] == "main"]
    group = main.groupby(["arm","seed","online_seed"], sort=False)
    check(group.size().eq(5).all() and group.segment.nunique().eq(5).all(), "five rounds required")
    by_seed = group.agg(score=("score","mean"), floor_rounds=("score",lambda x: (x == -60000).sum()),
                        mean290=("online290","mean"), fixed_successes=("fixed64","sum"),
                        all64=("fixed64", lambda x: (x == 64).sum()),
                        reached_170=("first_10avg_ge_-170","count")).reset_index()
    overall = by_seed.groupby("arm", sort=False).agg(
        seeds=("seed","nunique"), mean=("score","mean"), sd=("score","std"),
        median=("score","median"), mean290=("mean290","mean"), fixed_successes=("fixed_successes","sum"),
        all64=("all64","sum"), floor_rounds=("floor_rounds","sum"),
        reached_170=("reached_170","sum")).reset_index()
    paired = []
    for arm in [*ARMS,*FRESH]:
        if arm == "llm":
            continue
        a = by_seed[by_seed.arm == "llm"]
        b = by_seed[by_seed.arm == arm]
        match = pd.merge(a, b, on=["seed","online_seed"], validate="1:1")
        for r in match.itertuples():
            paired.append(dict(candidate="llm", control=arm, seed=r.seed, online_seed=r.online_seed,
                               delta=r.score_x-r.score_y, delta290=r.mean290_x-r.mean290_y,
                               fixed_delta=r.fixed_successes_x-r.fixed_successes_y))
    return by_seed, overall, pd.DataFrame(paired)


def round_pairs(table):
    """Display-window directions within seed. Do not count related rounds as seeds."""
    core = table[table["mode"].eq("main")].sort_values("segment",kind="stable")
    other = core[core.arm.ne("llm")]
    keys = ["seed","online_seed","segment"]
    data = other.merge(core[core.arm.eq("llm")][keys+["score","online290"]],
                       on=keys,suffixes=("_control","_llm"),validate="many_to_one")
    check(len(data)==len(other) and not data.duplicated(keys+["arm"]).any(),"round keys")
    data["display_delta"]=data.score_llm-data.score_control
    data["online290_delta"]=data.online290_llm-data.online290_control
    cols = ["arm","seed","online_seed"]
    check(data.groupby(cols).segment.nunique().eq(5).all(),"incomplete rounds")
    agg = data.groupby(cols,sort=False).agg(
        mean=("display_delta","mean"),first=("display_delta","first"),
        online290=("online290_delta","mean"),
        wins=("display_delta",lambda x:(x>0).sum()),ties=("display_delta",lambda x:(x==0).sum()),
        losses=("display_delta",lambda x:(x<0).sum())).reset_index()
    return data[cols+["segment","score_control","score_llm","display_delta","online290_delta"]],agg


def raw_baselines(table):
    """Observed returns before DDQN, counting the shared Qwen corpus only once."""
    from types import SimpleNamespace
    from dataset_utils import transition_corpus_from_author_dataset
    raw = load_mdp_dataset(ROOT / OFFICIAL_DATA).episodes[:10]
    corpus = transition_corpus_from_author_dataset(SimpleNamespace(episodes=raw),SEED)
    check(corpus.episode_lengths==[200]*10,"Qwen lengths")
    data = []
    def add(name,seed,k,arrays,path):
        h=sha(path)
        j=0
        for i,stop in enumerate(np.flatnonzero(arrays["terminals"])+1):
            obs=arrays["observations"][j:stop]
            action=arrays["actions"][j:stop].ravel().astype(int)
            score=float(arrays["rewards"][j:stop].sum())
            check(0 < stop-j <= 200 and score==j-stop,"baseline episode")
            count=np.bincount(action,minlength=3)
            goal=(obs[:,0]>=.5)&(obs[:,1]>=0)
            check(not goal[:-1].any(),"after goal")
            data.append(dict(policy=name,collection_seed=seed,round=k,episode=i+1,steps=stop-j,
                             reward=score,success=bool(goal[-1]),left=count[0],coast=count[1],
                             right=count[2],max_position=obs[:,0].max(),
                             data=path.relative_to(ROOT).as_posix(),sha256=h))
            j=stop
        check(i==9 and j==len(arrays["actions"]),"baseline size")
    add("llm",SEED,1,dict(observations=corpus.next_observations,actions=corpus.actions,
                         rewards=corpus.rewards,terminals=corpus.terminals),ROOT/OFFICIAL_DATA)
    for row in table[table.arm.eq("retain")].itertuples():
        path=location("retain",row.seed,row.segment)/"random_data.npz"
        with np.load(path, allow_pickle=False) as arrays:
            add("random",row.online_seed,row.segment,arrays,path)
            check(float(arrays["rewards"].sum())==row.prefix_sum,"random prefix")
    return pd.DataFrame(data)


def main(extra):
    out = OUT
    if not extra and (OUT / "audit.json").exists() and read(OUT / "audit.json")["extra"]:
        out = OUT / "primary"
    out.mkdir(parents=True, exist_ok=True)
    src = BASE / "features/early"
    early = pd.read_csv(src / "fixed_starts.csv")
    models = pd.read_csv(src / "models.csv")
    for row in models[models.block == WIDTH].itertuples():
        check(sha(ROOT / row.path) == row.model_sha256, "early archive")
    rows, points, fixed, pairs, provenance = [], [], [], [], []
    for seed in SEEDS:
        arms = [*ARMS, *FRESH] if extra or seed == SEED else list(ARMS)
        for arm in arms:
            records, info = {}, {}
            for k, mode in [(j, "main") for j in range(1,6)] + ([(2, "reset")] if arm in ARMS else []):
                audit, metrics, raw, end = verify(arm, seed, k, mode)
                f = get_fixed(arm, seed, k, mode, end, early)
                fixed.append(f)
                ids = dict(arm=arm, seed=seed, online_seed=seed+OFFSET, mode=mode, segment=k)
                row = dict(**ids, **metrics, fixed64=int(f.success.sum()), fixed_reward=f.reward.mean(),
                           start_step=audit["start_step"], replay=audit["buffer_count"],
                           interval=audit["config"]["target_update_interval"], shared=arm in ARMS)
                info[k,mode] = audit
                records[k,mode] = row
                rows.append(row)
                provenance.append(dict(**ids, model_sha256=sha(end), provenance_sha256=sha(end.parent.parent / "provenance.json"),
                                       curve_sha256=sha(end.parent.parent / "curve.csv"),
                                       start_sha256=audit["start_model_sha256"], start_rng=audit["start_rng"],
                                       ready_rng=audit["ready_rng"]))
                points.append(raw.assign(**ids))
            if arm in ARMS:
                matched = matched_pair(info[2,"main"], info[2,"reset"], long=False)
                pairs.append(dict(**difference(matched, records[2,"main"], records[2,"reset"],
                                               records[1,"main"]["fixed64"]),
                                  online_seed=seed+OFFSET, carry_fixed64=records[2,"main"]["fixed64"],
                                  reset_fixed64=records[2,"reset"]["fixed64"]))
    table, pairs = pd.DataFrame(rows), pd.DataFrame(pairs)
    table.loc[table.online_blocks<500,"last_500_mean"]=np.nan
    by_seed, overall, paired = rollup(table)
    per_round,per_condition=round_pairs(table)
    descriptive=raw_baselines(table)
    matched=per_condition.merge(paired,left_on=["arm","seed","online_seed"],
                                right_on=["control","seed","online_seed"],validate="1:1")
    check(len(matched)==len(paired)==len(per_condition),"paired count")
    np.testing.assert_allclose(matched["mean"],matched.delta,atol=1e-9)
    np.testing.assert_allclose(matched.online290,matched.delta290,atol=1e-9)
    check(len(pairs) == len(ARMS)*len(SEEDS), "pair count")
    prov = pd.DataFrame(provenance)
    shared = prov[(prov.segment == 1) & prov.arm.isin(ARMS)]
    check(shared.groupby("seed").ready_rng.nunique().eq(1).all(), "inconsistent online RNG")
    means = pairs.groupby("arm", sort=False).agg(carried=("carry","mean"), reloaded=("reset","mean"))
    means = means.join(paired_stats(pairs, ["arm"]).set_index("arm")).reset_index()
    print(overall.to_string(index=False))
    print(means.to_string(index=False))
    for name, values in dict(windows=table, fixed_starts=pd.concat(fixed, ignore_index=True),
                             display_points=pd.concat(points, ignore_index=True),
                             matched_290=pairs, matched_290_summary=means, by_seed=by_seed,
                             summary=overall, paired=paired, paired_summary=paired_stats(paired, ["control"]),
                             sources=prov,round_pairs=per_round,round_directions=per_condition,
                             raw_baselines=descriptive).items():
        atomic_csv(out / f"{name}.csv", values)
    atomic_json(out / "audit.json", dict(extra=extra, windows=len(table), matched=len(pairs),
                main=int((table["mode"] == "main").sum()), tests=len(fixed)*64,
                raw_episodes=len(descriptive),round_pairs=len(per_round),
                script_sha256=sha(ROOT / "analyze_step5_short.py"),source_sha256=sha(out / "sources.csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra", action="store_true", help="Include all five seeds of fresh-model controls")
    main(p.parse_args().extra)
