"""Verify the paired GPU runs and score trained policies from the same 64 starts."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from compare_pretrain_repeats import fixed_start_results
from train import load_pretrained_ddqn

PRIOR = ROOT / "results/author_7b_3000_shared_5990_cuda_torch221"
OFFLINE = ROOT / "results/retrained_7b_3000_author_pretrain_torch221"

def read(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))

def scores(directory):
    state = read(directory, "progress.json")
    assert (state["status"], state["completed_rounds"], state["training_steps"]) == ("complete", 5, 5990000)
    frame = pd.read_csv(directory / "online_scores.csv")
    assert np.array_equal(frame["round"], np.repeat(np.arange(1, 6), 5990))
    assert np.array_equal(frame.block, np.tile(np.arange(1, 5991), 5))
    values = frame.reward.to_numpy().reshape(5, 5990)
    assert np.all((-200 <= values) & (values <= -1))
    return values

def main():
    this = read(OUT, "progress.json")
    last = read(PRIOR, "progress.json")
    assert {k:v for k,v in this["config"].items() if k!="output_dir"} == {k:v for k,v in last["config"].items() if k!="output_dir"}
    assert {k:v for k,v in this["fingerprint"].items() if k!="pretrained_model"} == {k:v for k,v in last["fingerprint"].items() if k!="pretrained_model"}
    pre = read(OFFLINE / "models", "metadata.json")
    fp = this["fingerprint"]["pretrained_model"]
    assert hashlib.sha256(Path(fp["path"]).read_bytes()).hexdigest() == fp["sha256"] == pre["model_sha256"]
    assert read(OUT, "runtime.json")["model_grad_step_at_entry"] == pre["grad_step"] == 3000
    local, released = scores(OUT), scores(PRIOR)
    with (ROOT / "data/cache_MountainCar_Neps_10.pkl").open("rb") as f:
        cache = pickle.load(f)
    reference = np.array([cache[f"pretrain_7b_3000_{i}"] for i in range(5)])
    assert reference.shape == (5,5990)
    from dataset_utils import load_mdp_dataset, episode_returns
    prefix = episode_returns(load_mdp_dataset(this["config"]["data_path"]))[:10]
    assert prefix == [-200.0] * 10
    rows = []
    labels = ["retrained", "published_weights", "published_cache"]
    arrays = [local, released, reference]
    for label, array in zip(labels, arrays):
        for i, seq in enumerate(array,1):
            rows.append(dict(source=label, round=i, figure2_sum=sum(prefix)+sum(seq[:290]),
                             full_mean=seq.mean(), above_minus200=int(sum(seq>-200)), last100=seq[-100:].mean()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "paired_per_round.csv", index=False)
    fig_scores = table.pivot(index="round", columns="source", values="figure2_sum")[labels]
    for label, directory in zip(labels[:2], [OUT, PRIOR]):
        recorded = pd.read_csv(directory / "figure2_summary.csv").set_index("source").mean_cumulative_return
        assert np.isclose(fig_scores[label].mean(), recorded["Local training"])
        assert np.isclose(fig_scores["published_cache"].mean(), recorded["Author cache"])

    previous_diag = read(PRIOR,"round2_policy_diagnostic.json")["checkpoints"]
    fixed_rows = []
    for name in ["round_01_block_5990","round_02_block_290","round_02_block_5990","round_05_block_5990"]:
        model=load_pretrained_ddqn(OUT/"models"/(name+".d3"),"cuda:0")
        samples=fixed_start_results(model,name)
        fx=previous_diag[name]["fixed_starts"]
        assert fx["trials"]==len(samples)==64
        fixed_rows.append(dict(checkpoint=name,trials=64,local_success=int(samples.success.sum()),
                               published_weight_success=fx["success"],local_mean_return=samples.reward.mean(),
                               published_weight_mean_return=fx["mean_return"]))
    fixed=pd.DataFrame(fixed_rows)
    fixed.to_csv(OUT/"paired_fixed_starts.csv",index=False)
    colors = ["#0b6378","#c65b2d","#696279"]
    fig, axes = plt.subplots(1,5,figsize=(12.8,3.55),sharey=True)
    for i, ax in enumerate(axes):
        ax.axvspan(1,290,color="#e9edf1")
        for title, series, color in zip(["Fresh pretraining","Published weights (local GPU)","Published cache"],arrays,colors):
            ax.plot(np.arange(1,5991),pd.Series(series[i]).rolling(50,min_periods=1).mean(),color=color,lw=1.15,label=title)
        ax.set(title=f"Round {i+1}", xlim=(1,5990), ylim=(-205,-77),xticks=[1,3000,5990])
        ax.tick_params(labelsize=8)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Evaluation return (50-block mean)")
    fig.supxlabel("Online training block within each round",size=10,y=.07)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",frameon=False)
    fig.subplots_adjust(left=.08,right=.99,top=.75,bottom=.22,wspace=.12)
    fig.savefig(OUT/"paired_five_rounds.png",dpi=160)
    plt.close(fig)
    print(fig_scores.to_string())
    print(fig_scores.mean().to_string())
    print(fixed.to_string(index=False))
    print(table.to_string(index=False))

if __name__=="__main__":
    main()
