"""Paired test of the post-dataset seed reset under Torch 2.2.1."""
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import reproduce_long_horizon as runner
from experiment_state import atomic_json
from verify_long_horizon_resume import assert_nested_equal
from importlib.metadata import version

OUT = Path(__file__).resolve().parent
OLD = ROOT / "results/retrained_7b_3000_author_pretrain_torch221"
BASE = ROOT / "results/retrained_7b_3000_shared_5990_cuda_torch221"
N = 5990
FLOOR = 1000
MODEL = "MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl"
MARK = "        Qwen_7B_dataset_new = get_new_dataset(Qwen_7B_dataset, n_pretrain_eps)\n"
RESET = '        d3rlpy.seed(hyperparams["seed"])\n'

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pretrain(where, text, data):
    where.mkdir(exist_ok=True)
    (where/"models").mkdir()
    (where/"data").mkdir()
    shutil.copyfile(data,where/"data"/data.name)
    script = where/"pretrain_7b.py"
    script.write_text(text,encoding="utf-8")
    with (where/"pretrain.log").open("wb") as log:
        subprocess.run([sys.executable, "-u", str(script)],cwd=where,stdout=log,stderr=subprocess.STDOUT,check=True)
    return where/"models"/MODEL

def train():
    ref=read(OLD/"models/metadata.json")
    fp=read(BASE/"runtime.json")["fingerprint"]
    assert all(version(k)==v for k,v in fp["versions"].items())
    assert torch.cuda.get_device_name(0)==fp["gpu"] and torch.get_num_threads()==fp["torch_threads"]
    assert torch.backends.cudnn.version()==fp["cudnn"] and torch.version.cuda==fp["cuda_runtime"]
    assert digest(ROOT/"reproduce_long_horizon.py")==fp["runner"]
    data=next((OLD/"data").glob("*.pkl"))
    assert digest(data)==ref["data_sha256"]
    oldscript=OLD/"pretrain_7b.py"
    assert digest(oldscript)==ref["executed_source_sha256"]
    original=oldscript.read_text(encoding="utf-8")
    assert original.count(MARK)==1
    with tempfile.TemporaryDirectory(dir=ROOT/".runs") as tmp:
        replay=pickle.loads(pretrain(Path(tmp),original,data).read_bytes())
        baseline=pickle.loads((OLD/"models"/MODEL).read_bytes())
        for group in ("q_funcs","targ_q_funcs","optim"):
            assert_nested_equal(getattr(replay.impl.modules,group).state_dict(),getattr(baseline.impl.modules,group).state_dict())
        assert replay.grad_step==baseline.grad_step==3000
    modelpath=pretrain(OUT/"offline",original.replace(MARK,MARK+RESET),data)
    model=pickle.loads(modelpath.read_bytes())
    assert model.grad_step==3000 and model.impl.device=="cuda:0"
    delta=max((p-q).abs().max().item() for p,q in zip(model.impl.modules.q_funcs.parameters(),baseline.impl.modules.q_funcs.parameters()))
    meta=dict(config=ref["config"],model_sha256=digest(modelpath),data_sha256=digest(data),
              versions=fp["versions"],baseline_pretrain_exact_replay=True,change=RESET.strip(),max_online_network_param_delta=delta,
              baseline_pretraining_script=digest(oldscript),treatment_pretraining_script=digest(OUT/"offline/pretrain_7b.py"),
              early_stop=dict(minimum_observed_blocks=N,consecutive_returns_equal_to_minus_200=FLOOR,maximum_observed_blocks=2*N,
                              check="at existing checkpoint publications"))
    atomic_json(modelpath.parent/"metadata.json",meta)
    print(json.dumps(meta),flush=True)

class ObservedFloor(Exception):
    pass

def online(resume):
    directory=OUT/"online"
    write_csv=runner.atomic_csv
    write_json=runner.atomic_json
    floor=False
    def save_csv(path,frame):
        nonlocal floor
        write_csv(path,frame)
        if path.name=="online_scores.csv":
            floor=len(frame)>=N and bool((frame.reward.tail(FLOOR)==-200).all())
    def progress(path,record):
        if path.name=="progress.json" and record.get("status")=="running" and floor:
            write_json(path,dict(record,status="stopped_at_sustained_floor",observation_limit=2*N,stop_window=FLOOR))
            raise ObservedFloor()
        if path.name=="progress.json" and record.get("status")=="paused" and record["completed_blocks"]==2*N:
            record=dict(record,status="observation_window_complete",observation_limit=2*N)
        write_json(path,record)
    runner.atomic_csv=save_csv
    runner.atomic_json=progress
    try:
        runner.run(directory,resume,OUT/"offline/models"/MODEL,2,42069,3000,"author",N,"cuda")
    except ObservedFloor:
        print("Sustained floor observed at a saved checkpoint.",flush=True)
    finally:
        runner.atomic_csv=write_csv
        runner.atomic_json=write_json

if __name__=="__main__":
    resume="--resume" in sys.argv
    if not resume:
        train()
    online(resume)
