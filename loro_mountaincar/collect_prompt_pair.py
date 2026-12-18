"""Collect paired 8-bit Qwen prompts locally. Completed decoder calls are reused."""
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompt_pair import (ARMS, CACHE, DATA, GENERATION, HINT, HORIZON, PROMPTS, ROOT,
                         SEED, WEIGHTS, WIDTH, digest, ensure, load_group, original_starts,
                         pack, parse, prompt, read, reset, save, save_arrays, table, validate)


MANIFEST = DATA / "protocol.json"
SIZES = (3945441440, 3864726352, 3864726424, 3556377672)
SHAS = ("a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
        "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
        "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
        "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd")


def verify_weights():
    files = {f["Path"]: f for f in read(WEIGHTS / "manifest.json")}
    for i, (size, sha) in enumerate(zip(SIZES, SHAS), 1):
        obj = files[f"model-{i:05d}-of-00004.safetensors"]
        ensure((obj["Size"], obj["Sha256"]) == (size, sha), "wrong model release")
    for name, f in files.items():
        p = WEIGHTS / name
        ensure(p.stat().st_size == f["Size"] and digest(p) == f["Sha256"], f"hash mismatch: {name}")
    return files


def get_tokenizer():
    tok = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True, padding_side="left",
                                        trust_remote_code=False)
    tok.add_special_tokens({"pad_token": "<pad>"})
    ensure(len(tok) == 151666, "tokenizer size")
    return tok


def get_model(tok):
    flags = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        quantization_config=flags, device_map={"": 0}, torch_dtype=torch.float16,
        attn_implementation="sdpa")
    model.resize_token_embeddings(len(tok), mean_resizing=False)
    model.eval()
    ensure(model.is_loaded_in_8bit and str(model.device) == "cuda:0" and
           all(t.device.type == "cuda" for t in model.parameters()), "expected 8-bit CUDA inference")
    ensure(model.generation_config.repetition_penalty == 1.05 and
           model.generation_config.eos_token_id == [151645, 151643], "model generation defaults")
    return model


def protocol(files):
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "transformers", "accelerate", "safetensors", "tokenizers",
                 "bitsandbytes", "huggingface-hub", "numpy", "gymnasium")}
    ensure(versions["torch"] == "2.5.1+cu121" and versions["gymnasium"] == "0.29.1" and
           versions["numpy"] == "2.2.6", "incorrect project environment")
    authors = ROOT / ".runs/author_repo_audit"
    return dict(model="Qwen/Qwen2.5-7B-Instruct", weights=files, versions=versions,
                device=torch.cuda.get_device_name(0), quantization="bitsandbytes int8, threshold 6.0",
                compute="float16", attention="sdpa", training=False, repeat_penalty=1.05,
                prompts=PROMPTS, hint=HINT, example_user=prompt("A", original_starts()[0])[1]["content"],
                batch_size=WIDTH, groups=3, group_zero="pretraining", others="held out",
                seed=SEED, max_steps=HORIZON, generation=GENERATION,
                rng="reset torch CPU and CUDA to 42069 + group * 200 + step - 1 per arm",
                parser="last decimal in decoded prompt + completion, invalid means coast",
                source={p: digest(ROOT / p) for p in ("prompt_pair.py", "collect_prompt_pair.py", "mountaincar_core.py")},
                reference={p: digest(authors / p) for p in ("mountaincar_translator.py", "translation_agent.py",
                                                           "llamagym_agent.py", "llm_main.py")})


def encode(tok, arm, observations):
    prompts = [tok.apply_chat_template(prompt(arm, obs), tokenize=False, add_generation_prompt=True)
               for obs in observations]
    return tok(prompts, return_tensors="pt", padding=True, add_special_tokens=True)


@torch.inference_mode()
def decode(model, tokens, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    batch = tokens.to("cuda:0")
    torch.cuda.synchronize()
    start = time.perf_counter()
    response = model.generate(**batch, **GENERATION, use_cache=True)
    ans = response[:, batch["input_ids"].shape[1]:].cpu().numpy().astype(np.int32)
    return ans, time.perf_counter() - start


def cached_call(arm, group, step, episodes, observations, tok, models, verify):
    file = CACHE / "calls" / f"{arm}{group}" / f"{step:03}.npz"
    enc = encode(tok, arm, observations)
    ids = enc["input_ids"].numpy().copy().astype(np.int32)
    valid = enc["attention_mask"].numpy().sum(axis=1)
    seed = SEED + group * HORIZON + step - 1
    signature = digest(MANIFEST)
    if file.exists():
        with np.load(file, allow_pickle=False) as packfile:
            np.testing.assert_array_equal(packfile["ids"], ids)
            np.testing.assert_array_equal(packfile["episodes"], episodes)
            ensure(packfile["protocol"].item() == signature and packfile["seed"].item() == seed,
                   "decoder cache belongs to different protocol")
            answers, elapsed = packfile["answers"], float(packfile["seconds"])
    else:
        ensure(not verify, f"missing generated batch {file}")
        if not models:
            models.append(get_model(tok))
        answers, elapsed = decode(models[0], enc, seed)
        save_arrays(file, ids=ids, episodes=episodes, protocol=signature, seed=seed,
                    answers=answers, seconds=elapsed)
    ensure(len(answers) == len(ids) and 0 < answers.shape[1] <= 2000, "invalid generated shape")
    full = tok.batch_decode(np.concatenate((ids, answers), axis=1), skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)
    text = tok.batch_decode(answers, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    out = []
    for j, (seq, decoded, completion) in enumerate(zip(answers, full, text)):
        action, fallback, bad_digit, no_digit = parse(decoded, completion)
        eos = np.flatnonzero((seq == 151645) | (seq == 151643))
        ntok = int(eos[0]+1) if len(eos) else len(seq)
        out.append(dict(action=action, seed=seed, fallback=int(fallback), invalid_last_digit=int(bad_digit),
                        no_digit=int(no_digit), hit_cap=int(not len(eos)), prompt_tokens=int(valid[j]),
                        generated_tokens=ntok, output_sha256=hashlib.sha256(seq[:ntok].tobytes()).hexdigest()))
    return out, elapsed, digest(file)


def finalize(arm, group, records, calls, verify):
    name = f"{arm}{group}"
    records.sort(key=lambda r: (r["episode"], r["step"]))
    arrays = pack(records)
    lengths = validate(arrays, range(group * WIDTH + 1, (group+1)*WIDTH + 1))
    meta = DATA / f"{name}.json"
    path = DATA / f"{name}.npz"
    steps = DATA / f"{name}_steps.csv"
    timing = DATA / f"{name}_calls.csv"
    if meta.exists() or verify:
        old = load_group(arm, group)
        for key, array in arrays.items():
            np.testing.assert_array_equal(old[key], array)
        audit = read(meta)
        ensure(digest(steps) == audit["steps_sha256"] and digest(timing) == audit["calls_sha256"],
               "collection table changed")
        from prompt_pair import rows
        for p, rs in ((steps, records), (timing, calls)):
            ensure(rows(p) == [{k: str(v) for k, v in r.items()} for r in rs], f"inconsistent {p.name}")
        return
    save_arrays(path, **arrays)
    table(steps, records)
    table(timing, calls)
    save(meta, dict(arm=arm, group=group, protocol=digest(MANIFEST), lengths=lengths,
                    successes=int(arrays["terminated"].sum()), actions=np.bincount(arrays["actions"], minlength=3).tolist(),
                    data_sha256=digest(path), steps_sha256=digest(steps), calls_sha256=digest(timing)))
    print("complete", name, lengths, "goals", int(arrays["terminated"].sum()), flush=True)


def collect(group, tok, models, verify, limit):
    envs, states = {}, {}
    records, calls = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    starts = original_starts()
    try:
        for arm in ARMS:
            states[arm] = {}
            for ep in range(group*WIDTH+1, (group+1)*WIDTH+1):
                env, obs = reset(ep)
                envs[arm, ep] = env
                np.testing.assert_array_equal(obs, starts[ep-1])
                states[arm][ep] = obs
        for step in range(1, HORIZON+1):
            if step > limit and any(states.values()):
                return False
            for arm in (ARMS if step % 2 else ARMS[::-1]):
                eps = list(states[arm])
                if not eps:
                    continue
                obs = list(states[arm].values())
                predictions, sec, sha = cached_call(arm, group, step, eps, obs, tok, models, verify)
                calls[arm].append(dict(step=step, seconds=sec, count=len(eps), sha256=sha))
                for ep, s, pred in zip(eps, obs, predictions):
                    ns, r, done, trunc, _ = envs[arm, ep].step(pred["action"])
                    records[arm].append(dict(arm=arm, episode=ep, step=step, x=float(s[0]), v=float(s[1]),
                                             x_next=float(ns[0]), v_next=float(ns[1]), reward=float(r),
                                             terminated=int(done), truncated=int(trunc), **pred))
                    if done or trunc:
                        del states[arm][ep]
                    else:
                        states[arm][ep] = ns
            if not verify:
                stat = {a: dict(rows=len(records[a]), counts=np.bincount([r["action"] for r in records[a]],
                               minlength=3).tolist(), seconds=round(sum(r["seconds"] for r in calls[a]), 1),
                               goals=sum(r["terminated"] for r in records[a]),
                               tokens=sum(r["generated_tokens"] for r in records[a])) for a in ARMS}
                save(CACHE / "progress.json", dict(group=group, step=step, arms=stat))
                if step <= 2 or step % 10 == 0:
                    print(f"group={group} step={step}", json.dumps(stat), flush=True)
            if not any(states.values()):
                break
        ensure(not any(states.values()), "unfinished environment at limit")
        for arm in ARMS:
            finalize(arm, group, records[arm], calls[arm], verify)
        return True
    finally:
        for env in envs.values():
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, default=3, choices=(1,2,3))
    parser.add_argument("--steps", type=int, default=200, choices=range(1,201), metavar="1..200")
    parser.add_argument("--verify", action="store_true", help="decode all saved token IDs and audit rollouts only")
    args = parser.parse_args()
    p = protocol(verify_weights())
    if MANIFEST.exists() or args.verify:
        ensure(read(MANIFEST) == p, "collection inputs changed")
    else:
        save(MANIFEST, p)
    tok, models = get_tokenizer(), []
    for group in range(args.through):
        if not collect(group, tok, models, args.verify, args.steps):
            break
    print("Verified" if args.verify else "Saved", "paired batches", flush=True)


if __name__ == "__main__":
    main()
