"""Optional stage 1: collect a 30-episode MountainCar dataset with Qwen 2.5.

This mirrors models/llm_main.py from the authors' released repository. It
requires the optional requirements in requirements-llm.txt and enough GPU
memory to load Qwen2.5-7B-Instruct in 8-bit mode.
"""

from __future__ import annotations

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np

from mountaincar_core import get_system_prompt, parse_llm_action, translate_observation


def load_model(model_name: str, device: str):
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import AutoModelForCausalLMWithValueHead

    lora_config = LoraConfig(
        target_modules=[
            "q_proj",
            "up_proj",
            "o_proj",
            "k_proj",
            "down_proj",
            "gate_proj",
            "v_proj",
        ],
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        pretrained_model_name_or_path=model_name,
        peft_config=lora_config,
        load_in_8bit=True,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    model.pretrained_model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def query_model(model, tokenizer, messages: list[dict[str, str]]) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        inputs=inputs.input_ids,
        max_new_tokens=2000,
        do_sample=True,
        top_p=0.6,
        top_k=0,
        temperature=0.9,
    )
    output_text = tokenizer.batch_decode(
        output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    # Kept from the authors' Agent.llm implementation.
    return output_text.split("[/INST]")[-1].strip()


def collect(args: argparse.Namespace) -> None:
    import d3rlpy

    d3rlpy.seed(args.seed)
    np.random.seed(args.seed)
    model, tokenizer = load_model(args.model_name, args.device)
    env = gym.make(args.env_id)
    env.reset(seed=args.seed)

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminals: list[int] = []

    for episode in range(args.episodes):
        observation, _ = env.reset()
        done = False
        step = 0
        while not done:
            messages = [
                {
                    "role": "system",
                    "content": get_system_prompt(args.max_episode_len),
                },
                {
                    "role": "user",
                    "content": (
                        f"{translate_observation(observation)}\n"
                        "Think step by step."
                    ),
                },
            ]
            response = query_model(model, tokenizer, messages)
            action = parse_llm_action(response)

            observation, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            step += 1
            if step >= args.max_episode_len:
                done = True

            # The published collection loop appends the post-step observation.
            # This is retained so regenerated data follow the released code.
            observations.append(np.asarray(observation, dtype=np.float32))
            actions.append(action)
            rewards.append(float(reward))
            terminals.append(int(done))
            print(
                f"episode={episode + 1:02d} step={step:03d} "
                f"action={action} reward={reward:+.1f}"
            )

    dataset = d3rlpy.dataset.MDPDataset(
        observations=np.asarray(observations),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminals=np.asarray(terminals),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    path = output_dir / (
        f"MountainCar_{args.model_name.split('/')[-1]}_"
        f"Neps_{args.episodes}_{timestamp}.pkl"
    )
    with path.open("wb") as stream:
        pickle.dump(dataset, stream)
    print(f"Saved {len(observations)} transitions to {path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--env-id", default="MountainCar-v0")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-episode-len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="data/regenerated")
    return parser.parse_args()


if __name__ == "__main__":
    collect(parse_args())
