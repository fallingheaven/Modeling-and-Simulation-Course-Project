"""MountainCar text interface and action parser used by LORO.

The strings and parser below reproduce the authors' implementation in
env/classic_control/mountaincar_translator.py and
env/translation_agent.py: MountainCarAgent.extract_action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

LLM_ACTION_NAMES = {
    1: "accelerate to the left",
    2: "do not accelerate",
    3: "accelerate to the right",
}


def translate_observation(state: Sequence[float]) -> str:
    """Translate a two-dimensional MountainCar observation exactly as LORO."""
    car_position, car_velocity = state
    car_direction = "right" if car_velocity > 0 else "left"
    return (
        f"The car is positioned at {car_position:.3f}, with a velocity of "
        f"{abs(car_velocity):.3f} towards the {car_direction}."
    )


def get_system_prompt(max_episode_len: int = 200) -> str:
    """Build the MountainCar system prompt from the paper/source."""
    return (
        "You are an expert-level game player. "
        "In the Mountain Car game, you control a car placed stochastically at "
        "the bottom of a sinusoidal valley. "
        "The only possible actions are the accelerations that can be applied "
        "to the car in either direction. "
        "The goal of the game is to strategically accelerate the car to reach "
        "the goal state on top of the right hill as quickly as possible. "
        "The episode ends if either the car reaches the goal position on top "
        f"of the right hill or the length of the episode is {max_episode_len}. "
        "The goal is to reach the flag placed on top of the right hill as "
        "quickly as possible. "
        "Type '1' to accelerate to the left, '2' to not accelerate, or '3' to "
        "accelerate to the right. Ensure you only provide the action number "
        "from the valid action list, i.e., [1, 2, 3]."
    )


def build_user_prompt(state: Sequence[float]) -> str:
    """Official chain-of-thought user message."""
    return f"{translate_observation(state)}\nThink step by step."


def parse_llm_action(response: str) -> int:
    """Return a Gymnasium action (0, 1, or 2) like the official parser.

    The original parser takes the last decimal digit in the complete model
    response. If that digit is valid, directional words are ignored. If it is
    absent or outside 1..3, the parser checks the first case-insensitive
    occurrence of "left" and then "right". The final fallback is action 2
    (do not accelerate), converted to Gymnasium action 1.
    """
    digits = [char for char in response if char.isdigit()]
    action_1_based = -1
    if len(digits) == 0 or digits[-1] not in ("1", "2", "3"):
        if "left" in response.lower():
            action_1_based = 1
        elif "right" in response.lower():
            action_1_based = 3
    elif digits[-1] in ("1", "2", "3"):
        action_1_based = int(digits[-1])

    if action_1_based not in (1, 2, 3):
        action_1_based = 2
    return action_1_based - 1


@dataclass(frozen=True)
class MountainCarTask:
    """Small task descriptor used by the model-free training code."""

    max_episode_len: int = 200

    @property
    def system_prompt(self) -> str:
        return get_system_prompt(self.max_episode_len)

    def format_observation(self, state: Sequence[float]) -> str:
        return translate_observation(state)

    def get_action(self, response: str) -> int:
        return parse_llm_action(response)


def is_left_direction(velocity: float) -> bool:
    """Keep the exact original condition; zero velocity is reported as left."""
    return not np.asarray(velocity) > 0
