"""Seeded, single-item recommendation simulator for the model in 01_problem_model.md."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from random import Random
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Item:
    item_id: str
    category: str
    quality: float
    title: str


@dataclass(frozen=True, slots=True)
class User:
    user_id: str
    interests: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class State:
    """Immutable observation; category vectors follow the dataset category order."""

    interests: tuple[float, ...]
    fatigue: tuple[float, ...]
    exposed_items: frozenset[str]
    step: int


def _in_unit_interval(value: float) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


class RecommendationEnv:
    """A session in a fixed catalog with a binary click reward and category fatigue."""

    def __init__(
        self,
        categories: Sequence[str],
        items: Iterable[Item],
        users: Iterable[User],
        *,
        horizon: int = 20,
    ) -> None:
        if isinstance(categories, str):
            raise ValueError("categories must be a sequence of category names")
        self.categories = tuple(categories)
        if not self.categories or any(
            not isinstance(name, str) or not name.strip() for name in self.categories
        ):
            raise ValueError("categories must contain nonempty names")
        self._category_index = {name: index for index, name in enumerate(self.categories)}
        if len(self._category_index) != len(self.categories):
            raise ValueError("category names must be unique")

        catalog = {}
        for item in items:
            if not isinstance(item.item_id, str) or not item.item_id.strip():
                raise ValueError("item IDs must be nonempty strings")
            if item.item_id in catalog:
                raise ValueError(f"duplicate item ID: {item.item_id!r}")
            if not isinstance(item.category, str) or item.category not in self._category_index:
                raise ValueError(f"unknown category for item {item.item_id!r}: {item.category!r}")
            if not _in_unit_interval(item.quality):
                raise ValueError(f"quality for item {item.item_id!r} must be in [0, 1]")
            if not isinstance(item.title, str) or not item.title.strip():
                raise ValueError(f"title for item {item.item_id!r} must be a nonempty string")
            catalog[item.item_id] = item
        if type(horizon) is not int or not 1 <= horizon <= len(catalog):
            raise ValueError("horizon must be a positive integer no larger than the catalog")

        profiles = {}
        for user in users:
            if not isinstance(user.user_id, str) or not user.user_id.strip():
                raise ValueError("user IDs must be nonempty strings")
            if user.user_id in profiles:
                raise ValueError(f"duplicate user ID: {user.user_id!r}")
            interests = tuple(user.interests)
            if len(interests) != len(self.categories) or not all(
                _in_unit_interval(value) for value in interests
            ):
                raise ValueError(f"user {user.user_id!r} needs one interest in [0, 1] per category")
            profiles[user.user_id] = User(user.user_id, interests)
        if not profiles:
            raise ValueError("at least one user is required")

        self.items: Mapping[str, Item] = MappingProxyType(catalog)
        self.users: Mapping[str, User] = MappingProxyType(profiles)
        self.item_ids = tuple(sorted(catalog))
        self.horizon = horizon
        self._rng = Random(0)
        self._state: State | None = None

    @classmethod
    def from_json(cls, path: str | PathLike[str], *, horizon: int = 20) -> RecommendationEnv:
        """Load the catalog and profiles; dataset metadata is optional."""
        with Path(path).open(encoding="utf-8") as source:
            data = json.load(source)
        items = [
            Item(row["item_id"], row["category"], row["quality"], row["title"])
            for row in data["items"]
        ]
        users = [User(row["user_id"], tuple(row["interests"])) for row in data["users"]]
        return cls(data["categories"], items, users, horizon=horizon)

    @property
    def state(self) -> State:
        if self._state is None:
            raise RuntimeError("call reset before using the environment")
        return self._state

    def reset(self, user_id: str, seed: int) -> State:
        """Start a new session and reset the random stream used for clicks."""
        if not isinstance(user_id, str) or user_id not in self.users:
            raise ValueError(f"unknown user ID: {user_id!r}")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        state = State(self.users[user_id].interests, (0.0,) * len(self.categories), frozenset(), 0)
        self._rng.seed(seed)
        self._state = state
        return state

    def available_items(self) -> tuple[str, ...]:
        """Return sorted IDs of legal actions, or no actions at a terminal state."""
        state = self.state
        if state.step == self.horizon:
            return ()
        return tuple(item_id for item_id in self.item_ids if item_id not in state.exposed_items)

    def _require_available_item(self, state: State, item_id: str) -> Item:
        if state.step == self.horizon:
            raise RuntimeError("session has ended; call reset to start another one")
        if not isinstance(item_id, str) or item_id not in self.items:
            raise ValueError(f"unknown item ID: {item_id!r}")
        if item_id in state.exposed_items:
            raise ValueError(f"item was already exposed in this session: {item_id!r}")
        return self.items[item_id]

    def _click_probability(self, state: State, item: Item) -> float:
        category = self._category_index[item.category]
        probability = (
            0.65 * state.interests[category]
            + 0.35 * item.quality
            - 0.60 * state.fatigue[category]
        )
        return min(0.98, max(0.02, probability))

    def click_probability(self, item_id: str) -> float:
        """Read the click probability for a candidate without advancing the session."""
        state = self.state
        item = self._require_available_item(state, item_id)
        return self._click_probability(state, item)

    def step(self, item_id: str) -> tuple[State, int, bool]:
        """Expose one item and return the next state, click reward, and terminal flag."""
        state = self.state
        item = self._require_available_item(state, item_id)
        reward = int(self._rng.random() < self._click_probability(state, item))
        selected = self._category_index[item.category]
        fatigue = tuple(
            min(1.0, 0.8 * value + (0.3 if index == selected else 0.0))
            for index, value in enumerate(state.fatigue)
        )
        next_state = State(state.interests, fatigue, state.exposed_items | {item_id}, state.step + 1)
        self._state = next_state
        return next_state, reward, next_state.step == self.horizon

    def relevance(self) -> dict[str, float]:
        """Return the current candidate click probabilities for ranking evaluation."""
        state = self.state
        return {
            item_id: self._click_probability(state, self.items[item_id])
            for item_id in self.available_items()
        }

    def rank(self, scores: Mapping[str, float], k: int) -> tuple[str, ...]:
        """Rank candidates by descending policy score, then ascending item ID."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        candidates = self.available_items()
        if k == 0:
            return ()
        for item_id in candidates:
            if item_id not in scores or not math.isfinite(scores[item_id]):
                raise ValueError(f"a finite policy score is required for item {item_id!r}")
        return tuple(sorted(candidates, key=lambda item_id: (-scores[item_id], item_id))[:k])
