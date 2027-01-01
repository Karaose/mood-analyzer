from __future__ import annotations

from .base import MOOD_LABELS, MoodStrategy, SectionMoodResult
from .essentia_strategy import EssentiaMoodStrategy, classify_essentia
from .librosa_strategy import LibrosaMoodStrategy, classify_librosa

STRATEGIES: dict[str, MoodStrategy] = {
    strategy.name: strategy
    for strategy in (
        EssentiaMoodStrategy(),
        LibrosaMoodStrategy(),
    )
}

STRATEGY_NAMES: tuple[str, ...] = tuple(STRATEGIES.keys())

def get_strategy(name: str) -> MoodStrategy:
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown mood strategy: {name!r}") from exc


__all__ = [
    "EssentiaMoodStrategy",
    "LibrosaMoodStrategy",
    "MOOD_LABELS",
    "MoodStrategy",
    "STRATEGIES",
    "STRATEGY_NAMES",
    "SectionMoodResult",
    "classify_essentia",
    "classify_librosa",
    "get_strategy",
]
