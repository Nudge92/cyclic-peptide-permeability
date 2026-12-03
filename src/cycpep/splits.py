"""Deterministic splits.

Three split families, kept separate on purpose because they answer different
questions and give very different numbers on this dataset:

``random_group``   70/15/15 over groups. Optimistic: homologous series straddle
                   the folds. Reported as the upper bound, never as the headline.
``cluster``        70/15/15 over Taylor-Butina clusters, so a whole chemical
                   series lands on one side.
``publication``    leave-one-source-out. A structure measured in several papers is
                   removed from train when any of its papers is held out, so a
                   cross-published molecule cannot leak.

Everything is a pure function of (keys, seed, proportions): no RNG state is
shared between calls, and no split depends on row order in the cohort file.
"""
from __future__ import annotations

import numpy as np


def _assign_groups(
    group_ids: np.ndarray, proportions: tuple[float, float, float], seed: int
) -> np.ndarray:
    """Greedy size-aware assignment of whole groups to train/val/test.

    Groups are shuffled with a seeded Generator, then placed into whichever split
    is furthest below its quota. Greedy placement (rather than cumulative-sum
    cutting) keeps the realised proportions close to target even when a few groups
    are very large, which is the case here.
    """
    uniq, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    total = counts.sum()
    quota = np.array(proportions, dtype=float) * total
    filled = np.zeros(3, dtype=float)
    group_split = np.empty(len(uniq), dtype=np.int64)
    # place large groups first so they cannot overshoot a small split at the end
    order = order[np.argsort(-counts[order], kind="stable")]
    for g in order:
        deficit = quota - filled
        choice = int(np.argmax(deficit))
        group_split[g] = choice
        filled[choice] += counts[g]
    return group_split[inverse]


def random_group_split(
    group_ids: np.ndarray,
    proportions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> np.ndarray:
    """0 = train, 1 = val, 2 = test, assigned whole-group."""
    return _assign_groups(np.asarray(group_ids), proportions, seed)


def cluster_split(
    cluster_labels: np.ndarray,
    proportions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> np.ndarray:
    return _assign_groups(np.asarray(cluster_labels), proportions, seed)


def publication_holdout(
    source_sets: list[set[str]], held_out: str
) -> np.ndarray:
    """0 = train, 2 = test, -1 = excluded.

    A structure goes to test if ``held_out`` is among its sources. It goes to
    train only if ``held_out`` is absent from all of its sources. Nothing is both.
    """
    out = np.full(len(source_sets), -1, dtype=np.int64)
    for i, srcs in enumerate(source_sets):
        out[i] = 2 if held_out in srcs else 0
    return out


def realised_proportions(split: np.ndarray) -> dict[str, float]:
    n = len(split)
    return {
        "train": float((split == 0).sum() / n),
        "val": float((split == 1).sum() / n),
        "test": float((split == 2).sum() / n),
    }


def check_disjoint(split: np.ndarray, group_ids: np.ndarray) -> None:
    """Raise if any group appears in more than one split."""
    import collections

    seen: dict = collections.defaultdict(set)
    for s, g in zip(split, np.asarray(group_ids)):
        if s < 0:
            continue
        seen[g].add(int(s))
    bad = {g: sorted(v) for g, v in seen.items() if len(v) > 1}
    if bad:
        sample = list(bad.items())[:5]
        raise AssertionError(
            f"{len(bad)} group(s) straddle splits, e.g. {sample}"
        )
