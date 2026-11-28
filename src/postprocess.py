"""Post-traitement et métriques de recouvrement pour les fenêtres candidates."""
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Interval = Tuple[int, int]


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Merge overlapping or touching half-open character intervals."""
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def overlap_coefficient(left: Interval, right: Interval) -> float:
    """Intersection divided by the length of the shorter interval."""
    intersection = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    denominator = min(left[1] - left[0], right[1] - right[0])
    return intersection / denominator if denominator > 0 else 0.0


def suppress_overlapping_windows(
    candidates: Sequence[Dict[str, Any]],
    overlap_threshold: Optional[float],
) -> List[Dict[str, Any]]:
    """Greedy score-ordered suppression of duplicate overlapping candidates.

    Set overlap_threshold to None to keep every candidate. Otherwise, suppress
    a lower-scoring candidate when it overlaps at least this fraction of the
    shorter candidate's character interval with a candidate already kept.
    """
    ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
    if overlap_threshold is None:
        return list(ordered)
    if not 0 <= overlap_threshold <= 1:
        raise ValueError("overlap_threshold doit être dans [0, 1] ou None.")
    kept = []
    for candidate in ordered:
        interval = (candidate["char_start"], candidate["char_end"])
        duplicate = any(
            overlap_coefficient(interval, (selected["char_start"], selected["char_end"]))
            >= overlap_threshold
            for selected in kept
        )
        if not duplicate:
            kept.append(candidate)
    return kept


def intersection_length(left: Sequence[Interval], right: Sequence[Interval]) -> int:
    """Intersection size for two sorted, merged interval lists."""
    i = j = total = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            total += end - start
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total
