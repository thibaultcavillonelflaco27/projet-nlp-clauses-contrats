"""Construction d'exemples multi-étiquettes à partir des fenêtres CUAD."""
from typing import Any, Dict, List, Mapping, Sequence, Tuple


def labels_for_windows(
    windows: Sequence[Mapping[str, Any]],
    answer_spans_by_category: Mapping[str, Sequence[Tuple[int, int]]],
) -> List[List[str]]:
    """Label a window when it overlaps any CUAD answer span for a category.

    Character intervals are end-exclusive. Partial overlaps count as positive:
    a window is a candidate containing evidence for the category, not a claim
    that it reproduces the full gold boundary.
    """
    labels = []
    for window in windows:
        window_start = window["char_start"]
        window_end = window["char_end"]
        window_labels = []
        for category, spans in answer_spans_by_category.items():
            if any(
                window_start < answer_end and window_end > answer_start
                for answer_start, answer_end in spans
                if answer_end > answer_start
            ):
                window_labels.append(category)
        labels.append(sorted(window_labels))
    return labels
