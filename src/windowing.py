"""Découpage de contextes contractuels en fenêtres à offsets conservés."""
from typing import Any, Dict, List


def make_token_windows(
    text: str,
    tokenizer: Any,
    window_tokens: int = 400,
    overlap_tokens: int = 200,
) -> List[Dict[str, Any]]:
    """Return overlapping tokenizer-aligned windows with original character offsets.

    Offsets use Python string character indices and end-exclusive intervals.
    The tokenizer must be a Hugging Face fast tokenizer so original offsets are
    available. `overlap_tokens` is the number of shared tokens between windows.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Un tokenizer rapide est requis pour récupérer les offsets.")
    if window_tokens <= 0:
        raise ValueError("window_tokens doit être strictement positif.")
    if overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("overlap_tokens doit être compris entre 0 et window_tokens-1.")

    encoding = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    if not offsets:
        return []

    step = window_tokens - overlap_tokens
    windows = []
    for token_start in range(0, len(offsets), step):
        token_end = min(token_start + window_tokens, len(offsets))
        char_start = 0 if token_start == 0 else offsets[token_start - 1][1]
        char_end = len(text) if token_end == len(offsets) else offsets[token_end][0]
        windows.append(
            {
                "token_start": token_start,
                "token_end": token_end,
                "char_start": char_start,
                "char_end": char_end,
                "text": text[char_start:char_end],
            }
        )
        if token_end == len(offsets):
            break

    return windows


def answer_fully_covered(answer_start: int, answer_end: int, windows: List[Dict[str, Any]]) -> bool:
    """Whether one window fully contains the end-exclusive answer interval."""
    if answer_end < answer_start:
        raise ValueError("answer_end doit être supérieur ou égal à answer_start.")
    return any(
        window["char_start"] <= answer_start and window["char_end"] >= answer_end
        for window in windows
    )
