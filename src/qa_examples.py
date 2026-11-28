"""Préparation d'exemples question-réponse CUAD pour LegalBERT."""
from random import Random
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


def build_qa_examples(
    title: str,
    split: str,
    context: str,
    qas: Sequence[Mapping[str, Any]],
    windows: Sequence[Mapping[str, Any]],
    rng: Random,
) -> Tuple[List[Dict[str, Any]], int]:
    """Create answerable examples and one safe no-answer sample per QA.

    Each gold answer is assigned to one window that fully contains it, preferring
    the window with the largest minimum margin around the answer. Gold answers
    that no single window can contain are counted and skipped. For each QA,
    sample one window with no overlap with any gold answer as a negative example.
    Test examples should not be passed to this function for model selection.
    """
    examples: List[Dict[str, Any]] = []
    skipped_answers = 0

    for qa in qas:
        category = qa["id"].rsplit("__", 1)[-1]
        question = qa["question"]
        answers = qa.get("answers", [])
        spans = []

        for answer in answers:
            start = int(answer["answer_start"])
            end = start + len(answer["text"])
            if context[start:end] != answer["text"]:
                raise ValueError("L'offset CUAD ne correspond pas au texte de réponse.")
            spans.append((start, end, answer["text"]))

        for start, end, answer_text in spans:
            containing = [
                window for window in windows
                if window["char_start"] <= start and window["char_end"] >= end
            ]
            if not containing:
                skipped_answers += 1
                continue
            selected = max(
                containing,
                key=lambda window: min(
                    start - window["char_start"], window["char_end"] - end
                ),
            )
            local_start = start - selected["char_start"]
            if selected["text"][local_start:local_start + len(answer_text)] != answer_text:
                raise ValueError("L'offset local de réponse ne correspond pas au texte.")
            examples.append({
                "contract_id": title,
                "split": split,
                "category": category,
                "question": question,
                "context": selected["text"],
                "window_id": windows.index(selected),
                "answer_text": answer_text,
                "answer_start": local_start,
                "is_impossible": False,
            })

        negative_windows = []
        for window_index, window in enumerate(windows):
            start, end = window["char_start"], window["char_end"]
            overlaps_answer = any(start < answer_end and end > answer_start
                                  for answer_start, answer_end, _ in spans)
            if not overlaps_answer:
                negative_windows.append((window_index, window))
        if negative_windows:
            window_index, selected = rng.choice(negative_windows)
            examples.append({
                "contract_id": title,
                "split": split,
                "category": category,
                "question": question,
                "context": selected["text"],
                "window_id": window_index,
                "answer_text": "",
                "answer_start": -1,
                "is_impossible": True,
            })

    return examples, skipped_answers
