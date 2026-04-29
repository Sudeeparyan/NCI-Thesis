from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple


class DictionaryNER:
    """A lightweight rule-based NER baseline using training entity phrases."""

    def __init__(self) -> None:
        self.phrase_to_label: Dict[Tuple[str, ...], str] = {}
        self.max_phrase_len: int = 1

    @staticmethod
    def _normalize_tokens(tokens: Sequence[str]) -> Tuple[str, ...]:
        return tuple(tok.lower() for tok in tokens)

    def fit(self, token_seqs: Sequence[Sequence[str]], tag_seqs: Sequence[Sequence[str]]) -> None:
        phrase_label_counts: Dict[Tuple[str, ...], Counter[str]] = defaultdict(Counter)

        for tokens, tags in zip(token_seqs, tag_seqs):
            i = 0
            while i < len(tokens):
                tag = tags[i]
                if not tag.startswith("B-"):
                    i += 1
                    continue

                label = tag[2:]
                j = i + 1
                while j < len(tokens) and tags[j] == f"I-{label}":
                    j += 1

                phrase = self._normalize_tokens(tokens[i:j])
                phrase_label_counts[phrase][label] += 1
                i = j

        self.phrase_to_label = {
            phrase: counts.most_common(1)[0][0] for phrase, counts in phrase_label_counts.items()
        }
        if self.phrase_to_label:
            self.max_phrase_len = max(len(k) for k in self.phrase_to_label.keys())

    def predict(self, tokens: Sequence[str]) -> List[str]:
        pred = ["O"] * len(tokens)
        lower_tokens = [tok.lower() for tok in tokens]

        i = 0
        while i < len(tokens):
            found = False
            max_len = min(self.max_phrase_len, len(tokens) - i)
            for window in range(max_len, 0, -1):
                phrase = tuple(lower_tokens[i : i + window])
                label = self.phrase_to_label.get(phrase)
                if label is None:
                    continue
                pred[i] = f"B-{label}"
                for k in range(i + 1, i + window):
                    pred[k] = f"I-{label}"
                i += window
                found = True
                break

            if not found:
                i += 1

        return pred

    def predict_batch(self, token_seqs: Sequence[Sequence[str]]) -> List[List[str]]:
        return [self.predict(tokens) for tokens in token_seqs]
