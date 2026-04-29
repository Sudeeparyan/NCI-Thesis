from __future__ import annotations

from typing import Dict, List, Sequence

try:
    import sklearn_crfsuite
except ImportError:  # pragma: no cover
    sklearn_crfsuite = None


class CRFNER:
    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 150) -> None:
        if sklearn_crfsuite is None:
            raise ImportError(
                "sklearn-crfsuite is required for CRF baseline. Install from requirements.txt"
            )
        self.model = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )

    @staticmethod
    def _shape(token: str) -> str:
        out = []
        for ch in token:
            if ch.isupper():
                out.append("X")
            elif ch.islower():
                out.append("x")
            elif ch.isdigit():
                out.append("d")
            else:
                out.append(ch)
        return "".join(out)

    @classmethod
    def _word2features(cls, sent: Sequence[str], i: int) -> Dict[str, object]:
        tok = sent[i]
        feats: Dict[str, object] = {
            "bias": 1.0,
            "word.lower()": tok.lower(),
            "word[-3:]": tok[-3:],
            "word[-2:]": tok[-2:],
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.shape": cls._shape(tok),
            "len": len(tok),
        }

        if i > 0:
            prev = sent[i - 1]
            feats.update(
                {
                    "-1:word.lower()": prev.lower(),
                    "-1:word.istitle()": prev.istitle(),
                    "-1:word.isupper()": prev.isupper(),
                }
            )
        else:
            feats["BOS"] = True

        if i < len(sent) - 1:
            nxt = sent[i + 1]
            feats.update(
                {
                    "+1:word.lower()": nxt.lower(),
                    "+1:word.istitle()": nxt.istitle(),
                    "+1:word.isupper()": nxt.isupper(),
                }
            )
        else:
            feats["EOS"] = True

        return feats

    @classmethod
    def _sent2features(cls, sent: Sequence[str]) -> List[Dict[str, object]]:
        return [cls._word2features(sent, i) for i in range(len(sent))]

    def fit(self, token_seqs: Sequence[Sequence[str]], tag_seqs: Sequence[Sequence[str]]) -> None:
        x_train = [self._sent2features(sent) for sent in token_seqs]
        self.model.fit(x_train, list(tag_seqs))

    def predict_batch(self, token_seqs: Sequence[Sequence[str]]) -> List[List[str]]:
        x = [self._sent2features(sent) for sent in token_seqs]
        return self.model.predict(x)
