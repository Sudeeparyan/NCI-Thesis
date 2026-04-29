from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    pad_sequence = None
    Dataset = object  # type: ignore
    DataLoader = object  # type: ignore


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


@dataclass
class TrainingHistory:
    epoch_losses: List[float]


class SequenceDataset(Dataset):
    def __init__(self, token_ids: Sequence[Sequence[int]], tag_ids: Sequence[Sequence[int]]) -> None:
        self.token_ids = [torch.tensor(x, dtype=torch.long) for x in token_ids]
        self.tag_ids = [torch.tensor(y, dtype=torch.long) for y in tag_ids]

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, idx: int):
        return self.token_ids[idx], self.tag_ids[idx]


class CRF(nn.Module):
    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def neg_log_likelihood(self, emissions, tags, mask):
        log_den = self._compute_normalizer(emissions, mask)
        log_num = self._compute_score(emissions, tags, mask)
        return torch.mean(log_den - log_num)

    def _compute_score(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.size()

        score = self.start_transitions[tags[:, 0]]
        score = score + emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for t in range(1, seq_len):
            mask_t = mask[:, t]
            emit_t = emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
            trans_t = self.transitions[tags[:, t - 1], tags[:, t]]
            score = score + (emit_t + trans_t) * mask_t

        seq_ends = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, seq_ends.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score

    def _compute_normalizer(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.size()
        score = self.start_transitions + emissions[:, 0]

        for t in range(1, seq_len):
            mask_t = mask[:, t].unsqueeze(1)
            next_score = (
                score.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, t].unsqueeze(1)
            )
            next_score = torch.logsumexp(next_score, dim=1)
            score = torch.where(mask_t, next_score, score)

        score = score + self.end_transitions
        return torch.logsumexp(score, dim=1)

    def decode(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.size()

        score = self.start_transitions + emissions[:, 0]
        history: List[torch.Tensor] = []

        for t in range(1, seq_len):
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            best_score, best_path = next_score.max(dim=1)
            best_score = best_score + emissions[:, t]

            mask_t = mask[:, t].unsqueeze(1)
            score = torch.where(mask_t, best_score, score)
            history.append(best_path)

        score = score + self.end_transitions
        best_last_score, best_last_tag = score.max(dim=1)

        sequences: List[List[int]] = []
        lengths = mask.long().sum(dim=1)

        for i in range(batch_size):
            length = int(lengths[i].item())
            last_tag = int(best_last_tag[i].item())
            best_tags = [last_tag]

            for hist_t in reversed(history[: max(0, length - 1)]):
                last_tag = int(hist_t[i][last_tag].item())
                best_tags.append(last_tag)

            best_tags.reverse()
            sequences.append(best_tags)

        return sequences


class BiLSTMCRFModel(nn.Module):
    def __init__(self, vocab_size: int, tag_count: int, embedding_dim: int, hidden_dim: int, pad_idx: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim, tag_count)
        self.crf = CRF(tag_count)

    def emissions(self, token_ids):
        x = self.embedding(token_ids)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        return self.fc(x)


class BiLSTMCRFNER:
    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        lr: float = 1e-3,
        batch_size: int = 16,
        epochs: int = 5,
        device: str | None = None,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for BiLSTM-CRF. Install torch from requirements.txt")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.token2id: Dict[str, int] = {}
        self.id2tag: Dict[int, str] = {}
        self.tag2id: Dict[str, int] = {}
        self.pad_token_idx = 0
        self.pad_tag_idx = 0

        self.model: BiLSTMCRFModel | None = None
        self.history = TrainingHistory(epoch_losses=[])

    def _build_token_vocab(self, token_seqs: Sequence[Sequence[str]], min_freq: int = 1) -> None:
        counts: Dict[str, int] = {}
        for sent in token_seqs:
            for tok in sent:
                k = tok.lower()
                counts[k] = counts.get(k, 0) + 1

        self.token2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for tok, freq in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if freq >= min_freq:
                self.token2id[tok] = len(self.token2id)

        self.pad_token_idx = self.token2id[PAD_TOKEN]

    def _build_tag_vocab(self, tag_seqs: Sequence[Sequence[str]]) -> None:
        tags = sorted({tag for sent in tag_seqs for tag in sent})

        # Keep O as index 0 so sequence padding for labels can safely use O.
        self.tag2id = {"O": 0}
        for tag in tags:
            if tag == "O":
                continue
            self.tag2id[tag] = len(self.tag2id)

        self.id2tag = {idx: tag for tag, idx in self.tag2id.items()}
        self.pad_tag_idx = self.tag2id["O"]

    def _encode_tokens(self, token_seqs: Sequence[Sequence[str]]) -> List[List[int]]:
        unk = self.token2id[UNK_TOKEN]
        return [[self.token2id.get(tok.lower(), unk) for tok in sent] for sent in token_seqs]

    def _encode_tags(self, tag_seqs: Sequence[Sequence[str]]) -> List[List[int]]:
        return [[self.tag2id[tag] for tag in sent] for sent in tag_seqs]

    def _collate(self, batch):
        token_tensors, tag_tensors = zip(*batch)
        token_pad = pad_sequence(token_tensors, batch_first=True, padding_value=self.pad_token_idx)
        tag_pad = pad_sequence(tag_tensors, batch_first=True, padding_value=self.pad_tag_idx)
        mask = token_pad != self.pad_token_idx
        return token_pad, tag_pad, mask

    def fit(self, token_seqs: Sequence[Sequence[str]], tag_seqs: Sequence[Sequence[str]]) -> None:
        self._build_token_vocab(token_seqs)
        self._build_tag_vocab(tag_seqs)

        token_ids = self._encode_tokens(token_seqs)
        tag_ids = self._encode_tags(tag_seqs)

        dataset = SequenceDataset(token_ids, tag_ids)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=self._collate)

        self.model = BiLSTMCRFModel(
            vocab_size=len(self.token2id),
            tag_count=len(self.tag2id),
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            pad_idx=self.pad_token_idx,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.history.epoch_losses = []
        self.model.train()

        for _ in range(self.epochs):
            epoch_losses: List[float] = []
            for token_pad, tag_pad, mask in loader:
                token_pad = token_pad.to(self.device)
                tag_pad = tag_pad.to(self.device)
                mask = mask.to(self.device)

                optimizer.zero_grad()
                emissions = self.model.emissions(token_pad)
                loss = self.model.crf.neg_log_likelihood(emissions, tag_pad, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()

                epoch_losses.append(float(loss.item()))

            self.history.epoch_losses.append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)

    def predict_batch(self, token_seqs: Sequence[Sequence[str]]) -> List[List[str]]:
        if self.model is None:
            raise RuntimeError("BiLSTM-CRF model is not fitted")

        self.model.eval()
        token_ids = self._encode_tokens(token_seqs)

        token_tensors = [torch.tensor(x, dtype=torch.long) for x in token_ids]
        pad = pad_sequence(token_tensors, batch_first=True, padding_value=self.pad_token_idx)
        mask = pad != self.pad_token_idx

        with torch.no_grad():
            emissions = self.model.emissions(pad.to(self.device))
            pred_ids = self.model.crf.decode(emissions, mask.to(self.device))

        preds: List[List[str]] = []
        for sent_ids in pred_ids:
            tags = [self.id2tag.get(idx, "O") for idx in sent_ids]
            preds.append(tags)

        return preds
