from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import requests
from bioc import biocxml, pubtator


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENTENCE_END_TOKENS = {".", "?", "!"}


@dataclass
class SentenceSample:
    tokens: List[str]
    tags: List[str]
    dataset: str
    document_id: str


def normalize_entity_type(entity_type: str) -> str:
    et = (entity_type or "").upper()
    if "DISEASE" in et:
        return "DISEASE"
    if "CHEM" in et or "DRUG" in et:
        return "CHEMICAL"
    return et.replace(" ", "_")


def tokenize_with_offsets(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(match.group(0))
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def _passage_text(passage: Dict) -> str:
    text = passage.get("text", "")
    if isinstance(text, list):
        return " ".join(str(x) for x in text)
    return str(text)


def build_document_text(passages: Sequence[Dict]) -> str:
    max_end = 0
    for passage in passages:
        for start, end in passage.get("offsets", []):
            if end > max_end:
                max_end = end

    if max_end == 0:
        # Fallback for source schema-like inputs.
        return " ".join(_passage_text(p) for p in passages)

    chars = [" "] * max_end
    for passage in passages:
        text = _passage_text(passage)
        offsets = passage.get("offsets", [])
        if not offsets:
            continue
        start, end = offsets[0]
        span_len = max(0, end - start)
        segment = text[:span_len]
        if len(segment) < span_len:
            segment = segment + (" " * (span_len - len(segment)))
        chars[start:end] = list(segment)

    return "".join(chars)


def _candidate_token_indices(
    token_offsets: Sequence[Tuple[int, int]], start: int, end: int
) -> List[int]:
    # First try strict inclusion for cleaner boundaries.
    strict = [
        i
        for i, (tok_start, tok_end) in enumerate(token_offsets)
        if tok_start >= start and tok_end <= end
    ]
    if strict:
        return strict

    # Fallback to overlap when tokenization and annotation boundaries differ.
    overlap = [
        i
        for i, (tok_start, tok_end) in enumerate(token_offsets)
        if not (tok_end <= start or tok_start >= end)
    ]
    return overlap


def apply_bio_tags(
    token_offsets: Sequence[Tuple[int, int]], entities: Sequence[Tuple[int, int, str]]
) -> List[str]:
    tags = ["O"] * len(token_offsets)

    # Longest entities first to reduce partial overlap conflicts.
    sorted_entities = sorted(entities, key=lambda x: (x[1] - x[0], -x[0]), reverse=True)

    for start, end, label in sorted_entities:
        if label == "":
            continue
        idxs = _candidate_token_indices(token_offsets, start, end)
        if not idxs:
            continue
        if any(tags[i] != "O" for i in idxs):
            continue

        tags[idxs[0]] = f"B-{label}"
        for idx in idxs[1:]:
            tags[idx] = f"I-{label}"

    return tags


def split_into_sentences(
    tokens: Sequence[str], tags: Sequence[str], max_tokens: int = 80
) -> List[Tuple[List[str], List[str]]]:
    out: List[Tuple[List[str], List[str]]] = []
    cur_tokens: List[str] = []
    cur_tags: List[str] = []

    for tok, tag in zip(tokens, tags):
        cur_tokens.append(tok)
        cur_tags.append(tag)

        should_split = tok in SENTENCE_END_TOKENS or len(cur_tokens) >= max_tokens
        if should_split and cur_tokens:
            out.append((cur_tokens, cur_tags))
            cur_tokens = []
            cur_tags = []

    if cur_tokens:
        out.append((cur_tokens, cur_tags))

    # Keep minimal context while avoiding empty artifacts.
    out = [(t, y) for t, y in out if len(t) >= 2]
    return out


def doc_to_sentence_samples(
    example: Dict, dataset_name: str, max_tokens: int = 80
) -> List[SentenceSample]:
    passages = example.get("passages", [])
    entities = example.get("entities", [])
    document_id = str(example.get("document_id", example.get("id", "unknown")))

    text = build_document_text(passages)
    tokens, offsets = tokenize_with_offsets(text)

    spans: List[Tuple[int, int, str]] = []
    for ent in entities:
        ent_type = normalize_entity_type(str(ent.get("type", "")))
        for start, end in ent.get("offsets", []):
            spans.append((int(start), int(end), ent_type))

    tags = apply_bio_tags(offsets, spans)
    chunks = split_into_sentences(tokens, tags, max_tokens=max_tokens)

    samples: List[SentenceSample] = []
    for sent_tokens, sent_tags in chunks:
        samples.append(
            SentenceSample(
                tokens=list(sent_tokens),
                tags=list(sent_tags),
                dataset=dataset_name,
                document_id=document_id,
            )
        )
    return samples


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _download_file(url: str, target_path: Path) -> None:
    if target_path.exists():
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with target_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _extract_zip(zip_path: Path, extract_dir: Path) -> None:
    marker = extract_dir / ".extracted"
    if marker.exists():
        return

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.touch()


def _load_bc5cdr_documents(split: str):
    base = _project_root() / "data" / "cache" / "bc5cdr"
    zip_path = base / "CDR_Data.zip"
    extract_dir = base / "extracted"

    _download_file(
        "https://huggingface.co/datasets/bigbio/bc5cdr/resolve/main/CDR_Data.zip",
        zip_path,
    )
    _extract_zip(zip_path, extract_dir)

    filename_map = {
        "train": "CDR_TrainingSet.BioC.xml",
        "validation": "CDR_DevelopmentSet.BioC.xml",
        "test": "CDR_TestSet.BioC.xml",
    }
    xml_path = extract_dir / "CDR_Data" / "CDR.Corpus.v010516" / filename_map[split]

    reader = biocxml.BioCXMLDocumentReader(str(xml_path))
    for xdoc in reader:
        passages = []
        entities = []

        for passage in xdoc.passages:
            p_text = passage.text or ""
            p_start = int(getattr(passage, "offset", 0) or 0)
            p_end = p_start + len(p_text)
            passages.append(
                {
                    "type": passage.infons.get("type", "passage"),
                    "text": [p_text],
                    "offsets": [[p_start, p_end]],
                }
            )

            for ann in passage.annotations:
                ent_offsets = []
                for loc in ann.locations:
                    s = int(loc.offset)
                    e = s + int(loc.length)
                    ent_offsets.append([s, e])

                entities.append(
                    {
                        "type": ann.infons.get("type", ""),
                        "offsets": ent_offsets,
                        "text": [ann.text or ""],
                    }
                )

        yield {
            "document_id": str(xdoc.id),
            "passages": passages,
            "entities": entities,
        }


def _load_ncbi_documents(split: str):
    base = _project_root() / "data" / "cache" / "ncbi_disease"

    url_map = {
        "train": "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItrainset_corpus.zip",
        "validation": "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBIdevelopset_corpus.zip",
        "test": "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItestset_corpus.zip",
    }
    txt_map = {
        "train": "NCBItrainset_corpus.txt",
        "validation": "NCBIdevelopset_corpus.txt",
        "test": "NCBItestset_corpus.txt",
    }

    zip_path = base / f"{split}.zip"
    extract_dir = base / split

    _download_file(url_map[split], zip_path)
    _extract_zip(zip_path, extract_dir)

    txt_path = extract_dir / txt_map[split]
    if not txt_path.exists():
        candidates = list(extract_dir.rglob(txt_map[split]))
        if not candidates:
            raise FileNotFoundError(f"Could not find {txt_map[split]} in {extract_dir}")
        txt_path = candidates[0]

    seen = set()
    with txt_path.open("r", encoding="utf-8") as f:
        for doc in pubtator.iterparse(f):
            doc_id = str(doc.pmid)
            if doc_id in seen:
                continue
            seen.add(doc_id)

            title = doc.title or ""
            abstract = doc.abstract or ""
            title_end = len(title)
            abs_start = title_end + 1
            abs_end = abs_start + len(abstract)

            passages = [
                {"type": "title", "text": [title], "offsets": [[0, title_end]]},
                {"type": "abstract", "text": [abstract], "offsets": [[abs_start, abs_end]]},
            ]

            entities = []
            for ann in doc.annotations:
                entities.append(
                    {
                        "type": ann.type,
                        "offsets": [[int(ann.start), int(ann.end)]],
                        "text": [ann.text or ""],
                    }
                )

            yield {
                "document_id": doc_id,
                "passages": passages,
                "entities": entities,
            }


def load_bigbio_splits(
    dataset_id: str,
    config_name: str,
    max_docs_per_split: int | None = None,
    max_tokens: int = 80,
) -> Dict[str, List[SentenceSample]]:
    _ = config_name  # Kept for API compatibility with original function signature.

    if "bc5cdr" in dataset_id:
        loader_fn = _load_bc5cdr_documents
    elif "ncbi_disease" in dataset_id:
        loader_fn = _load_ncbi_documents
    else:
        raise ValueError(f"Unsupported dataset_id: {dataset_id}")

    out: Dict[str, List[SentenceSample]] = {"train": [], "validation": [], "test": []}

    for split in ["train", "validation", "test"]:
        docs_seen = 0
        for item in loader_fn(split):
            out[split].extend(doc_to_sentence_samples(item, dataset_name=dataset_id, max_tokens=max_tokens))
            docs_seen += 1
            if max_docs_per_split is not None and docs_seen >= max_docs_per_split:
                break

    return out


def combine_split_dicts(split_dicts: Iterable[Dict[str, List[SentenceSample]]]) -> Dict[str, List[SentenceSample]]:
    combined: Dict[str, List[SentenceSample]] = {"train": [], "validation": [], "test": []}
    for split_dict in split_dicts:
        for split in combined.keys():
            combined[split].extend(split_dict.get(split, []))
    return combined


def collect_label_set(samples: Sequence[SentenceSample]) -> List[str]:
    labels = sorted({tag for sample in samples for tag in sample.tags if tag != "O"})
    return ["O"] + labels


def count_entities_from_tags(tags: Sequence[str]) -> int:
    count = 0
    for tag in tags:
        if tag.startswith("B-"):
            count += 1
    return count


def summarize_splits(split_data: Dict[str, List[SentenceSample]]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {}
    for split, samples in split_data.items():
        token_count = sum(len(s.tokens) for s in samples)
        entity_count = sum(count_entities_from_tags(s.tags) for s in samples)
        summary[split] = {
            "sentences": len(samples),
            "tokens": token_count,
            "entities": entity_count,
        }
    return summary
