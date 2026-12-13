"""Shared keyword features and four-way STRL policy selector."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import List, Sequence

import torch
from torch import nn


HASH_DIM = 256
LABEL_NAMES = ("VIF", "MFF", "MEF", "OTHER")
POLICY_NAMES = (
    "complementary_integration",
    "redundant_consolidation",
    "imbalanced_source_completion",
    "conservative_generation",
)

POLICY_INSTRUCTIONS = {
    "complementary_integration": (
        "Integrate non-overlapping information from both source keyword sets. "
        "Preserve details that appear in either keyword set when they are supported by the fused image, "
        "and write a unified report without listing the sources."
    ),
    "redundant_consolidation": (
        "The two source keyword sets contain overlapping information. Merge repeated facts "
        "only once, avoid redundant phrasing, and keep the report concise."
    ),
    "imbalanced_source_completion": (
        "One source keyword set is more informative than the other. Use the richer keyword set "
        "for detailed attributes and use the shorter keyword set only as complementary evidence."
    ),
    "conservative_generation": (
        "The relationship between the two source keyword sets is weak or potentially inconsistent. "
        "Generate a cautious report and avoid over-specific claims that are not supported by the inputs."
    ),
}
INPUT_DIM = 4 * HASH_DIM + 8 + len(LABEL_NAMES)


@dataclass
class RelationMetrics:
    sim: float
    sentence_overlap: float
    len_ratio_log: float
    info_ratio_log: float
    token_count_a: int
    token_count_b: int
    sentence_count_a: int
    sentence_count_b: int


def tokenize(text: str) -> List[str]:
    normalized = text.lower()
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", normalized)
    if len(tokens) <= 1 and normalized.strip():
        tokens = list(normalized.strip())
    return tokens


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;。！？；])\s+|[。！？；;]+", text)
    return [part.strip() for part in parts if part.strip()]


def stable_hash(value: str) -> int:
    return int.from_bytes(blake2b(value.encode("utf-8"), digest_size=8).digest(), "little")


def hashed_text_vector(text: str, dim: int = HASH_DIM) -> List[float]:
    vec = [0.0] * dim
    for token in tokenize(text):
        digest = stable_hash(token)
        index = digest % dim
        sign = 1.0 if ((digest >> 8) & 1) else -1.0
        vec[index] += sign
    norm = math.sqrt(sum(value * value for value in vec))
    if norm > 0:
        vec = [value / norm for value in vec]
    return vec


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def information_count(text: str) -> int:
    tokens = tokenize(text)
    unique = len(set(tokens))
    digits = sum(1 for token in tokens if any(ch.isdigit() for ch in token))
    long_tokens = sum(1 for token in tokens if len(token) >= 4)
    return max(1, unique + digits + long_tokens)


def sentence_overlap(source_a: str, source_b: str) -> float:
    sent_a = split_sentences(source_a)
    sent_b = split_sentences(source_b)
    if not sent_a or not sent_b:
        return 0.0
    vec_b = [hashed_text_vector(sentence) for sentence in sent_b]
    scores: List[float] = []
    for sentence in sent_a:
        vec_a = hashed_text_vector(sentence)
        scores.append(max(cosine(vec_a, item) for item in vec_b))
    return float(sum(scores) / max(1, len(scores)))


def relation_metrics(source_a: str, source_b: str) -> RelationMetrics:
    vec_a = hashed_text_vector(source_a)
    vec_b = hashed_text_vector(source_b)
    tokens_a = tokenize(source_a)
    tokens_b = tokenize(source_b)
    info_a = information_count(source_a)
    info_b = information_count(source_b)
    sentences_a = split_sentences(source_a)
    sentences_b = split_sentences(source_b)
    return RelationMetrics(
        sim=cosine(vec_a, vec_b),
        sentence_overlap=sentence_overlap(source_a, source_b),
        len_ratio_log=math.log((len(tokens_a) + 1.0) / (len(tokens_b) + 1.0)),
        info_ratio_log=math.log((info_a + 1.0) / (info_b + 1.0)),
        token_count_a=len(tokens_a),
        token_count_b=len(tokens_b),
        sentence_count_a=len(sentences_a),
        sentence_count_b=len(sentences_b),
    )


def relation_feature_vector(source_a: str, source_b: str, label: str) -> List[float]:
    vec_a = hashed_text_vector(source_a)
    vec_b = hashed_text_vector(source_b)
    metrics = relation_metrics(source_a, source_b)
    abs_diff = [abs(a - b) for a, b in zip(vec_a, vec_b)]
    prod = [a * b for a, b in zip(vec_a, vec_b)]
    scalar_features = [
        metrics.sim,
        metrics.sentence_overlap,
        metrics.len_ratio_log,
        metrics.info_ratio_log,
        math.log(metrics.token_count_a + 1.0),
        math.log(metrics.token_count_b + 1.0),
        float(metrics.sentence_count_a),
        float(metrics.sentence_count_b),
    ]
    return vec_a + vec_b + abs_diff + prod + scalar_features + [float(label == name) for name in LABEL_NAMES]


class PolicySelectorNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_policies: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_policies),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def read_records(path: Path) -> dict:
    """Index JSONL by the unique IDs from the split manifest."""
    records = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            key = record.get("sample_id")
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key):
                raise ValueError(f"{path}:{line_no}: invalid sample_id")
            if key in records:
                raise ValueError(f"{path}:{line_no}: duplicate sample_id {key}")
            if record.get("label") not in LABEL_NAMES[:3]:
                raise ValueError(f"{path}:{line_no}: expected VIF, MFF or MEF")
            records[key] = record
    if not records:
        raise ValueError(f"No samples in {path}")
    return records


def keyword_text(record: dict, branch: str, limit: int) -> str:
    """Preserve the training tokenizer and allow an explicitly empty source."""
    field = f"source_{branch}_keywords"
    words = record.get(field)
    if not isinstance(words, list) or not all(isinstance(k, str) for k in words):
        raise ValueError(f"{record['sample_id']}: {field} must be a list of strings")
    phrases = {}
    for word in words:
        for part in re.split(r"[,;\n\r|/]+", word):
            cleaned = re.sub(r"\s+", " ", part).strip(" .:-_")
            if cleaned:
                phrases.setdefault(cleaned.lower(), cleaned)
    return ", ".join(list(phrases.values())[:limit])


def keyword_features(record: dict, limit: int) -> List[float]:
    a = keyword_text(record, "a", limit)
    b = keyword_text(record, "b", limit)
    return relation_feature_vector(a, b, record["label"])


def load_selector(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["input_dim"] != INPUT_DIM or checkpoint["hash_dim"] != HASH_DIM
            or tuple(checkpoint["policies"]) != POLICY_NAMES
            or tuple(checkpoint["labels"]) != LABEL_NAMES):
        raise ValueError(f"Incompatible STRL feature or label layout in {path}")
    model = PolicySelectorNet(INPUT_DIM, checkpoint["hidden_dim"], len(POLICY_NAMES))
    model.load_state_dict(checkpoint["state_dict"])
    limit = int(checkpoint.get("max_keywords", 12))
    if limit < 1:
        raise ValueError("max_keywords must be positive")
    return model.eval(), limit
