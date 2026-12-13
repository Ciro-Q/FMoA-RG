"""Train STRL from source descriptions and CLIP-filtered image keywords."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from strl import (
    HASH_DIM, LABEL_NAMES, POLICY_NAMES, PolicySelectorNet, keyword_features,
    read_records, relation_metrics,
)


def pseudo_policy(source_a: str, source_b: str) -> str:
    metrics = relation_metrics(source_a, source_b)
    imbalance = abs(metrics.len_ratio_log) > math.log(1.8) or abs(metrics.info_ratio_log) > math.log(1.8)
    enough_text = min(metrics.token_count_a, metrics.token_count_b) >= 5
    high_overlap = metrics.sim > 0.55 or metrics.sentence_overlap > 0.62
    very_weak = metrics.sim < 0.03 and metrics.sentence_overlap < 0.05
    if high_overlap:
        return "redundant_consolidation"
    if imbalance and enough_text:
        return "imbalanced_source_completion"
    if very_weak and not enough_text:
        return "conservative_generation"
    return "complementary_integration"


def training_data(args):
    descriptions = read_records(args.input_json)
    keywords = read_records(args.keywords)
    manifest = json.loads(args.split_json.read_text(encoding="utf-8-sig"))
    allowed = {row["sample_id"]: row["label"] for row in manifest["samples"] if row["split"] == "train"}
    samples = list(descriptions)
    random.Random(args.seed).shuffle(samples)
    features, labels = [], []
    counts = dict.fromkeys(POLICY_NAMES, 0)
    for key in samples:
        row = descriptions[key]
        if key not in keywords:
            raise ValueError(f"{key}: no matching image keywords")
        cues = keywords[key]
        if (key not in allowed or row["label"] != allowed[key] or cues["label"] != allowed[key]
                or any(item.get("split", "train") != "train" for item in (row, cues))):
            raise ValueError(f"{key}: expected matching training records for the same scenario")
        a, b = row.get("source_a_groundtruth"), row.get("source_b_groundtruth")
        if not all(isinstance(t, str) and t.strip() for t in (a, b)):
            raise ValueError(f"{key}: two nonempty source descriptions are required")
        # Only the supervision target depends on the descriptions.
        policy = pseudo_policy(a, b)
        features.append(keyword_features(cues, args.max_keywords))
        labels.append(POLICY_NAMES.index(policy))
        counts[policy] += 1
    return torch.tensor(features, dtype=torch.float32), torch.tensor(labels), counts


def train(args):
    torch.manual_seed(args.seed)
    x, y, counts = training_data(args)
    split = max(1, int(len(x) * args.train_ratio))
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]

    model = PolicySelectorNet(input_dim=x.shape[1], hidden_dim=args.hidden_dim, num_policies=len(POLICY_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(x_train.shape[0])
        total_loss = 0.0
        total_correct = 0
        for start in range(0, x_train.shape[0], args.batch_size):
            batch_idx = permutation[start : start + args.batch_size]
            bx = x_train[batch_idx]
            by = y_train[batch_idx]
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bx.shape[0]
            total_correct += int((logits.argmax(dim=-1) == by).sum().item())
        train_loss = total_loss / max(1, x_train.shape[0])
        train_acc = total_correct / max(1, x_train.shape[0])
        if x_val.shape[0] > 0:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_loss = float(F.cross_entropy(val_logits, y_val).item())
                val_acc = float((val_logits.argmax(dim=-1) == y_val).float().mean().item())
            print(
                f"[EPOCH] {epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )
        else:
            print(f"[EPOCH] {epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.3f}")

    args.policy_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": x.shape[1],
            "hidden_dim": args.hidden_dim,
            "policies": POLICY_NAMES,
            "labels": LABEL_NAMES,
            "hash_dim": HASH_DIM,
            "feature_source": "keywords",
            "target_source": "source_groundtruth_pseudo_labels",
            "max_keywords": args.max_keywords,
            "pseudo_label_counts": counts,
        },
        args.policy_path,
    )
    print(f"[DONE] Saved relation policy selector to {args.policy_path}")
    print("[INFO] Pseudo-label counts: " + json.dumps(counts, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path, help="Training source descriptions (JSONL)")
    parser.add_argument("--keywords", required=True, type=Path, help="Training report_keywords.jsonl")
    parser.add_argument("--policy-path", required=True, type=Path)
    parser.add_argument("--split-json", type=Path, default=Path("data_splits/dataset_splits.json"))
    parser.add_argument("--max-keywords", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=14)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_keywords) < 1 or args.hidden_dim < 2:
        parser.error("epochs, batch size and keyword limit must be positive and hidden dimension at least 2")
    if not 0 < args.train_ratio <= 1:
        parser.error("--train-ratio must be in (0, 1]")
    train(args)


if __name__ == "__main__":
    main()
