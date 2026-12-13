"""Generate one English report per fused image using STRL and Qwen."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

import torch

from qwen_client import add_api_options, complete
from strl import (
    POLICY_INSTRUCTIONS, POLICY_NAMES, keyword_features, keyword_text,
    load_selector, read_records,
)


def build_prompt(record: dict, policy: str, limit: int) -> str:
    a_type = record.get("source_a_type") or "source A"
    b_type = record.get("source_b_type") or "source B"
    if record.get("dataset", "").casefold() == "edmf":
        a_type, b_type = "source A", "source B"
    return f"""
You are an objective report-generation assistant.

Global reporting premise:
Use only objective, evidence-supported descriptions. Do not include subjective or speculative wording. Do not use uncertain expressions such as "seems", "possibly", "maybe", "probably", "likely", "appears to", or "looks like". When describing countable entities such as people, pedestrians, cars, vehicles, objects, or targets, provide a concrete number when the evidence supports the count. If a concrete count is not supported by the visual or textual evidence, do not mention that countable entity. Write the final report in English only and do not output Chinese characters.

Fusion label:
{record["label"]}

Source-bound keywords A ({a_type}):
{keyword_text(record, "a", limit)}

Source-bound keywords B ({b_type}):
{keyword_text(record, "b", limit)}

Offline selected generation policy:
{POLICY_INSTRUCTIONS[policy]}

Task:
Generate one coherent English report from the fused visual evidence and the two source-bound keyword sets.

Requirements:
1. Treat the fused image as the primary evidence and the keyword sets as compact source-side cues.
2. Use keywords only when they are visually supported by the fused image or consistent with the visible scene.
3. Do not mention keywords, source weights, policy names, prompts, models, or this instruction.
4. Do not mention the fusion algorithm or training process.
5. Avoid unsupported details and avoid repeating the same fact.
6. Use objective wording only; remove subjective impressions and uncertainty words.
7. Give explicit numbers for countable entities such as people and vehicles when they are mentioned.
8. Write in English only; do not output Chinese characters.
9. Output only the final report as one paragraph.
""".strip()


def clean_report(text):
    if not isinstance(text, str):
        raise ValueError("Expected a text report")
    text = re.sub(r"^\s*(?:#+|[-*+])\s*", "", text, flags=re.MULTILINE)
    report = " ".join(text.split())
    if not report:
        raise ValueError("Empty VLM report")
    return report


def generate(args):
    records = read_records(args.keywords)
    selector, limit = load_selector(args.policy_path)
    # Check the full input before sending the first paid request.
    paths = {}
    features = []
    for key, row in records.items():
        path = args.fused_dir / row["label"] / f"{key}.png"
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[key] = path
        features.append(keyword_features(row, limit))
    with torch.inference_mode():
        selected = selector(torch.tensor(features, dtype=torch.float32)).argmax(dim=1).tolist()

    previous = {}
    if args.resume and args.output.is_file() and args.output.stat().st_size:
        previous = read_records(args.output)
        if not previous.keys() <= records.keys():
            raise ValueError("Output contains other samples. Choose a new output file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume else "x", encoding="utf-8") as handle:
        for index, ((key, row), policy_id) in enumerate(zip(records.items(), selected), 1):
            policy = POLICY_NAMES[policy_id]
            prompt = build_prompt(row, policy, limit)
            image = paths[key].read_bytes()
            settings = (args.model, args.base_url, args.temperature, args.max_tokens, prompt)
            digest = hashlib.sha256(json.dumps(settings).encode("utf-8"))
            digest.update(image)
            fingerprint = digest.hexdigest()
            if key in previous:
                if previous[key].get("request_fingerprint") != fingerprint or not previous[key].get("report"):
                    raise ValueError(f"{key}: inputs changed or report missing. Choose a new output file.")
                continue
            data_url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
            report, _ = complete(args, content, clean_report,
                                 temperature=args.temperature, max_tokens=args.max_tokens)
            result = {
                "sample_id": key, "label": row["label"], "dataset": row.get("dataset"),
                "selected_policy": policy, "report": report, "request_fingerprint": fingerprint,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"Generated {index}/{len(records)}: {key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keywords", type=Path, required=True)
    parser.add_argument("--fused-dir", type=Path, required=True)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse completed reports for unchanged inputs")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=220)
    add_api_options(parser, timeout=120)
    args = parser.parse_args()
    if args.max_tokens < 1 or not 0 <= args.temperature <= 2:
        parser.error("Expected positive --max-tokens and --temperature in [0, 2]")
    generate(args)


if __name__ == "__main__":
    main()
