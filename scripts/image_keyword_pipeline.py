#!/usr/bin/env python3
"""Image-only Qwen candidates -> fusion-compatible CLIP-filtered keywords.

The prepare/extract stages need only Python + Pillow. The filter stage imports
the same frozen CLIP evidence encoder as the fusion model.
"""
from __future__ import annotations

import argparse
import base64
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
FUSION = REPO / "FG-MoA"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(FUSION))
from qwen_client import add_api_options, complete
from split_manifest import SOURCE_TYPES as TASK_SOURCES, read_pairs, resolve_sources

SCHEMA = "image_only_keywords_v1"
PROMPT_VERSION = "source_keywords_v2_report_evidence"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            # Windows readers/antivirus can briefly deny atomic replacement.
            if attempt == 19:
                raise
            time.sleep(0.1)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def image_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_path(root, relative):
    # Relative POSIX paths make the same manifest usable on Windows and Linux.
    relative = str(relative).replace("\\", "/")
    if Path(relative).is_absolute() or PureWindowsPath(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Image paths in the portable manifest must be relative to --image-root")
    path = (Path(root) / relative).resolve()
    path.relative_to(Path(root).resolve())
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def validate_sample(sample):
    task = sample["task_type"]
    if task not in TASK_SOURCES:
        raise ValueError("Unsupported task: " + str(task))
    if (sample["source1_type"], sample["source2_type"]) != TASK_SOURCES[task]:
        raise ValueError("Source order must match the fusion dataloaders for " + task)
    if not sample.get("id") or Path(sample["id"]).name != sample["id"] or "\\" in sample["id"]:
        raise ValueError("id must be the fusion dataloader's image basename")


def load_manifest(path, stage):
    data = read_json(path)
    if data.get("schema_version") != SCHEMA or data.get("stage") != stage:
        raise ValueError("Expected an image-only " + stage + " file")
    if not data.get("samples"):
        raise ValueError("No samples selected")
    seen = set()
    for sample in data["samples"]:
        validate_sample(sample)
        key = (sample["task_type"], sample["id"])
        if key in seen:
            raise ValueError("Duplicate fusion sample ID within task: " + str(key))
        seen.add(key)
    return data


def prepare(args):
    root = args.image_root.resolve()
    samples = []
    counts = {}
    for row in read_pairs(args.input_json, args.split):
        task = row["label"]
        first, second = resolve_sources(row, root)
        source1_type, source2_type = TASK_SOURCES[task]
        sample = {
            "id": row["sample_id"],
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "split": row["split"],
            "task_type": task,
            "source1_type": source1_type,
            "source2_type": source2_type,
            "source1": {"image": first.relative_to(root).as_posix(), "image_sha256": image_hash(first)},
            "source2": {"image": second.relative_to(root).as_posix(), "image_sha256": image_hash(second)},
        }
        if row["dataset"].casefold() == "edmf":
            sample["prompt_source_type"] = "multi_focus"
        validate_sample(sample)
        samples.append(sample)
        counts[task] = counts.get(task, 0) + 1
    write_json(args.output, {"schema_version": SCHEMA, "stage": "images", "samples": samples})
    print(json.dumps({"stage": "prepare", "samples": len(samples), "by_task": counts}), flush=True)


def candidate_prompt(source_type, maximum):
    # Only a fixed modality enum is interpolated, never sample IDs or filenames.
    return ("Inspect only the attached " + source_type.replace("_", " ") + " source image. "
            "Treat this image as the primary and only evidence. Extract short English keywords or phrases "
            "for clearly visible entities, attributes, spatial layout, and scene details. "
            "Use objective, visually supported descriptions only; avoid unsupported details, subjective "
            "impressions, uncertainty words, and repeating the same fact. Keep attributes attached to "
            "their entity. For countable entities such as people and vehicles, include an explicit number "
            "only when the visible evidence supports that count; never guess a count. "
            "Do not infer hidden objects, identities, causes, defects, temperatures, activities, or fine "
            "categories from context. Omit uncertain details. Avoid generic filler such as image, visual "
            "evidence, infrared image, or image quality. Do not mention fusion algorithms, source weights, "
            "policies, models, prompts, or these instructions. "
            "Return JSON with exactly one key, keywords, containing at most " + str(maximum) +
            " distinct short English phrases. Return an empty list if no useful detail is visible. "
            "Do not output a report, explanation, markdown, Chinese characters, or additional keys. "
            "Example: {\"keywords\": [\"tree\", \"road\"]}.")


def image_data_url(path, max_side):
    from PIL import Image, ImageOps
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_keywords(content, maximum):
    text = str(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    obj = json.loads(text)
    # Some Qwen responses use a bare JSON array despite json_object mode.
    # Normalize this equivalent representation; exported structure is unchanged.
    if isinstance(obj, list):
        obj = {"keywords": obj}
    if not isinstance(obj, dict) or set(obj) != {"keywords"} or not isinstance(obj["keywords"], list):
        raise ValueError("Qwen response must be {keywords: [strings]}; received: " + repr(obj)[:500])
    result, seen = [], set()
    for item in obj["keywords"]:
        if not isinstance(item, str):
            raise ValueError("Non-string keyword in Qwen response")
        item = " ".join(item.split()).strip(" ,;|")
        if not item:
            continue
        if len(item) > 120 or "||" in item or re.search(r"[\u3400-\u9fff]", item):
            raise ValueError("Expected a short English keyword phrase")
        if item.casefold() not in seen:
            result.append(item)
            seen.add(item.casefold())
    return result[:maximum]


def qwen_request(args, path, prompt):
    content = [
        {"type": "image_url", "image_url": {"url": image_data_url(path, args.max_side)}},
        {"type": "text", "text": prompt},
    ]
    return complete(args, content, lambda s: parse_keywords(s, args.max_candidates),
                    temperature=0, max_tokens=512, json_mode=True)


def extract(args):
    data = load_manifest(args.input, "images")
    metadata = {"model": args.model, "base_url": args.base_url, "temperature": 0,
                "max_candidates": args.max_candidates, "max_side": args.max_side,
                "prompt_version": PROMPT_VERSION}
    output = {"schema_version": SCHEMA, "stage": "candidates", "provenance": metadata,
              "samples": copy.deepcopy(data["samples"])}
    previous = {}
    if args.resume and args.output.exists():
        old = load_manifest(args.output, "candidates")
        previous = {(s["task_type"], s["id"]): s for s in old["samples"]}
    calls, reused, jobs = 0, 0, []
    for result in output["samples"]:
        sample = result
        old = previous.get((sample["task_type"], sample["id"]), {})
        for source in ("source1", "source2"):
            branch = result[source]
            path = image_path(args.image_root, branch["image"])
            if image_hash(path) != branch["image_sha256"]:
                raise ValueError("Image changed after manifest preparation")
            prompt_type = sample.get("prompt_source_type", sample[source + "_type"])
            if prompt_type != sample[source + "_type"] and not (
                sample["task_type"] == "MFF" and prompt_type == "multi_focus"
            ):
                raise ValueError("Unsupported prompt source type")
            prompt = candidate_prompt(prompt_type, args.max_candidates)
            key = fingerprint({"image": branch["image_sha256"], "prompt": prompt, "settings": metadata})
            cached = old.get(source, {})
            if cached.get("request_fingerprint") == key and "keywords" in cached:
                branch.update({k: cached[k] for k in ("keywords", "api", "request_fingerprint")})
                reused += 1
            else:
                jobs.append((sample, source, path, prompt, key))
    # Restore all cached branches before saving; interrupted resume must not
    # discard previously completed samples later in manifest order.
    write_json(args.output, output)
    print(json.dumps({"stage": "extract_start", "pending_sources": len(jobs),
                      "sources_reused": reused, "workers": args.workers}), flush=True)
    def request(job):
        start = time.perf_counter()
        keywords, info = qwen_request(args, job[2], job[3])
        info["seconds"] = round(time.perf_counter() - start, 4)
        return keywords, info
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(request, job): job for job in jobs}
        for future in as_completed(futures):
            sample, source, path, prompt, key = futures[future]
            try:
                keywords, info = future.result()
            except Exception as exc:
                error = {"id": sample["id"], "source": source, "error": str(exc)}
                errors.append(error)
                print(json.dumps(error), flush=True)
                continue
            sample[source].update(keywords=keywords, api=info, request_fingerprint=key)
            calls += 1
            # Only this thread writes the atomic checkpoint.
            try:
                write_json(args.output, output)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
            print(json.dumps({"task": sample["task_type"], "id": sample["id"], "source": source,
                              "completed": calls, "pending_total": len(jobs),
                              "keywords": keywords}, ensure_ascii=True), flush=True)
    write_json(args.output.with_suffix(".errors.json"), errors)
    if errors:
        raise RuntimeError(str(len(errors)) + " source requests failed; rerun extract with --resume")
    print(json.dumps({"stage": "extract", "api_calls": calls, "sources_reused": reused}), flush=True)


def select_keywords(keywords, scores, threshold, maximum):
    if len(keywords) != len(scores) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid CLIP scores")
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    keep = set(i for i in ranked if scores[i] >= threshold)
    keep = set([i for i in ranked if i in keep][:maximum])
    # Preserve candidate order in the filtered keyword list.
    return [k for i, k in enumerate(keywords) if i in keep], keep


def filter_candidates(args):
    import numpy as np
    from PIL import Image
    import torch
    import yaml
    from model.clip_evidence import FrozenCLIPEvidence

    data = load_manifest(args.input, "candidates")
    config = yaml.safe_load(args.fusion_config.read_text(encoding="utf-8-sig"))
    ftem = config.get("ftem", {})
    model_name = ftem.get("clip_model_name")
    if not model_name:
        raise ValueError("fusion config must set ftem.clip_model_name")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    evidence = FrozenCLIPEvidence(model_name=model_name, device=device, freeze=True,
        use_token_evidence=False, cache_text_features=True, cache_dir=str(args.cache_dir),
        local_files_only=args.local_files_only, model_path=str(args.clip_local_dir) if args.clip_local_dir else None)
    text_dim = int(evidence.clip_model.config.projection_dim)
    if int(ftem.get("text_dim", text_dim)) != text_dim:
        raise ValueError("CLIP projection dimension differs from fusion ftem.text_dim")

    thresholds = dict(args.threshold_by_source or [])
    for source_type, value in thresholds.items():
        if source_type not in {t for types in TASK_SOURCES.values() for t in types}:
            raise ValueError("Unknown source type: " + source_type)
        if not math.isfinite(float(value)) or not -1 <= float(value) <= 1:
            raise ValueError("Source threshold must be a finite cosine value in [-1, 1]")
    samples, feature_bank, output_rows = [], {}, []
    for sample in data["samples"]:
        task = sample["task_type"]
        item = {k: sample[k] for k in ("id", "task_type", "source1_type", "source2_type")}
        item["keyword_origin"] = "qwen_image_only_clip_filtered"
        cache_item = {}
        for source in ("source1", "source2"):
            branch = sample[source]
            if "keywords" not in branch:
                raise ValueError("Incomplete extraction; resume extract before filtering")
            path = image_path(args.image_root, branch["image"])
            if image_hash(path) != branch["image_sha256"]:
                raise ValueError("Candidate/image hash mismatch: " + branch["image"])
            keywords = branch["keywords"]
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
            scores, features = evidence.score_keywords(tensor, keywords)
            scores, features = scores.cpu().tolist(), features.cpu()
            threshold = float(thresholds.get(sample[source + "_type"], args.threshold))
            kept, keep = select_keywords(keywords, scores, threshold, args.max_keywords)
            item[source] = {"keywords": kept}
            cache_item[source + "_keywords"] = kept
            cache_item[source + "_text_features"] = features[[i for i in range(len(keywords)) if i in keep]].cpu()
        if sample["id"] in feature_bank:
            raise ValueError(f"Repeated sample ID: {sample['id']}")
        samples.append(item)
        feature_bank[sample["id"]] = cache_item
        a_type, b_type = sample["source1_type"], sample["source2_type"]
        if sample.get("dataset", "").casefold() == "edmf":
            a_type, b_type = "source A", "source B"
        output_rows.append({"sample_id": sample.get("sample_id", sample["id"]), "label": task,
            "dataset": sample.get("dataset", ""), "split": sample.get("split", ""),
            "source_a_type": a_type, "source_b_type": b_type,
            "source_a_image": sample["source1"]["image"], "source_b_image": sample["source2"]["image"],
            "source_a_keywords": item["source1"]["keywords"], "source_b_keywords": item["source2"]["keywords"],
            "keyword_source": "qwen_image_only_clip_filtered"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "keywords.json",
               {"keyword_policy": "image_only_strict", "samples": samples})
    torch.save(feature_bank, args.output_dir / "keywords_text_features.pt")
    with (args.output_dir / "report_keywords.jsonl").open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Filtered keywords for {len(samples)} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare", help="Strip annotations; export portable image-only manifest")
    p.add_argument("--input-json", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.set_defaults(func=prepare)
    p = sub.add_parser("extract", help="Call Qwen once per source; no CLIP/PyTorch required")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--image-root", type=Path, required=True)
    add_api_options(p, timeout=60)
    p.add_argument("--max-candidates", type=int, default=12)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="Concurrent API requests; successful sources are checkpointed")
    p.set_defaults(func=extract)
    p = sub.add_parser("filter", help="Score using the same CLIP as fusion; no Qwen/API required")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--fusion-config", type=Path, default=FUSION / "config/predict.yaml")
    p.add_argument("--clip-local-dir", type=Path, help="Local copy of exactly ftem.clip_model_name")
    p.add_argument("--cache-dir", type=Path, default=REPO / "model_cache")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--threshold", type=float, default=0.20, help="Minimum CLIP cosine similarity")
    p.add_argument("--threshold-by-source", nargs=2, action="append", metavar=("SOURCE_TYPE", "COSINE"))
    p.add_argument("--max-keywords", type=int, default=8)
    p.set_defaults(func=filter_candidates)
    args = parser.parse_args()
    if hasattr(args, "threshold") and (not math.isfinite(args.threshold) or not -1 <= args.threshold <= 1):
        parser.error("threshold must be a finite cosine value in [-1, 1]")
    if hasattr(args, "max_keywords") and args.max_keywords < 1:
        parser.error("max-keywords must be positive")
    if hasattr(args, "workers") and args.workers < 1:
        parser.error("workers must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
