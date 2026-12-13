"""Load the released dataset partitions without modifying or copying images."""

import json
from pathlib import Path, PurePosixPath
import re


SOURCE_TYPES = {
    "VIF": ("visible", "infrared"),
    "MFF": ("far_focus", "near_focus"),
    "MEF": ("over_exposure", "under_exposure"),
}
SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def read_pairs(manifest, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split!r}")
    records = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))["samples"]
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise ValueError(f"No {split} pairs in {manifest}")
    seen = set()
    for record in selected:
        identity = record["sample_id"]
        label = record["label"]
        if label not in SOURCE_TYPES or not SAMPLE_ID.fullmatch(identity):
            raise ValueError(f"Invalid pair identity: {label}/{identity}")
        if identity.casefold() in seen:
            raise ValueError(f"Repeated sample ID: {identity}")
        seen.add(identity.casefold())
    return selected


def resolve_sources(record, data_root):
    """Use the manifest's source order, with neutral A/B order for EDMF."""
    root = Path(data_root).resolve()
    paths = []
    for key in ("source_a_image", "source_b_image"):
        value = record[key]
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts or ":" in value or "\\" in value:
            raise ValueError(f"Expected a relative source path: {value!r}")
        path = root.joinpath(*relative.parts)
        if not path.is_file():
            raise FileNotFoundError(f"{record['sample_id']}: {path}")
        paths.append(path)
    if record["dataset"].casefold() != "edmf":
        order = (record["source_a_type"], record["source_b_type"])
        expected = SOURCE_TYPES[record["label"]]
        if order == expected[::-1]:
            paths.reverse()
        elif order != expected:
            raise ValueError(f"{record['sample_id']}: invalid source types {order}")
    return tuple(paths)


def load_config(path):
    import yaml

    config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    keyword_dir = Path(config["keyword_dir"])
    keywords = keyword_dir / "keywords.json"
    features = keyword_dir / "keywords_text_features.pt"
    if not keywords.is_file() or not features.is_file():
        raise FileNotFoundError(f"Run the keyword filter to create {keywords} and {features}")
    with keywords.open(encoding="utf-8") as handle:
        if json.load(handle).get("keyword_policy") != "image_only_strict":
            raise ValueError("Fusion requires image-only keyword records")
    config["keyword_json"] = str(keywords)
    config["ftem"]["text_feature_cache"] = str(features)
    return config
