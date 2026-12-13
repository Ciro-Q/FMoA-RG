"""Read source-bound, CLIP-filtered keywords produced by the keyword pipeline."""

import json


class KeywordBank:
    def __init__(self, json_path):
        with open(json_path, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("keyword_policy") != "image_only_strict":
            raise ValueError("Expected filtered image keywords")
        self.items = {}
        for sample in data["samples"]:
            key = sample["id"]
            if key in self.items:
                raise ValueError(f"Duplicate keyword record: {key}")
            self.items[key] = sample

    def pack_pair(self, sample_id, source1_type, source2_type):
        """Pack lists as strings for PyTorch collation without padding keywords."""
        item = self.items[sample_id]
        if (item["source1_type"], item["source2_type"]) != (source1_type, source2_type):
            raise ValueError(f"{sample_id}: keyword source order does not match the image pair")
        packed = []
        for source in ("source1", "source2"):
            words = item[source]["keywords"]
            if not isinstance(words, list) or not all(isinstance(k, str) and "||" not in k for k in words):
                raise ValueError(f"{sample_id}: invalid keyword list for {source}")
            packed.append("||".join(words))
        return tuple(packed)
