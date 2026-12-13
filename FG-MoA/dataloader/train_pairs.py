"""Paired training images with a shared random crop and horizontal flip."""

import math

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as F

from split_manifest import SOURCE_TYPES, resolve_sources
from util.keyword_bank import KeywordBank


MIN_AREA = {"VIF": 0.81, "MEF": 0.20, "MFF": 0.64}


class TrainingPairs(Dataset):
    def __init__(self, records, config):
        self.records = records
        self.paths = [resolve_sources(row, config["data_root"]) for row in records]
        self.keywords = KeywordBank(config["keyword_json"])
        self.variable_size = config["arbitrary_input_size"]
        self.window = 112 if config["upsample"] else 224

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        task = row["label"]
        sample_id = row["sample_id"]
        sources = SOURCE_TYPES[task]
        words = self.keywords.pack_pair(sample_id, *sources)
        images = []
        for path in self.paths[index]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))

        size = [448, 448]
        if task == "VIF" and self.variable_size:
            size = [math.ceil(n / self.window) * self.window for n in images[0].size[::-1]]
        crop = RandomResizedCrop.get_params(images[0], (MIN_AREA[task], 1.0), (3 / 4, 4 / 3))
        flip = torch.rand(1).item() < 0.5
        tensors = []
        for image in images:
            image = F.resized_crop(image, *crop, size, InterpolationMode.BICUBIC)
            if flip:
                image = F.hflip(image)
            tensors.append(F.normalize(F.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        return tensors[0], tensors[1], {
            "sample_id": sample_id,
            "source1_type": sources[0],
            "source2_type": sources[1],
            "source1_keywords": words[0],
            "source2_keywords": words[1],
        }
