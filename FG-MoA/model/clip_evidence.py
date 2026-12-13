from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


NEUTRAL_PROMPT = "visual evidence"
_CLIP_BACKBONE_CACHE = {}


def _flatten_keywords(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        normalized = value.replace("\r", "\n").replace("||", "\n").replace(";", "\n")
        normalized = normalized.replace(",", "\n")
        return [item.strip() for item in normalized.split("\n") if item.strip()]
    if isinstance(value, (list, tuple)):
        items: List[str] = []
        for item in value:
            items.extend(_flatten_keywords(item))
        return items
    return [str(value).strip()] if str(value).strip() else []


def keyword_streams_to_texts(keywords, batch_size: int, neutral_prompt: str = NEUTRAL_PROMPT) -> List[str]:
    """Convert source-bound keyword streams into one CLIP text per sample.

    The function deliberately handles only one source stream at a time. It never
    mixes source A and source B keywords, so source ownership is preserved before
    image-text evidence is computed.
    """
    if batch_size <= 0:
        return []

    values: Sequence
    if isinstance(keywords, str) or keywords is None:
        values = [keywords] * batch_size
    elif isinstance(keywords, (list, tuple)):
        if len(keywords) == batch_size:
            values = list(keywords)
        elif batch_size == 1:
            values = [keywords]
        elif len(keywords) == 1:
            values = list(keywords) * batch_size
        elif len(keywords) > batch_size:
            values = list(keywords[:batch_size])
        else:
            values = list(keywords) + [keywords[-1]] * (batch_size - len(keywords))
    else:
        values = [keywords] * batch_size

    texts = []
    for value in values:
        parts = _flatten_keywords(value)
        texts.append(", ".join(parts) if parts else neutral_prompt)
    return texts


class FrozenCLIPEvidence(nn.Module):
    """Frozen CLIP prior for source-bound image-text evidence inside FTEM.

    CLIP is used only as a pretrained semantic alignment prior. It does not
    replace FTEM and it is intentionally kept outside this module's state_dict
    so old checkpoints stay compatible and new checkpoints do not store CLIP
    weights.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "same",
        use_token_evidence: bool = False,
        cache_text_features: bool = True,
        freeze: bool = True,
        cache_dir=None,
        local_files_only: bool = False,
        model_path=None,
    ):
        super().__init__()
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover - depends on optional package.
            raise ImportError(
                "FrozenCLIPEvidence requires transformers. Install with: "
                "pip install transformers ftfy regex tqdm"
            ) from exc

        load_name = model_path or model_name
        cache_key = (str(load_name), str(cache_dir))
        if cache_key in _CLIP_BACKBONE_CACHE:
            clip_model, clip_processor = _CLIP_BACKBONE_CACHE[cache_key]
        else:
            clip_model = CLIPModel.from_pretrained(load_name, cache_dir=cache_dir, local_files_only=local_files_only)
            clip_processor = CLIPProcessor.from_pretrained(load_name, cache_dir=cache_dir, local_files_only=local_files_only)
            _CLIP_BACKBONE_CACHE[cache_key] = (clip_model, clip_processor)
        if freeze:
            for param in clip_model.parameters():
                param.requires_grad = False
        clip_model.eval()

        # Bypass nn.Module registration: CLIP is a frozen prior, not a trainable
        # FTEM submodule and should not be saved in FG-MoA checkpoints.
        object.__setattr__(self, "_clip_model", clip_model)
        object.__setattr__(self, "_clip_processor", clip_processor)
        object.__setattr__(self, "_text_cache", {} if cache_text_features else None)

        self.model_name = model_name
        self.requested_device = None if device in (None, "", "same") else torch.device(device)
        self.use_token_evidence = bool(use_token_evidence)
        self.cache_text_features = bool(cache_text_features)
        self.freeze = bool(freeze)

        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if self.requested_device is not None:
            self._move_clip(self.requested_device)

    @property
    def clip_model(self):
        return self._clip_model

    @property
    def clip_processor(self):
        return self._clip_processor

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self._clip_model.eval()
        return self

    def _clip_device(self) -> torch.device:
        return next(self._clip_model.parameters()).device

    def _move_clip(self, device: torch.device) -> None:
        if self._clip_device() != device:
            self._clip_model.to(device)

    def _target_device(self, image: torch.Tensor) -> torch.device:
        if self.requested_device is not None:
            return self.requested_device
        return image.device

    def _to_rgb_tensor(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() == 3:
            image = image.unsqueeze(1) if image.shape[0] != 3 else image.unsqueeze(0)
        if image.dim() != 4:
            raise ValueError(f"CLIP evidence expects image tensor [B,C,H,W], got {tuple(image.shape)}")

        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        elif image.shape[1] > 3:
            image = image[:, :3]
        elif image.shape[1] != 3:
            image = image[:, :1].repeat(1, 3, 1, 1)
        return image

    def _preprocess_image(self, image: torch.Tensor, device: torch.device) -> torch.Tensor:
        image = self._to_rgb_tensor(image).to(device=device, dtype=torch.float32)

        # Training dataloaders normalize source images with ImageNet statistics.
        # Recover an approximate [0, 1] tensor only for the frozen CLIP branch.
        if float(image.detach().amin().cpu()) < -0.05 or float(image.detach().amax().cpu()) > 1.05:
            mean = self.imagenet_mean.to(device=device, dtype=image.dtype)
            std = self.imagenet_std.to(device=device, dtype=image.dtype)
            image = image * std + mean
        image = image.clamp(0.0, 1.0)

        image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
        mean = self.clip_mean.to(device=device, dtype=image.dtype)
        std = self.clip_std.to(device=device, dtype=image.dtype)
        return (image - mean) / std

    def _encode_text(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        cached = self._text_cache
        features: List[torch.Tensor] = [None for _ in texts]  # type: ignore[list-item]
        missing_indices = []
        missing_texts = []

        if cached is not None:
            for index, text in enumerate(texts):
                value = cached.get(text)
                if value is None:
                    missing_indices.append(index)
                    missing_texts.append(text)
                else:
                    features[index] = value.to(device=device, dtype=torch.float32)
        else:
            missing_indices = list(range(len(texts)))
            missing_texts = list(texts)

        if missing_texts:
            inputs = self._clip_processor(
                text=missing_texts,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            text_features = self._clip_model.get_text_features(**inputs).float()
            text_features = F.normalize(text_features, dim=-1)
            for local_index, batch_index in enumerate(missing_indices):
                feature = text_features[local_index]
                features[batch_index] = feature
                if cached is not None:
                    cached[texts[batch_index]] = feature.detach().cpu()

        return torch.stack(features, dim=0).to(device=device, dtype=torch.float32)

    def _encode_image(self, image: torch.Tensor, device: torch.device) -> torch.Tensor:
        pixel_values = self._preprocess_image(image, device)
        if self.use_token_evidence:
            outputs = self._clip_model.vision_model(pixel_values=pixel_values, return_dict=True)
            patch_features = outputs.last_hidden_state[:, 1:, :]
            patch_features = self._clip_model.visual_projection(patch_features).float()
            return F.normalize(patch_features, dim=-1)
        image_features = self._clip_model.get_image_features(pixel_values=pixel_values).float()
        return F.normalize(image_features, dim=-1)

    def _similarity(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        if image_features.dim() == 3:
            score = (image_features * text_features[:, None, :]).sum(dim=-1, keepdim=True)
        else:
            score = (image_features * text_features).sum(dim=-1).view(-1, 1, 1)
        return torch.sigmoid(score)

    @torch.no_grad()
    def score_keywords(self, image: torch.Tensor, keywords: Sequence[str]):
        """One source image against its candidates, using fusion preprocessing.

        Returns raw cosine scores and normalized keyword features; scores are
        not probabilities. This requires pooled, not patch-level, CLIP features.
        """
        if self.use_token_evidence:
            raise ValueError("Keyword screening requires pooled CLIP evidence")
        image = self._to_rgb_tensor(image)
        if image.shape[0] != 1:
            raise ValueError("score_keywords expects exactly one source image")
        device = self._target_device(image)
        self._move_clip(device)
        if not keywords:
            return (torch.empty(0, device=device),
                    torch.empty((0, self.clip_model.config.projection_dim), device=device))
        visual = self._encode_image(image, device)
        textual = self._encode_text(list(keywords), device)
        return (visual @ textual.T).squeeze(0), textual

    def forward(self, img_a, img_b, keywords_a, keywords_b):
        """
        Returns source-bound evidence for two source streams.

        evidence_a is computed only from (img_a, keywords_a), and evidence_b is
        computed only from (img_b, keywords_b). The two keyword streams are never
        concatenated into a global prompt.
        """
        if img_a is None or img_b is None:
            return None, None

        device = self._target_device(img_a)
        self._move_clip(device)
        self._clip_model.eval()

        batch_a = int(img_a.shape[0])
        batch_b = int(img_b.shape[0])
        texts_a = keyword_streams_to_texts(keywords_a, batch_a)
        texts_b = keyword_streams_to_texts(keywords_b, batch_b)

        with torch.no_grad():
            image_a = self._encode_image(img_a, device)
            image_b = self._encode_image(img_b, device)
            text_a = self._encode_text(texts_a, device)
            text_b = self._encode_text(texts_b, device)
            evidence_a = self._similarity(image_a, text_a)
            evidence_b = self._similarity(image_b, text_b)
        return evidence_a.detach(), evidence_b.detach()
