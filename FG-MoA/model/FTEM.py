import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clip_evidence import FrozenCLIPEvidence


SOURCE_TYPE_TO_ID = {
    "visible": 0,
    "infrared": 1,
    "over_exposure": 2,
    "under_exposure": 3,
    "far_focus": 4,
    "near_focus": 5,
    "unknown": 6,
}


TASK_DEFAULT_SOURCE_TYPES = {
    0: ("visible", "infrared"),
    1: ("over_exposure", "under_exposure"),
    2: ("far_focus", "near_focus"),
}


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split("||") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _cfg_get(config, section, key, default):
    value = config.get(section, {}) if isinstance(config, dict) else {}
    if isinstance(value, dict):
        return value.get(key, default)
    return default


def _batch_values(info, key, batch_size, default):
    if not isinstance(info, dict) or key not in info:
        return [default for _ in range(batch_size)]
    value = info[key]
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, str):
        return [value for _ in range(batch_size)]
    if isinstance(value, (list, tuple)):
        values = list(value)
        if len(values) == batch_size:
            return values
        if len(values) == 1:
            return values * batch_size
        if len(values) > 1 and batch_size % len(values) == 0:
            repeat = batch_size // len(values)
            return [item for item in values for _ in range(repeat)]
        if len(values) > batch_size:
            return values[:batch_size]
        return values + [values[-1] if values else default] * (batch_size - len(values))
    return [value for _ in range(batch_size)]


def _task_ids(info, task_index, batch_size, device):
    if torch.is_tensor(task_index):
        ids = task_index.detach().to(device=device, dtype=torch.long).view(-1)
    else:
        ids = torch.tensor([int(task_index)], device=device, dtype=torch.long)
    if ids.numel() == 1:
        ids = ids.repeat(batch_size)
    elif ids.numel() != batch_size:
        ids = ids[:batch_size]
    return ids.clamp(min=0, max=2)


class SourceBoundFTEM(nn.Module):
    """Source-bound fragmented text evidence module.

    The text encoder is expected to be frozen outside this module. During normal
    training this module reads cached text features. It trains only the visual
    projection, evidence gate, output projection, and task/source embeddings.
    """

    def __init__(self, feature_dim, config):
        super().__init__()
        self.feature_dim = feature_dim
        self.text_dim = int(_cfg_get(config, "ftem", "text_dim", 512))
        self.hidden_dim = int(_cfg_get(config, "ftem", "hidden_dim", 256))
        self.task_embed_dim = int(_cfg_get(config, "ftem", "task_embed_dim", 16))
        self.source_embed_dim = int(_cfg_get(config, "ftem", "source_embed_dim", 16))
        self.temperature = float(_cfg_get(config, "ftem", "temperature", 10.0))
        self.evidence_mode = str(_cfg_get(config, "ftem", "evidence_mode", "logsumexp"))
        self.bind_loss_weight = float(_cfg_get(config, "ftem", "bind_loss_weight", 0.05))
        self.tv_loss_weight = float(_cfg_get(config, "ftem", "tv_loss_weight", 0.01))
        self.bind_margin = float(_cfg_get(config, "ftem", "bind_margin", 0.1))
        self.use_clip_evidence = bool(_cfg_get(config, "ftem", "use_clip_evidence", False))
        self.clip_evidence_weight = float(_cfg_get(config, "ftem", "clip_evidence_weight", 1.0))
        lambda_init = float(_cfg_get(config, "ftem", "lambda_init", 0.1))
        lambda_init = min(max(lambda_init, 1e-4), 1 - 1e-4)

        self.visual_proj = nn.Linear(feature_dim, self.text_dim)
        self.task_embedding = nn.Embedding(3, self.task_embed_dim)
        self.source_embedding = nn.Embedding(len(SOURCE_TYPE_TO_ID), self.source_embed_dim)

        gate_dim = 2 * feature_dim + 3 + self.task_embed_dim + 2 * self.source_embed_dim
        self.gate = nn.Sequential(
            nn.LayerNorm(gate_dim),
            nn.Linear(gate_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 2),
        )
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.lambda_logit = nn.Parameter(torch.tensor(math.log(lambda_init / (1 - lambda_init))))

        self.text_bank = torch.load(
            config["ftem"]["text_feature_cache"], map_location="cpu", weights_only=True
        )
        if self.use_clip_evidence:
            self.clip_evidence = FrozenCLIPEvidence(
                model_name=str(_cfg_get(config, "ftem", "clip_model_name", "openai/clip-vit-base-patch32")),
                device=str(_cfg_get(config, "ftem", "clip_device", "same")),
                use_token_evidence=bool(_cfg_get(config, "ftem", "clip_use_token_evidence", False)),
                cache_text_features=bool(_cfg_get(config, "ftem", "clip_cache_text_features", True)),
                freeze=bool(_cfg_get(config, "ftem", "clip_freeze", True)),
            )
        else:
            self.clip_evidence = None

    def _source_type_ids(self, info, task_ids, batch_size, source_id, device):
        default_types = [TASK_DEFAULT_SOURCE_TYPES[int(t.item())][source_id - 1] for t in task_ids]
        values = _batch_values(info, f"source{source_id}_type", batch_size, None)
        ids = []
        for value, default_type in zip(values, default_types):
            source_type = str(value) if value is not None else default_type
            ids.append(SOURCE_TYPE_TO_ID.get(source_type, SOURCE_TYPE_TO_ID["unknown"]))
        return torch.tensor(ids, device=device, dtype=torch.long)

    def _keywords(self, info, batch_size, source_id):
        values = _batch_values(info, f"source{source_id}_keywords", batch_size, "")
        return [_as_list(value) for value in values]

    def _text_features(self, info, batch_size, source_id, device):
        sample_ids = _batch_values(info, "sample_id", batch_size, "")
        keyword_batch = self._keywords(info, batch_size, source_id)
        features = []
        for sample_id, keywords in zip(sample_ids, keyword_batch):
            item = self.text_bank[sample_id]
            if item[f"source{source_id}_keywords"] != keywords:
                raise ValueError(f"{sample_id}: keywords differ from the CLIP feature cache")
            feature = item[f"source{source_id}_text_features"]
            if feature.shape != (len(keywords), self.text_dim):
                raise ValueError(f"{sample_id}: invalid CLIP feature shape {tuple(feature.shape)}")
            features.append(F.normalize(feature.to(device=device, dtype=torch.float32), dim=-1))

        max_len = max(1, max(feature.shape[0] for feature in features))
        padded = torch.zeros(batch_size, max_len, self.text_dim, device=device, dtype=torch.float32)
        mask = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
        for i, feature in enumerate(features):
            n = feature.shape[0]
            padded[i, :n] = feature
            mask[i, :n] = True
        return padded, mask

    def _evidence(self, visual_tokens, text_features, text_mask):
        visual_tokens = F.normalize(self.visual_proj(visual_tokens.float()), dim=-1)
        text_features = F.normalize(text_features.float(), dim=-1)
        sim = torch.einsum("blc,bnc->bln", visual_tokens, text_features)
        sim = sim.masked_fill(~text_mask[:, None, :], -1e4)

        if self.evidence_mode == "mean":
            denom = text_mask.sum(dim=-1).clamp(min=1).view(-1, 1, 1)
            evidence = (sim.masked_fill(~text_mask[:, None, :], 0.0).sum(dim=-1, keepdim=True) / denom)
        elif self.evidence_mode == "max":
            evidence = sim.max(dim=-1, keepdim=True).values
        else:
            evidence = torch.logsumexp(self.temperature * sim, dim=-1, keepdim=True) / self.temperature

        mean = evidence.mean(dim=1, keepdim=True)
        std = evidence.std(dim=1, keepdim=True).clamp(min=1e-6)
        evidence = (evidence - mean) / std
        evidence = evidence * text_mask.any(dim=-1).view(-1, 1, 1).to(evidence.dtype)
        return evidence, visual_tokens

    def _pooled_score(self, visual_tokens, text_features, text_mask):
        pooled_visual = F.normalize(visual_tokens.mean(dim=1), dim=-1)
        denom = text_mask.sum(dim=-1).clamp(min=1).view(-1, 1)
        pooled_text = text_features.masked_fill(~text_mask[:, :, None], 0.0).sum(dim=1) / denom
        pooled_text = F.normalize(pooled_text, dim=-1)
        return (pooled_visual * pooled_text).sum(dim=-1)

    def _tv_loss(self, evidence, H, W):
        if evidence.shape[1] != H * W:
            return evidence.new_tensor(0.0)
        evidence = evidence.view(evidence.shape[0], H, W, 1)
        loss_h = torch.abs(evidence[:, 1:, :, :] - evidence[:, :-1, :, :]).mean()
        loss_w = torch.abs(evidence[:, :, 1:, :] - evidence[:, :, :-1, :]).mean()
        return loss_h + loss_w

    def _match_feature_batch(self, evidence, target_batch):
        if evidence is None or evidence.shape[0] == target_batch:
            return evidence
        source_batch = evidence.shape[0]
        if source_batch == 1:
            return evidence.expand(target_batch, *evidence.shape[1:])
        if target_batch % source_batch == 0:
            return evidence.repeat_interleave(target_batch // source_batch, dim=0)
        if source_batch > target_batch:
            return evidence[:target_batch]
        repeats = int(math.ceil(target_batch / float(source_batch)))
        return evidence.repeat_interleave(repeats, dim=0)[:target_batch]

    def _resize_token_evidence(self, evidence, seq_len, H=None, W=None):
        if evidence is None:
            return None
        if evidence.dim() == 1:
            evidence = evidence.view(-1, 1, 1)
        elif evidence.dim() == 2:
            evidence = evidence.unsqueeze(-1)
        elif evidence.dim() == 4:
            if H is not None and W is not None:
                evidence = F.interpolate(evidence.float(), size=(int(H), int(W)), mode="bilinear", align_corners=False)
                evidence = evidence.flatten(2).transpose(1, 2)
            else:
                evidence = evidence.flatten(2).mean(dim=-1, keepdim=True).unsqueeze(1)

        if evidence.dim() != 3:
            return evidence.view(evidence.shape[0], 1, 1)

        if evidence.shape[1] in (1, seq_len):
            return evidence

        token_count = evidence.shape[1]
        grid = int(math.sqrt(token_count))
        if H is not None and W is not None and grid * grid == token_count:
            evidence_map = evidence.transpose(1, 2).view(evidence.shape[0], 1, grid, grid)
            evidence_map = F.interpolate(evidence_map.float(), size=(int(H), int(W)), mode="bilinear", align_corners=False)
            return evidence_map.flatten(2).transpose(1, 2)
        return evidence.mean(dim=1, keepdim=True)

    def _apply_clip_evidence(self, features, evidence, H=None, W=None):
        if evidence is None:
            return features
        evidence = self._match_feature_batch(evidence, features.shape[0])
        evidence = self._resize_token_evidence(evidence, features.shape[1], H=H, W=W)
        evidence = evidence.to(device=features.device, dtype=features.dtype)
        return features + self.clip_evidence_weight * evidence * features

    def forward(self, f1, f2, keyword_info, task_index=0, H=None, W=None, img1=None, img2=None):
        batch_size, seq_len, _ = f1.shape
        device = f1.device
        task_ids = _task_ids(keyword_info, task_index, batch_size, device)

        clip_e1 = None
        clip_e2 = None
        if self.clip_evidence is not None and img1 is not None and img2 is not None:
            clip_keywords1 = self._keywords(keyword_info, int(img1.shape[0]), 1)
            clip_keywords2 = self._keywords(keyword_info, int(img2.shape[0]), 2)
            clip_e1, clip_e2 = self.clip_evidence(img1, img2, clip_keywords1, clip_keywords2)
            valid1 = torch.tensor([bool(x) for x in clip_keywords1], device=clip_e1.device).view(-1, 1, 1)
            valid2 = torch.tensor([bool(x) for x in clip_keywords2], device=clip_e2.device).view(-1, 1, 1)
            clip_e1 = clip_e1 * valid1
            clip_e2 = clip_e2 * valid2
            f1 = self._apply_clip_evidence(f1, clip_e1, H=H, W=W)
            f2 = self._apply_clip_evidence(f2, clip_e2, H=H, W=W)

        text1, mask1 = self._text_features(keyword_info, batch_size, 1, device)
        text2, mask2 = self._text_features(keyword_info, batch_size, 2, device)
        e1, v1 = self._evidence(f1, text1, mask1)
        e2, v2 = self._evidence(f2, text2, mask2)

        source1_ids = self._source_type_ids(keyword_info, task_ids, batch_size, 1, device)
        source2_ids = self._source_type_ids(keyword_info, task_ids, batch_size, 2, device)
        task_embed = self.task_embedding(task_ids).unsqueeze(1).expand(-1, seq_len, -1)
        src1_embed = self.source_embedding(source1_ids).unsqueeze(1).expand(-1, seq_len, -1)
        src2_embed = self.source_embedding(source2_ids).unsqueeze(1).expand(-1, seq_len, -1)

        gate_input = torch.cat([f1.float(), f2.float(), e1, e2, e1 - e2, task_embed, src1_embed, src2_embed], dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1)
        a1 = weights[..., 0:1]
        a2 = weights[..., 1:2]

        base = f1.float() + f2.float()
        weighted = a1 * f1.float() + a2 * f2.float()
        lambda_ftem = torch.sigmoid(self.lambda_logit)
        fused = base + lambda_ftem * self.out_proj(weighted - 0.5 * base)

        score11 = self._pooled_score(v1, text1, mask1)
        score12 = self._pooled_score(v1, text2, mask2)
        score22 = self._pooled_score(v2, text2, mask2)
        score21 = self._pooled_score(v2, text1, mask1)
        valid_pair = (mask1.any(dim=-1) & mask2.any(dim=-1)).float()
        bind_loss = (F.relu(self.bind_margin - score11 + score12) * valid_pair).sum() / valid_pair.sum().clamp(min=1)
        bind_loss = bind_loss + (F.relu(self.bind_margin - score22 + score21) * valid_pair).sum() / valid_pair.sum().clamp(min=1)

        if H is None or W is None:
            tv_loss = fused.new_tensor(0.0)
        else:
            tv_loss = self._tv_loss(e1, int(H), int(W)) + self._tv_loss(e2, int(H), int(W))
        loss = self.bind_loss_weight * bind_loss + self.tv_loss_weight * tv_loss
        return fused.to(dtype=f1.dtype), loss
