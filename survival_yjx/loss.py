from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from torch import nn
import yaml


def discrete_time_survival_loss(
    logits: torch.Tensor,
    event: torch.Tensor,
    time_bin: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-7,
    reduction: str = "sum",
) -> torch.Tensor:
    h = logits.float()
    y = time_bin.long().view(-1, 1)
    c = (1 - event.long()).view(-1, 1)

    hazards = torch.sigmoid(h)
    survival = torch.cumprod(1 - hazards, dim=1)
    survival_padded = torch.cat([torch.ones_like(c), survival], dim=1)

    s_prev = torch.gather(survival_padded, dim=1, index=y).clamp(min=eps)
    h_this = torch.gather(hazards, dim=1, index=y).clamp(min=eps)
    s_this = torch.gather(survival_padded, dim=1, index=y + 1).clamp(min=eps)

    uncensored_loss = -(1 - c) * (torch.log(s_prev) + torch.log(h_this))
    censored_loss = -c * torch.log(s_this)
    negative_log_likelihood = censored_loss + uncensored_loss
    loss = (1 - alpha) * negative_log_likelihood + alpha * uncensored_loss

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Bad input for reduction: {reduction}")


def cox_survival_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    risk = risk.float().view(-1)
    time = time.float().view(-1)
    event = event.float().view(-1)
    if int(event.sum().item()) == 0:
        return risk.sum() * 0

    risk_set = time.view(1, -1) >= time.view(-1, 1)
    log_risk_set = torch.logsumexp(risk.view(1, -1).masked_fill(~risk_set, float("-inf")), dim=1)
    return -((risk - log_risk_set) * event).mean()


def _to_plain(value: Any):
    if isinstance(value, Mapping):
        return {key: _to_plain(item) for key, item in value.items()}
    if hasattr(value, "items"):
        return {key: _to_plain(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {
            key: _to_plain(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _as_dict(value: Any) -> dict:
    converted = _to_plain(value)
    return converted if isinstance(converted, dict) else {}


def _deep_update(base: dict, override: Optional[Mapping]) -> dict:
    if not override:
        return base
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_yaml_config(config_path: Optional[str]) -> dict:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _labels_from_context(context: Mapping) -> np.ndarray:
    train_dataset = context.get("train_dataset")
    if train_dataset is None or not hasattr(train_dataset, "get_sampling_labels"):
        raise ValueError("class_weight.mode inverse_frequency requires train_dataset.get_sampling_labels().")
    labels = np.asarray(train_dataset.get_sampling_labels(), dtype=np.int64).reshape(-1)
    if labels.size == 0:
        raise ValueError("Cannot build inverse-frequency class weights from an empty train dataset.")
    return labels


def _build_class_weight(class_weight_config: Mapping, context: Mapping) -> torch.Tensor | None:
    mode = str(class_weight_config.get("mode", "none")).strip().lower()
    if mode in ("none", "null", ""):
        return None
    if mode == "inverse_frequency":
        num_classes = context.get("num_classes")
        if num_classes is None:
            raise ValueError("class_weight.mode inverse_frequency requires context num_classes.")
        num_classes = int(num_classes)
        labels = _labels_from_context(context)
        counts = np.bincount(labels, minlength=num_classes).astype(np.float64)[:num_classes]
        if np.any(counts <= 0):
            missing = np.where(counts <= 0)[0].tolist()
            raise ValueError(f"Cannot build inverse-frequency class weights; missing classes in train split: {missing}")
        total = float(counts.sum())
        weights = total / (float(num_classes) * counts)
        return torch.as_tensor(weights, dtype=torch.float32)
    raise ValueError(f"Unsupported class_weight mode: {mode}")


def build_cross_entropy_loss(loss_config: Mapping, context: Mapping) -> nn.Module:
    kwargs = dict(loss_config.get("kwargs", {}) or {})
    class_weight = _build_class_weight(loss_config.get("class_weight", {}) or {}, context)
    if class_weight is not None:
        kwargs["weight"] = class_weight
    return nn.CrossEntropyLoss(**kwargs)


def build_discrete_time_survival_loss(loss_config: Mapping, context: Mapping) -> Callable:
    kwargs = dict(loss_config.get("kwargs", {}) or {})
    return partial(discrete_time_survival_loss, **kwargs) if kwargs else discrete_time_survival_loss


def build_cox_survival_loss(loss_config: Mapping, context: Mapping) -> Callable:
    kwargs = dict(loss_config.get("kwargs", {}) or {})
    return partial(cox_survival_loss, **kwargs) if kwargs else cox_survival_loss


LOSS_REGISTRY = {
    "cross_entropy": build_cross_entropy_loss,
    "discrete_time_survival": build_discrete_time_survival_loss,
    "cox_survival": build_cox_survival_loss,
}


def build_loss(loss_config: Mapping, context: Optional[Mapping] = None):
    config = _as_dict(loss_config)
    context = dict(context or {})
    name = str(config.get("name", "")).strip().lower()
    if not name:
        raise ValueError("Loss config is missing required field name.")
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: {name}")
    config["name"] = name
    return LOSS_REGISTRY[name](config, context)


def resolve_loss_config(loss_cfg: Any) -> dict:
    cfg = _as_dict(loss_cfg)
    config = _load_yaml_config(cfg.get("config"))
    override = deepcopy({key: value for key, value in cfg.items() if key != "config"})
    return _deep_update(config, override)


def build_loss_from_args(args: Any, context: Optional[Mapping] = None):
    loss_cfg = getattr(args, "loss", None)
    config = resolve_loss_config(loss_cfg)
    return build_loss(config, context=context)
