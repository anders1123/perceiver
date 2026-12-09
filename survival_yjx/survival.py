import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from src.training.losses import build_loss, resolve_loss_config

from core.base_task import BaseLightningTask
from src.evaluation.metrics.survival import (
	aggregate_survival_records,
	calculate_survival_metrics_from_records,
	survival_records_from_logits,
	validate_survival_targets,
)
from src.evaluation.predictions import gather_records, write_records_csv
from utils.output_paths import experiment_group_dir


def _load_task_runtime_config(config_path: str):
	if not config_path:
		return {}
	path = Path(config_path)
	if not path.is_absolute():
		path = Path.cwd() / path
	with path.open("r", encoding="utf-8") as f:
		return yaml.safe_load(f) or {}


class SurvivalTask(BaseLightningTask):
	def __init__(self, model_pack, args: Any):
		super().__init__(args)
		self.backbone = model_pack.model
		self.head = model_pack.head
		task_config = _load_task_runtime_config(getattr(args.task, "config", ""))
		loss_config = getattr(args, "loss", None)
		if loss_config is None:
			loss_config = task_config.get("loss", {}) or {"config": "configs/losses/discrete_time_survival.yaml"}
		prediction_config = task_config.get("prediction", {}) or {}
		self.loss_config = resolve_loss_config(loss_config)
		self.auxiliary_loss_weights = {
			name: float(config.get("weight", 1.0))
			for name, config in (self.loss_config.get("auxiliary_losses", {}) or {}).items()
		}
		loss_name = str(self.loss_config.get("name", "discrete_time_survival")).strip().lower()
		self.loss_type = {"cox_survival": "cox", "discrete_time_survival": "discrete_time"}.get(loss_name, loss_name)
		self.loss_fn = build_loss(self.loss_config, context={"task_type": "survival"})
		self.risk_mode = str(prediction_config.get("risk_mode", "raw" if self.loss_type == "cox" else "discrete_hazard"))
		self.aggregation = str(prediction_config.get("aggregation", "sample_first"))

		if args.task.protocol == "linear_probe":
			self.freeze_backbone()
		elif args.task.protocol == "finetune":
			self.unfreeze_backbone()

		self.validation_step_outputs = []
		self.test_step_outputs = []

	def freeze_backbone(self):
		if self.backbone is None:
			return
		if hasattr(self.backbone, "freeze"):
			self.backbone.freeze()
			return
		for p in self.backbone.parameters():
			p.requires_grad = False

	def unfreeze_backbone(self):
		if self.backbone is None:
			return
		if hasattr(self.backbone, "unfreeze"):
			self.backbone.unfreeze()
			return
		for p in self.backbone.parameters():
			p.requires_grad = True

	def _set_backbone_eval_for_linear_probe(self):
		if self.backbone is not None and self.args.task.protocol == "linear_probe":
			self.backbone.eval()

	def _call_image_encoder(self, batch):
		if hasattr(self.backbone, "encode_image"):
			return self.backbone.encode_image(batch)
		if hasattr(self.backbone, "forward_image"):
			return self.backbone.forward_image(batch)
		return self.backbone(batch["image"])

	def _encode(self, batch):
		x = batch["image"]
		mask = batch.get("mask")
		extras = {}
		if self.backbone is None:
			return x, mask, extras
		self._set_backbone_eval_for_linear_probe()
		if self.args.task.protocol == "linear_probe":
			with torch.no_grad():
				features = self._call_image_encoder(batch)
		else:
			features = self._call_image_encoder(batch)
		if isinstance(features, dict):
			mask = features.get("mask", mask)
			extras = {
				key: value
				for key, value in features.items()
				if key not in ("features", "image_features", "mask")
			}
			features = features.get("features", features.get("image_features"))
		elif isinstance(features, tuple):
			features, *rest = features
			if rest:
				mask = rest[0]
		return features, mask, extras

	def forward(self, batch):
		features, mask, _ = self._encode(batch)
		return self.head(features, mask)

	def _auxiliary_loss(self, extras: dict, stage: str, batch_size: int):
		aux_losses = extras.get("aux_losses", {}) or {}
		if not aux_losses or not self.auxiliary_loss_weights:
			return None
		total = None
		for name, value in aux_losses.items():
			weight = self.auxiliary_loss_weights.get(name)
			if weight is None or weight == 0:
				continue
			weighted = value * weight
			total = weighted if total is None else total + weighted
			self.log(
				f"{stage}_{name.replace('.', '/')}",
				value.detach(),
				batch_size=batch_size,
				sync_dist=True,
				prog_bar=False,
				on_step=stage == "train",
				on_epoch=True,
			)
		return total

	def _step_outputs(self, logits, batch):
		event = batch["event"].float().view(-1)
		time = batch["time"].float().view(-1)
		time_bin = batch.get("time_bin")
		if time_bin is not None:
			time_bin = time_bin.long().view(-1)
		if self.loss_type == "cox":
			validate_survival_targets(time, event)
			loss = self.loss_fn(logits, time, event)
		elif self.loss_type == "discrete_time":
			if time_bin is None:
				raise KeyError("Discrete-time survival loss requires batch['time_bin'].")
			validate_survival_targets(time, event, time_bin, logits.shape[1])
			loss = self.loss_fn(logits, event, time_bin)
		else:
			raise ValueError(f"Unknown survival loss type: {self.loss_type}")
		return loss, {
			"time": time.detach(),
			"event": event.detach(),
			"time_bin": time_bin.detach() if time_bin is not None else None,
			"logits": logits.detach(),
			"sample_ids": self._sample_ids(batch, int(event.shape[0])),
			"patient_ids": self._patient_ids(batch, int(event.shape[0])),
		}

	@staticmethod
	def _sample_ids(batch, batch_size: int):
		sample_ids = batch.get("sample_id")
		if sample_ids is None:
			return [str(index) for index in range(batch_size)]
		return [str(sample_id) for sample_id in sample_ids]

	@staticmethod
	def _patient_ids(batch, batch_size: int):
		patient_ids = batch.get("patient_id")
		if patient_ids is None:
			return None
		if len(patient_ids) != batch_size:
			raise ValueError("Number of patient ids does not match survival batch size.")
		return [str(patient_id) for patient_id in patient_ids]

	def _gather_records_for_metrics(self, outputs):
		records = []
		for output in outputs:
			records.extend(
				survival_records_from_logits(
					output["sample_ids"],
					output["logits"],
					output["time"],
					output["event"],
					output["time_bin"],
					patient_ids=output.get("patient_ids"),
					risk_mode=self.risk_mode,
				)
			)
		records = gather_records(records)
		return aggregate_survival_records(records, aggregation=self.aggregation)

	@staticmethod
	def _prediction_fieldnames(records):
		logit_keys = sorted(
			[key for key in records[0] if key.startswith("logit_")],
			key=lambda key: int(key.split("_", 1)[1]),
		)
		fieldnames = ["sample_id"]
		if "patient_id" in records[0]:
			fieldnames.append("patient_id")
		fieldnames.extend(["time", "event"])
		if "time_bin" in records[0]:
			fieldnames.append("time_bin")
		fieldnames.extend(["risk", *logit_keys])
		return fieldnames

	def _write_evaluation_outputs(self, split, records, result_dict):
		result_dir = getattr(getattr(self.args, "logging", None), "result_dir", None)
		if not result_dir or not self.trainer.is_global_zero:
			return
		metrics_dir = experiment_group_dir(self.args, kind="metrics")
		os.makedirs(metrics_dir, exist_ok=True)
		write_records_csv(
			os.path.join(metrics_dir, f"{split}_predictions.csv"),
			records,
			fieldnames=self._prediction_fieldnames(records),
		)
		with open(os.path.join(metrics_dir, f"{split}_metrics.json"), "w", encoding="utf-8") as f:
			json.dump(result_dict, f, indent=4, ensure_ascii=False)

	def training_step(self, batch):
		features, mask, extras = self._encode(batch)
		logits = self.head(features, mask)
		task_loss, _ = self._step_outputs(logits, batch)
		batch_size = int(batch["event"].shape[0])
		aux_loss = self._auxiliary_loss(extras, "train", batch_size)
		loss = task_loss if aux_loss is None else task_loss + aux_loss
		self.log("train_task_loss", task_loss, batch_size=batch_size, sync_dist=True, prog_bar=False, on_step=True, on_epoch=True)
		self.log("train_loss", loss, batch_size=batch_size, sync_dist=True, prog_bar=True, on_step=True, on_epoch=True)
		if self.trainer.optimizers:
			lr = self.trainer.optimizers[0].param_groups[0]["lr"]
			self.log("lr", lr, sync_dist=True, prog_bar=True, on_step=True, on_epoch=False)
		return loss

	@torch.no_grad()
	def validation_step(self, batch):
		logits = self.forward(batch)
		loss, output = self._step_outputs(logits, batch)
		self.log("val_loss", loss, batch_size=int(batch["event"].shape[0]), sync_dist=True, prog_bar=True, on_step=False, on_epoch=True)
		self.validation_step_outputs.append(output)
		return loss

	@torch.no_grad()
	def on_validation_epoch_end(self):
		records, duplicate_count = self._gather_records_for_metrics(self.validation_step_outputs)
		if not records:
			self.validation_step_outputs.clear()
			return
		result_dict = calculate_survival_metrics_from_records(records, duplicate_count=duplicate_count)
		self.log("val_c_index", result_dict["c_index"], sync_dist=False, prog_bar=True)
		self._write_evaluation_outputs("val", records, result_dict)
		self.validation_step_outputs.clear()

	@torch.no_grad()
	def test_step(self, batch):
		logits = self.forward(batch)
		loss, output = self._step_outputs(logits, batch)
		self.log("test_loss", loss, batch_size=int(batch["event"].shape[0]), sync_dist=True, prog_bar=True, on_step=False, on_epoch=True)
		self.test_step_outputs.append(output)
		return loss

	@torch.no_grad()
	def on_test_epoch_end(self):
		records, duplicate_count = self._gather_records_for_metrics(self.test_step_outputs)
		if not records:
			self.test_step_outputs.clear()
			return
		result_dict = calculate_survival_metrics_from_records(records, duplicate_count=duplicate_count)
		for key, value in result_dict.items():
			self.log(f"test_{key}", value, sync_dist=False, prog_bar=key == "c_index")

		self._write_evaluation_outputs("test", records, result_dict)
		self.test_step_outputs.clear()
