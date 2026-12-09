from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def risk_from_logits(logits, risk_mode: str = "discrete_hazard"):
	logits = logits.float()
	if risk_mode == "raw":
		return logits.view(logits.shape[0], -1)[:, 0]
	if risk_mode != "discrete_hazard":
		raise ValueError(f"Unknown survival risk_mode: {risk_mode}")
	hazards = torch.sigmoid(logits)
	survival = torch.cumprod(1 - hazards, dim=1)
	return -torch.sum(survival, dim=1)


def validate_survival_targets(time, event, time_bin=None, num_bins: Optional[int] = None) -> None:
	if not torch.isfinite(time.float()).all():
		raise ValueError("Survival time contains non-finite values.")
	if (time.float() < 0).any():
		raise ValueError("Survival time must be non-negative.")
	if not torch.all((event == 0) | (event == 1)):
		raise ValueError("Survival event must be binary: 1 means event occurred, 0 means censored.")
	if time_bin is None or num_bins is None:
		return
	if (time_bin.long() < 0).any() or (time_bin.long() >= int(num_bins)).any():
		raise ValueError(f"Survival time_bin must be in [0, {int(num_bins) - 1}].")


def survival_records_from_logits(
	sample_ids,
	logits,
	time,
	event,
	time_bin=None,
	patient_ids: Optional[Sequence[str]] = None,
	risk_mode: str = "discrete_hazard",
) -> List[Dict[str, Any]]:
	logits = logits.detach().cpu().float()
	risk = risk_from_logits(logits, risk_mode=risk_mode).detach().cpu().float()
	time = time.detach().cpu().float().view(-1)
	event = event.detach().cpu().long().view(-1)
	if time_bin is not None:
		time_bin = time_bin.detach().cpu().long().view(-1)
	if len(sample_ids) != int(time.shape[0]):
		raise ValueError("Number of sample ids does not match survival batch size.")
	if patient_ids is not None and len(patient_ids) != int(time.shape[0]):
		raise ValueError("Number of patient ids does not match survival batch size.")

	records = []
	logits_2d = logits.view(logits.shape[0], -1)
	for index, sample_id in enumerate(sample_ids):
		record = {
			"sample_id": str(sample_id),
			"time": float(time[index].item()),
			"event": int(event[index].item()),
			"risk": float(risk[index].item()),
		}
		if time_bin is not None:
			record["time_bin"] = int(time_bin[index].item())
		if patient_ids is not None:
			record["patient_id"] = str(patient_ids[index])
		for logit_idx in range(logits_2d.shape[1]):
			record[f"logit_{logit_idx}"] = float(logits_2d[index, logit_idx].item())
		records.append(record)
	return records


def aggregate_survival_records(records: Sequence[Dict[str, Any]], aggregation: str = "sample_first") -> Tuple[List[Dict[str, Any]], int]:
	if aggregation in ("none", None):
		return list(records), 0
	if aggregation == "sample_first":
		from src.evaluation.predictions import deduplicate_records

		return deduplicate_records(records, target_keys=("time", "event", "time_bin"))
	if aggregation != "patient_max_risk":
		raise ValueError(f"Unknown survival aggregation: {aggregation}")

	seen: Dict[str, Dict[str, Any]] = {}
	duplicates = 0
	for record in records:
		patient_id = record.get("patient_id") or record.get("sample_id")
		if patient_id is None or patient_id == "":
			raise ValueError("Survival record is missing patient_id/sample_id for patient_max_risk aggregation.")
		patient_id = str(patient_id)
		previous = seen.get(patient_id)
		if previous is None:
			item = dict(record)
			item["patient_id"] = patient_id
			seen[patient_id] = item
			continue

		duplicates += 1
		for target_key in ("time", "event", "time_bin"):
			if target_key in previous and target_key in record and previous[target_key] != record[target_key]:
				raise ValueError(
					f"Conflicting {target_key!r} for duplicate patient_id={patient_id!r}: "
					f"{previous[target_key]!r} vs {record[target_key]!r}"
				)
		if float(record["risk"]) > float(previous["risk"]):
			item = dict(record)
			item["patient_id"] = patient_id
			seen[patient_id] = item
	return list(seen.values()), duplicates


def calculate_survival_metrics_from_records(records, duplicate_count: int = 0) -> Dict[str, float]:
	if not records:
		raise ValueError("No survival records were provided.")
	time = np.asarray([record["time"] for record in records], dtype=np.float64)
	event = np.asarray([record["event"] for record in records], dtype=np.int64)
	risk = np.asarray([record["risk"] for record in records], dtype=np.float64)
	if not np.isin(event, [0, 1]).all():
		raise ValueError("Survival event must be binary in prediction records.")

	if int(event.sum()) == 0:
		c_index = float("nan")
	else:
		from sksurv.metrics import concordance_index_censored

		c_index = float(concordance_index_censored(event.astype(bool), time, risk)[0])
	return {
		"c_index": c_index,
		"event_count": int(event.sum()),
		"case_count": int(event.shape[0]),
		"duplicate_count": int(duplicate_count),
	}
