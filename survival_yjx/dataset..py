"""Patient-bag dataset for discrete-time survival baselines.

This dataset is intentionally separate from ``patient_survival_dataset.py``.
``PatientSurvivalDataset`` preserves a patient -> specimen -> WSI hierarchy for
models that consume a WSI axis.  This dataset instead follows the PTCMIL/PIBD
survival baseline convention: one training item per patient, made by
concatenating the patch features from every slide of that patient into one bag.

Expected JSONL location:
``data/<dataset>/survival_prediction/<endpoint>/<encoder>/patient/<seed>/``.
Each item must contain ``patient_id``, ``time``, ``event``, ``time_bin``, and
the generated ``specimens[].slides[]`` entries with feature paths.
"""

import os
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from core.base_dataset import Base_Slide_Dataset


def patient_bag_survival_collate_fn(instances: Sequence[Dict]):
    """Pad variable-length patient bags to ``[B, max_patches, D]``.

    Every instance is already one patient.  No slide-level risk aggregation is
    performed during evaluation; each patient therefore contributes exactly one
    loss and one survival prediction.
    """
    instances = [instance for instance in instances if instance is not None]
    if not instances:
        return None

    images = [instance["image"] for instance in instances]
    coords = [instance.get("coord") for instance in instances]
    lengths = torch.tensor([int(image.shape[0]) for image in images], dtype=torch.long)
    padded_images = pad_sequence(images, batch_first=True, padding_value=0)
    max_len = int(padded_images.shape[1])
    mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)

    padded_coords = None
    if any(coord is not None for coord in coords):
        coord_dim = next(int(coord.shape[-1]) for coord in coords if coord is not None)
        coord_dtype = next(coord.dtype for coord in coords if coord is not None)
        coord_sequences = [
            coord if coord is not None else torch.zeros((int(image.shape[0]), coord_dim), dtype=coord_dtype)
            for image, coord in zip(images, coords)
        ]
        padded_coords = pad_sequence(coord_sequences, batch_first=True, padding_value=0)

    patient_ids = [str(instance["patient_id"]) for instance in instances]
    return {
        "image": padded_images,
        "coord": padded_coords,
        "lengths": lengths,
        "mask": mask,
        "time": torch.tensor([float(instance["time"]) for instance in instances], dtype=torch.float32),
        "event": torch.tensor([int(instance["event"]) for instance in instances], dtype=torch.float32),
        "time_bin": torch.tensor([int(instance["time_bin"]) for instance in instances], dtype=torch.long),
        "sample_id": patient_ids,
        "patient_id": patient_ids,
        "slide_ids": [list(instance["slide_ids"]) for instance in instances],
    }


class PatientBagSurvivalDataset(Base_Slide_Dataset):
    """One concatenated patch-feature bag per patient for survival prediction."""

    def __init__(
        self,
        base_dir,
        task,
        model,
        seed,
        split,
        k_fold,
        image_dir,
        shuffle_tiles=False,
        data_level="patient",
        **_unused,
    ):
        super().__init__(
            base_dir=base_dir,
            task=task,
            model=model,
            seed=seed,
            split=split,
            k_fold=k_fold,
            shuffle_tiles=shuffle_tiles,
            data_level=data_level,
        )
        self.image_dir = image_dir

    @staticmethod
    def get_index_files(split, k_fold=0):
        if split in ("train", "val", "test"):
            return (f"{split}.index.{k_fold}.jsonl",)
        raise RuntimeError(f"Unknown split: {split}")

    def get_sampling_labels(self):
        return [int(item["time_bin"]) * 2 + (1 - int(item["event"])) for item in self.items]

    def __getitem__(self, index):
        item = self.items[index]
        patient_id = str(item["patient_id"])
        slide_features: List[torch.Tensor] = []
        slide_ids: List[str] = []

        for specimen in item.get("specimens", []):
            for slide in specimen.get("slides", []):
                slide_id = str(slide["slide_id"])
                path = self._resolve_feature_path(slide.get("image"), slide_id)
                feature = self._load_feature(path)
                if self.shuffle_tiles:
                    feature = feature[torch.randperm(feature.shape[0])]
                slide_features.append(feature)
                slide_ids.append(slide_id)

        if not slide_features:
            raise ValueError(f"Patient {patient_id} has no slide features in its patient JSONL item.")
        feature_dims = {int(feature.shape[1]) for feature in slide_features}
        if len(feature_dims) != 1:
            raise ValueError(f"Patient {patient_id} has incompatible feature dimensions: {sorted(feature_dims)}")

        return {
            "image": torch.cat(slide_features, dim=0),
            "coord": None,
            "patient_id": patient_id,
            "slide_ids": slide_ids,
            "time": float(item["time"]),
            "event": int(item["event"]),
            "time_bin": int(item["time_bin"]),
        }

    def _resolve_feature_path(self, path, slide_id):
        if path:
            path = str(path)
            if os.path.isabs(path):
                return path
            return os.path.join(self.image_dir, path)
        return os.path.join(self.image_dir, f"{slide_id}.pt")

    @staticmethod
    def _load_feature(path):
        if not path.endswith(".pt"):
            raise ValueError(f"PatientBagSurvivalDataset supports .pt features only, got: {path}")
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            loaded = loaded.get("image", loaded.get("features"))
        if isinstance(loaded, np.ndarray):
            loaded = torch.from_numpy(loaded)
        if not isinstance(loaded, torch.Tensor) or loaded.ndim != 2:
            raise ValueError(f"Expected [N_patch, D] tensor in {path}, got {getattr(loaded, 'shape', None)}")
        return loaded
