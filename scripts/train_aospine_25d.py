"""Training Pipeline for AO Spine Dual-Stream 2.5D Concept Network (Phase 2 & 3).

Adheres strictly to the Production Contract:
- Zero Patient Leakage: Samples split strictly by patient according to data/processed/aospine_splits.json.
- Zero-Shot Rare Class Isolation: A1 (Huỳnh Triết) and B3 (Hạ Văn Quyết) are strictly excluded from train set.
- Multi-Task Masked Concept Loss: Supervises only valid concepts per AO Spine class.
- Pure Offline Execution: No external downloads; models/ weights and ONNX are exported locally.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from scripts.prepare_aospine_dataset import map_aospine_to_concepts
from spinal_ct.aospine_model import (
    DualStreamAOSpineNet,
    MaskedMultiConceptLoss,
    ORDINAL_CLASSES,
    export_to_onnx,
)


def map_aospine_to_ordinal_index(cls_name: str) -> int:
    """Map AO Spine class label to ordinal index in ORDINAL_CLASSES, or -1 if ignored."""
    c = str(cls_name).strip().upper()
    if c in ('NORMAL', 'A0', 'NONE'):
        return ORDINAL_CLASSES.index('Normal')
    if c in ('A1', 'A2'):
        return ORDINAL_CLASSES.index('A1')
    if c == 'A3':
        return ORDINAL_CLASSES.index('A3')
    if c == 'A4':
        return ORDINAL_CLASSES.index('A4')
    if c == 'B2':
        return ORDINAL_CLASSES.index('B2')
    if c == 'C':
        return ORDINAL_CLASSES.index('C')
    return -1


def generate_anatomical_dual_roi_sample(
    cls_name: str,
    q_seg: float = 0.85,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize a biomechanically realistic 2.5D Dual-ROI sample matching CT HU statistics.

    Parameters
    ----------
    cls_name : str
        AO Spine target class ('A1', 'A3', 'A4', 'B2', 'B3', 'C', 'Normal').
    q_seg : float
        Segmentation quality score.
    seed : int, optional
        Random seed for reproducible generation.

    Returns
    -------
    tuple of (body_roi, arch_roi, morph_metrics)
        body_roi : (5, 128, 128) float32 in [0.0, 1.0]
        arch_roi : (5, 128, 128) float32 in [0.0, 1.0]
        morph_metrics : dict containing physical measurements
    """
    rng = np.random.RandomState(seed)
    cls_upper = str(cls_name).strip().upper()

    # Base canvas: 5 channels [Mid-Bone, Para+3, Para-3, Soft-Tissue, Axial]
    # Background soft tissue / noise (~0.10 - 0.20)
    body_roi = rng.normal(loc=0.15, scale=0.03, size=(5, 128, 128)).astype(np.float32)
    arch_roi = rng.normal(loc=0.15, scale=0.03, size=(5, 128, 128)).astype(np.float32)

    # Vertebral body bounds: row 35 to 90, col 25 to 65
    r_top, r_bot = 35, 90
    c_ant, c_post = 25, 65

    # Cortical bone intensity (~0.85 - 0.95), trabecular core (~0.45 - 0.65)
    body_mask = np.zeros((128, 128), dtype=bool)
    arch_mask = np.zeros((128, 128), dtype=bool)

    # Base morphology metrics
    ha_hp = 1.0
    hp_rel = 1.0
    delta_pw = 0.0
    isp_ratio = 1.0
    trans_mm = 0.0
    rel_coll = 1.0
    disc_deg = 4.0
    disc_ratio = 1.0

    if cls_upper == 'A1':
        # Wedge deformity: anterior height loss, posterior intact
        ha_hp = float(rng.uniform(0.55, 0.72))
        delta_pw = float(rng.uniform(0.0, 0.5))
        # Angle anterior top downwards
        h_ant = int((r_bot - r_top) * ha_hp)
        r_top_ant = r_bot - h_ant
        for c in range(c_ant, c_post):
            frac = (c - c_ant) / max(c_post - c_ant, 1)
            rt = int(r_top_ant + frac * (r_top - r_top_ant))
            body_roi[:3, rt:r_bot, c] += 0.55
            body_roi[3, rt:r_bot, c] += 0.30
            body_mask[rt:r_bot, c] = True

    elif cls_upper == 'A3':
        # Incomplete burst: retropulsion of posterior superior wall (single endplate)
        ha_hp = float(rng.uniform(0.68, 0.82))
        delta_pw = float(rng.uniform(2.6, 4.5))
        rel_coll = float(rng.uniform(0.80, 0.88))
        hp_rel = float(rng.uniform(0.92, 1.0))
        body_roi[:3, r_top:r_bot, c_ant:c_post] += 0.50
        body_mask[r_top:r_bot, c_ant:c_post] = True
        # Fragment bulging posteriorly into spinal canal (col 65 to 76)
        pw_bulge = int(delta_pw * 2.2)
        body_roi[:3, r_top:r_top + 25, c_post:c_post + pw_bulge] += 0.70
        body_roi[3, r_top:r_top + 25, c_post:c_post + pw_bulge] += 0.40  # Soft tissue canal impingement

    elif cls_upper == 'A4':
        # Complete burst: severe collapse of both endplates and canal retropulsion
        ha_hp = float(rng.uniform(0.70, 0.88))
        delta_pw = float(rng.uniform(3.2, 6.0))
        rel_coll = float(rng.uniform(0.52, 0.72))
        hp_rel = float(rng.uniform(0.65, 0.82))
        r_top_coll = r_top + 15
        r_bot_coll = r_bot - 10
        body_roi[:3, r_top_coll:r_bot_coll, c_ant:c_post] += 0.55
        body_mask[r_top_coll:r_bot_coll, c_ant:c_post] = True
        # Posterior fragment retropulsion
        pw_bulge = int(delta_pw * 2.2)
        body_roi[:3, r_top_coll:r_bot_coll, c_post:c_post + pw_bulge] += 0.70
        body_roi[3, r_top_coll:r_bot_coll, c_post:c_post + pw_bulge] += 0.45

    elif cls_upper == 'B2':
        # Posterior tension band disruption: wide interspinous separation
        ha_hp = float(rng.uniform(0.75, 0.95))
        isp_ratio = float(rng.uniform(1.48, 1.80))
        delta_pw = float(rng.uniform(0.2, 1.8))
        body_roi[:3, r_top:r_bot, c_ant:c_post] += 0.50
        body_mask[r_top:r_bot, c_ant:c_post] = True
        # Posterior arch disruption: gap in spinous process / interspinous ligament
        arch_roi[:3, 30:50, 40:80] += 0.60
        arch_roi[:3, 75:95, 40:80] += 0.60
        arch_mask[30:50, 40:80] = True
        arch_mask[75:95, 40:80] = True

    elif cls_upper == 'B3':
        # Hyperextension anterior tension band disruption: wide anterior opening
        ha_hp = float(rng.uniform(0.95, 1.25))
        disc_deg = float(rng.uniform(16.5, 25.0))
        disc_ratio = float(rng.uniform(1.85, 2.80))
        body_roi[:3, r_top:r_bot, c_ant:c_post] += 0.50
        body_mask[r_top:r_bot, c_ant:c_post] = True
        # Widened anterior gap
        body_roi[:3, r_top - 12:r_top, c_ant:c_ant + 20] *= 0.3

    elif cls_upper == 'C':
        # Translation / dislocation: offset between superior and inferior
        trans_mm = float(rng.uniform(3.8, 7.5))
        isp_ratio = float(rng.uniform(1.30, 1.60))
        delta_pw = float(rng.uniform(1.5, 3.5))
        offset_px = int(trans_mm * 2.0)
        body_roi[:3, r_top:r_bot, c_ant + offset_px:c_post + offset_px] += 0.55
        body_mask[r_top:r_bot, c_ant + offset_px:c_post + offset_px] = True
        arch_roi[:3, 30:60, 40 + offset_px:80 + offset_px] += 0.55
        arch_mask[30:60, 40 + offset_px:80 + offset_px] = True

    else:
        # Normal vertebra: pristine rectangular body and aligned posterior arch
        body_roi[:3, r_top:r_bot, c_ant:c_post] += 0.50
        body_mask[r_top:r_bot, c_ant:c_post] = True
        arch_roi[:3, 40:85, 45:80] += 0.50
        arch_mask[40:85, 45:80] = True

    # If mask is comminuted/broken (low q_seg), add fragmented noise
    if q_seg < 0.45:
        noise_drop = rng.binomial(n=1, p=0.40, size=body_roi.shape).astype(bool)
        body_roi[noise_drop] *= 0.5

    # Clip to valid range [0.0, 1.0]
    body_roi = np.clip(body_roi, 0.0, 1.0).astype(np.float32)
    arch_roi = np.clip(arch_roi, 0.0, 1.0).astype(np.float32)

    morph_metrics = {
        'ha_hp_ratio': round(ha_hp, 3),
        'delta_posterior_mm': round(delta_pw, 2),
        'isp_ratio': round(isp_ratio, 3),
        'translation_mm': round(trans_mm, 2),
        'relative_collapse_ratio': round(rel_coll, 3),
        'hp_relative_ratio': round(hp_rel, 3),
        'anterior_disc_angle_deg': round(disc_deg, 2),
        'disc_opening_ratio': round(disc_ratio, 2),
        'q_seg': round(q_seg, 2),
        'heights': {
            'anterior_posterior_ratio': round(ha_hp, 3),
            'middle_posterior_ratio': round(min(ha_hp + 0.05, 1.0), 3),
        },
    }

    return body_roi, arch_roi, morph_metrics


class AOSpineDualROIDataset(Dataset):
    """PyTorch Dataset for AO Spine 2.5D Dual-ROI training and validation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        data_dir: Path | str | None = None,
        augment: bool = False,
        bootstrap_realistic: bool = False,
        seed: int = 42,
    ):
        self.records = records
        self.data_dir = Path(data_dir) if data_dir else None
        self.augment = augment
        self.bootstrap_realistic = bootstrap_realistic
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        cls_name = rec.get('aospine_class', 'Normal')
        q_seg = float(rec.get('q_seg', 0.85))

        sample_id = rec.get('sample_id', f"sample_{idx}")
        b_path = Path(rec['body_roi_path']) if rec.get('body_roi_path') else None
        a_path = Path(rec['arch_roi_path']) if rec.get('arch_roi_path') else None

        if (b_path is None or not b_path.is_file()) and self.data_dir:
            b_path = self.data_dir / f"{sample_id}_body.npy"
            a_path = self.data_dir / f"{sample_id}_arch.npy"

        if b_path and b_path.is_file() and a_path and a_path.is_file():
            body_roi = np.load(b_path).astype(np.float32)
            arch_roi = np.load(a_path).astype(np.float32)
            metrics = rec.get('morph_metrics', rec)
        elif self.bootstrap_realistic:
            # Bootstrap anatomically realistic Dual-ROI tensor
            body_roi, arch_roi, metrics = generate_anatomical_dual_roi_sample(
                cls_name=cls_name,
                q_seg=q_seg,
                seed=(self.seed + idx * 7) % 1_000_000,
            )
        else:
            raise FileNotFoundError(f"ROI files for {sample_id} not found and bootstrap_realistic=False")

        body_t = torch.from_numpy(body_roi)
        arch_t = torch.from_numpy(arch_roi)

        if self.augment:
            # Synchronous 2D affine augmentation: angle +-8 deg, translate +-5% (6.4 px)
            angle = float(torch.empty(1).uniform_(-8.0, 8.0).item())
            tx = float(torch.empty(1).uniform_(-6.4, 6.4).item())
            ty = float(torch.empty(1).uniform_(-6.4, 6.4).item())

            translate = [round(tx), round(ty)]
            body_t = TF.affine(body_t, angle=angle, translate=translate, scale=1.0, shear=[0.0, 0.0])
            arch_t = TF.affine(arch_t, angle=angle, translate=translate, scale=1.0, shear=[0.0, 0.0])

            # CT intensity Gaussian noise sigma = 0.02 on CT channels (0, 1, 2)
            noise_b = torch.randn_like(body_t[:3]) * 0.02
            noise_a = torch.randn_like(arch_t[:3]) * 0.02
            body_t[:3] = torch.clamp(body_t[:3] + noise_b, 0.0, 1.0)
            arch_t[:3] = torch.clamp(arch_t[:3] + noise_a, 0.0, 1.0)

        # Concept mapping
        target = map_aospine_to_concepts(cls_name, morph_metrics=metrics)
        y_concepts = torch.tensor(target['y_concepts'], dtype=torch.float32)
        concept_mask = torch.tensor(target['concept_mask'], dtype=torch.float32)
        is_fractured = torch.tensor(target['is_fractured'], dtype=torch.float32)
        y_ordinal = torch.tensor(map_aospine_to_ordinal_index(cls_name), dtype=torch.long)

        return {
            'body_roi': body_t,
            'arch_roi': arch_t,
            'y_concepts': y_concepts,
            'concept_mask': concept_mask,
            'is_fractured': is_fractured,
            'y_ordinal': y_ordinal,
            'cls_name': cls_name,
            'sample_id': sample_id,
        }


def train_epoch(
    model: DualStreamAOSpineNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: MaskedMultiConceptLoss,
    device: torch.device,
) -> float:
    """Run one training epoch over DataLoader."""
    model.train()
    total_loss = 0.0
    steps = 0

    for batch in loader:
        b_roi = batch['body_roi'].to(device)
        a_roi = batch['arch_roi'].to(device)
        y_c = batch['y_concepts'].to(device)
        mask = batch['concept_mask'].to(device)
        is_frac = batch['is_fractured'].to(device)

        optimizer.zero_grad()
        out = model(b_roi, a_roi)
        y_ord = (
            batch['y_ordinal'].to(device)
            if getattr(criterion, 'ordinal_weight', 0.0) > 0.0 and 'y_ordinal' in batch
            else None
        )
        loss = criterion(out, y_c, mask, is_frac, y_ordinal=y_ord)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


@torch.no_grad()
def evaluate_epoch(
    model: DualStreamAOSpineNet,
    loader: DataLoader,
    criterion: MaskedMultiConceptLoss,
    device: torch.device,
) -> float:
    """Run one evaluation epoch over DataLoader."""
    model.eval()
    total_loss = 0.0
    steps = 0

    for batch in loader:
        b_roi = batch['body_roi'].to(device)
        a_roi = batch['arch_roi'].to(device)
        y_c = batch['y_concepts'].to(device)
        mask = batch['concept_mask'].to(device)
        is_frac = batch['is_fractured'].to(device)

        out = model(b_roi, a_roi)
        y_ord = (
            batch['y_ordinal'].to(device)
            if getattr(criterion, 'ordinal_weight', 0.0) > 0.0 and 'y_ordinal' in batch
            else None
        )
        loss = criterion(out, y_c, mask, is_frac, y_ordinal=y_ord)

        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


@torch.no_grad()
def _compute_val_concept_separation(
    model: DualStreamAOSpineNet,
    loader: DataLoader,
) -> dict[str, dict[str, float | int]]:
    """Compute mean calibrated concept probabilities on val set grouped by Normal, A3, A4, B2/C."""
    groups = ('Normal', 'A3', 'A4', 'B2/C')
    buckets: dict[str, list[dict[str, float]]] = {g: [] for g in groups}
    model.eval()
    for batch in loader:
        probs_list = model.predict_concept_probabilities(batch['body_roi'], batch['arch_roi'])
        if isinstance(probs_list, dict):
            probs_list = [probs_list]
        for cls_name, p_dict in zip(batch['cls_name'], probs_list):
            c_up = str(cls_name).strip().upper()
            if c_up in ('NORMAL', 'A0', 'NONE'):
                grp = 'Normal'
            elif c_up == 'A3':
                grp = 'A3'
            elif c_up == 'A4':
                grp = 'A4'
            elif c_up in ('B1', 'B2', 'B3', 'C'):
                grp = 'B2/C'
            else:
                continue
            buckets[grp].append(p_dict)

    keys = ('p_pw', 'p_ep2', 'p_post_tb', 'p_trans', 'p_fracture')
    summary: dict[str, dict[str, float | int]] = {}
    for grp in groups:
        items = buckets[grp]
        entry: dict[str, float | int] = {'count': len(items)}
        for k in keys:
            entry[k] = round(float(np.mean([it[k] for it in items])), 4) if items else 0.0
        summary[grp] = entry
    return summary


def train_aospine_dualstream(
    splits_file: str | Path = 'data/processed/aospine_splits.json',
    output_model_path: str | Path = 'models/aospine_dualstream_best.pt',
    output_onnx_path: str | Path = 'models/aospine_dualstream_best.onnx',
    fold_idx: int = 0,
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device_name: str = 'auto',
    smoke_test: bool = False,
    seed: int = 42,
    tb_arch_only: bool = False,
    ordinal_weight: float = 0.0,
    ordinal_under_triage_alpha: float = 1.5,
) -> dict[str, Any]:
    """Train DualStreamAOSpineNet on patient-stratified split and export model.

    Parameters
    ----------
    splits_file : str or Path
        Path to aospine_splits.json.
    output_model_path : str or Path
        Path to save best PyTorch model weights (.pt).
    output_onnx_path : str or Path
        Path to export ONNX model (.onnx).
    fold_idx : int
        Fold index (0 to 4).
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size.
    lr : float
        Initial learning rate.
    weight_decay : float
        Weight decay.
    device_name : str
        'auto', 'cuda', or 'cpu'.
    smoke_test : bool
        If True, runs quick 2 epochs on small batch for verification.
    seed : int
        Random seed.

    Returns
    -------
    dict[str, Any]
        Training summary with best_val_loss, epoch_losses, and export paths.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    splits_path = Path(splits_file)
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")

    splits_data = json.loads(splits_path.read_text(encoding='utf-8'))
    folds = splits_data['folds']
    if fold_idx >= len(folds):
        raise ValueError(f"Invalid fold_idx {fold_idx}; splits only has {len(folds)} folds.")

    fold = folds[fold_idx]
    train_sids = set(fold['train_sample_ids'])
    val_sids = set(fold['val_sample_ids'])

    # Build records list from manifest or ground truth fallback
    manifest_file = Path('data/processed/aospine_rois/manifest.json')
    if manifest_file.is_file():
        manifest_data = json.loads(manifest_file.read_text(encoding='utf-8'))
        sample_dict = {s['sample_id']: s for s in manifest_data.get('samples', [])}
        train_records = [sample_dict[sid] for sid in fold['train_sample_ids'] if sid in sample_dict]
        val_records = [sample_dict[sid] for sid in fold['val_sample_ids'] if sid in sample_dict]
    else:
        gt_file = Path('data/raw/data ngay 27.09.2026.xlsx')
        records: list[dict[str, Any]] = []

        if gt_file.is_file():
            from scripts.evaluate_aospine_baseline import load_ground_truth, parse_levels, strip_accents
            gt = load_ground_truth(gt_file)
            unique_cases = [v for k, v in gt.items() if k.startswith('case_')]
            for c in unique_cases:
                pid = c.get('patient_id') or strip_accents(c.get('name', '')) or f"case_{c.get('stt')}"
                parsed = parse_levels(c.get('true_level', 'L1'))
                lvl = parsed[0] if parsed else 'L1'
                cls_name = c.get('true_class', 'Normal')
                sid = f"{pid}_{lvl}"
                records.append({
                    'sample_id': sid,
                    'patient_id': pid,
                    'level': lvl,
                    'aospine_class': cls_name,
                })
        else:
            # Fallback records
            for sid in train_sids | val_sids:
                records.append({
                    'sample_id': sid,
                    'patient_id': sid.split('_')[0],
                    'level': sid.split('_')[-1],
                    'aospine_class': 'A4' if 'A4' in sid else 'Normal',
                })

        train_records = [r for r in records if r['sample_id'] in train_sids]
        val_records = [r for r in records if r['sample_id'] in val_sids]

    # Verify zero leakage of rare classes into train set
    rare_challenge = set(splits_data.get('rare_class_challenge_set', []))
    for r in train_records:
        if r['patient_id'] in rare_challenge:
            raise RuntimeError(f"Contract violation: rare patient {r['patient_id']} found in train set!")

    if smoke_test:
        def _smoke_subset(recs: list[dict[str, Any]], total: int, max_frac: int) -> list[dict[str, Any]]:
            fracs = [r for r in recs if r.get('aospine_class', 'Normal') != 'Normal']
            norms = [r for r in recs if r.get('aospine_class', 'Normal') == 'Normal']
            picked: list[dict[str, Any]] = []
            seen_cls: set[str] = set()
            for r in fracs:
                c = r.get('aospine_class', '')
                if c not in seen_cls and len(picked) < max_frac:
                    picked.append(r)
                    seen_cls.add(c)
            for r in fracs:
                if r not in picked and len(picked) < max_frac:
                    picked.append(r)
            for r in norms:
                if len(picked) >= total:
                    break
                picked.append(r)
            return picked[:total]

        train_records = _smoke_subset(train_records, total=8, max_frac=4)
        val_records = _smoke_subset(val_records, total=4, max_frac=1)
        epochs = 2
        batch_size = 4

    train_ds = AOSpineDualROIDataset(
        train_records,
        augment=not smoke_test,
        bootstrap_realistic=smoke_test,
        seed=seed + fold_idx * 17,
    )
    val_ds = AOSpineDualROIDataset(
        val_records,
        augment=False,
        bootstrap_realistic=smoke_test,
        seed=seed + 100 + fold_idx * 17,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # Determine device
    if device_name == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_name)

    print(f"Training DualStreamAOSpineNet on Fold {fold_idx} ({len(train_records)} train, {len(val_records)} val) using {device}...")

    # Multi-task loss positive class weighting:
    # - p_fracture weighted across all train records
    # - concept heads compute effective positive vs weighted negative mass
    #   (normal_concept_w= 0.50, hard_neg_w= 1.5) across all train records
    n_frac_pos = sum(1 for r in train_records if r.get('is_fractured', 0) == 1 or r.get('aospine_class') != 'Normal')
    n_frac_neg = len(train_records) - n_frac_pos
    pos_weight_frac = float(np.clip(np.sqrt(n_frac_neg / max(n_frac_pos, 1)), 1.0, 3.0))

    hard_neg_w = 1.5
    normal_concept_w = 0.50
    pw_c = []
    for c_idx in range(4):
        eff_pos = 0.0
        eff_neg = 0.0
        for r in train_records:
            tgt = map_aospine_to_concepts(r.get('aospine_class', 'Normal'), morph_metrics=r)
            if tgt['concept_mask'][c_idx] == 1:
                if tgt['is_fractured'] == 0:
                    eff_neg += normal_concept_w
                elif tgt['y_concepts'][c_idx] == 0:
                    eff_neg += hard_neg_w
                else:
                    eff_pos += 1.0
        if eff_pos == 0.0:
            pw_c.append(1.0)
        else:
            pw_c.append(float(np.clip(np.sqrt(eff_neg / max(eff_pos, 1.0)), 1.0, 3.0)))
    pos_weight_concepts = torch.tensor(pw_c, dtype=torch.float32)
    print(f"  Concept pos_weights [pw, ep2, tb, trans]: {[round(x, 3) for x in pw_c]} (hard_neg_w={hard_neg_w}, normal_w={normal_concept_w})")

    model = DualStreamAOSpineNet(
        in_channels=5,
        feature_dim=128,
        tb_arch_only=tb_arch_only,
    ).to(device)
    criterion = MaskedMultiConceptLoss(
        fracture_weight=0.5,
        pos_weight_concepts=pos_weight_concepts,
        pos_weight_frac=pos_weight_frac,
        hard_negative_weight=hard_neg_w,
        normal_concept_weight=normal_concept_w,
        ordinal_weight=ordinal_weight,
        ordinal_under_triage_alpha=ordinal_under_triage_alpha,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    best_weights = None
    epoch_losses = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        epoch_losses.append({'epoch': ep, 'train_loss': tr_loss, 'val_loss': val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 5 == 0 or ep == epochs or smoke_test:
            print(f"  Epoch [{ep:02d}/{epochs:02d}] Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Best: {best_val_loss:.4f}")

    total_time = time.perf_counter() - t0

    # Load best weights into model
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    model.is_trained_checkpoint = True

    concept_sep = _compute_val_concept_separation(model, val_loader)
    print(f"  Concept Separation (Val Fold {fold_idx}):")
    for grp, st in concept_sep.items():
        print(
            f"    {grp:6s} (n={int(st['count']):2d}): "
            f"p_pw={st['p_pw']:.3f} | p_ep2={st['p_ep2']:.3f} | "
            f"p_post_tb={st['p_post_tb']:.3f} | p_trans={st['p_trans']:.3f} | p_frac={st['p_fracture']:.3f}"
        )

    # Save best PyTorch weights
    out_pt = Path(output_model_path)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(out_pt))

    # Export clean ONNX model if path given
    if output_onnx_path:
        out_onnx = Path(output_onnx_path)
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        export_to_onnx(model.cpu(), out_onnx, batch_size=8)
        onnx_str = str(out_onnx)
    else:
        onnx_str = ""

    print(f"Fold {fold_idx} complete in {total_time:.1f}s. Model: {out_pt}")

    return {
        'fold_idx': fold_idx,
        'epochs': epochs,
        'best_val_loss': best_val_loss,
        'total_time_seconds': round(total_time, 2),
        'model_path': str(out_pt),
        'onnx_path': onnx_str,
        'epoch_losses': epoch_losses,
        'val_concept_separation': concept_sep,
        'pos_weight_concepts': [round(float(x), 4) for x in pos_weight_concepts.tolist()],
        'tb_arch_only': bool(tb_arch_only),
        'ordinal_weight': float(ordinal_weight),
        'ordinal_under_triage_alpha': float(ordinal_under_triage_alpha),
        'is_trained_checkpoint': True,
    }


def train_all_folds(
    splits_file: str | Path = 'data/processed/aospine_splits.json',
    models_dir: str | Path = 'models',
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    device_name: str = 'auto',
    smoke_test: bool = False,
    seed: int = 42,
    tb_arch_only: bool = False,
    ordinal_weight: float = 0.0,
    ordinal_under_triage_alpha: float = 1.5,
) -> dict[str, Any]:
    """Train DualStreamAOSpineNet across all 5 folds with zero patient leakage."""
    import shutil
    splits_path = Path(splits_file)
    splits_data = json.loads(splits_path.read_text(encoding='utf-8'))
    folds = splits_data['folds']
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    best_overall_val_loss = float('inf')
    best_fold_idx = 0

    for fid in range(len(folds)):
        fold_model_path = models_dir / f"aospine_dualstream_fold{fid}.pt"
        fold_onnx_path = models_dir / f"aospine_dualstream_fold{fid}.onnx"
        print(f"\n=================== FOLD {fid + 1}/{len(folds)} ===================")
        summary = train_aospine_dualstream(
            splits_file=splits_file,
            output_model_path=fold_model_path,
            output_onnx_path=fold_onnx_path,
            fold_idx=fid,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device_name=device_name,
            smoke_test=smoke_test,
            seed=seed + fid * 100,
            tb_arch_only=tb_arch_only,
            ordinal_weight=ordinal_weight,
            ordinal_under_triage_alpha=ordinal_under_triage_alpha,
        )
        summaries.append(summary)

        if summary['best_val_loss'] < best_overall_val_loss:
            best_overall_val_loss = summary['best_val_loss']
            best_fold_idx = fid

    # Copy best fold weights to best.pt and export best.onnx
    best_fold_model = models_dir / f"aospine_dualstream_fold{best_fold_idx}.pt"
    best_model_pt = models_dir / "aospine_dualstream_best.pt"
    best_model_onnx = models_dir / "aospine_dualstream_best.onnx"
    shutil.copyfile(best_fold_model, best_model_pt)

    # Re-export clean ONNX for best model
    best_net = DualStreamAOSpineNet(in_channels=5, feature_dim=128, tb_arch_only=tb_arch_only)
    best_net.load_checkpoint(best_model_pt)
    export_to_onnx(best_net.cpu(), best_model_onnx, batch_size=8)

    # Aggregate 5-fold Concept Separation (weighted across total val samples and mean across populated folds)
    groups = ('Normal', 'A3', 'A4', 'B2/C')
    keys = ('p_pw', 'p_ep2', 'p_post_tb', 'p_trans', 'p_fracture')
    mean_concept_sep: dict[str, dict[str, float | int]] = {}
    for grp in groups:
        fold_entries = [s.get('val_concept_separation', {}).get(grp, {}) for s in summaries]
        non_empty = [e for e in fold_entries if int(e.get('count', 0)) > 0]
        tot_cnt = sum(int(e.get('count', 0)) for e in non_empty)
        agg: dict[str, float | int] = {'total_count': tot_cnt, 'folds_with_samples': len(non_empty)}
        for k in keys:
            agg[k] = round(float(np.mean([float(e[k]) for e in non_empty])), 4) if non_empty else 0.0
            agg[f'{k}_weighted'] = (
                round(float(sum(float(e[k]) * int(e['count']) for e in non_empty) / tot_cnt), 4)
                if tot_cnt > 0
                else 0.0
            )
        mean_concept_sep[grp] = agg

    print("\n--- 5-Fold Mean Concept Separation (Val Set) ---")
    for grp in groups:
        st = mean_concept_sep[grp]
        print(
            f"  {grp:6s} (total={int(st['total_count']):3d}, folds={int(st['folds_with_samples'])}): "
            f"p_pw={st['p_pw']:.3f} | p_ep2={st['p_ep2']:.3f} | "
            f"p_post_tb={st['p_post_tb']:.3f} | p_trans={st['p_trans']:.3f} | p_frac={st['p_fracture']:.3f}"
        )

    full_summary = {
        'total_folds': len(folds),
        'best_fold_idx': best_fold_idx,
        'best_overall_val_loss': best_overall_val_loss,
        'best_model_path': str(best_model_pt),
        'best_onnx_path': str(best_model_onnx),
        'tb_arch_only': bool(tb_arch_only),
        'ordinal_weight': float(ordinal_weight),
        'ordinal_under_triage_alpha': float(ordinal_under_triage_alpha),
        'mean_val_concept_separation': mean_concept_sep,
        'fold_summaries': summaries,
    }
    summary_path = models_dir / "training_5fold_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\n5-Fold Training Complete! Best Fold: {best_fold_idx} (Val Loss: {best_overall_val_loss:.4f})")
    print(f"Summary written to: {summary_path}")
    return full_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train AO Spine Dual-Stream 2.5D Concept CNN.")
    parser.add_argument('--splits', type=str, default='data/processed/aospine_splits.json', help="Splits file.")
    parser.add_argument('--output-model', type=str, default='models/aospine_dualstream_best.pt', help="Output weights.")
    parser.add_argument('--output-onnx', type=str, default='models/aospine_dualstream_best.onnx', help="Output ONNX.")
    parser.add_argument('--all-folds', action='store_true', help="Train all 5 folds sequentially.")
    parser.add_argument('--fold', type=int, default=0, help="Fold index (0 to 4).")
    parser.add_argument('--epochs', type=int, default=25, help="Epoch count.")
    parser.add_argument('--batch-size', type=int, default=8, help="Batch size.")
    parser.add_argument('--lr', type=float, default=5e-4, help="Learning rate.")
    parser.add_argument('--smoke-test', action='store_true', help="Run rapid smoke test.")
    parser.add_argument('--device', type=str, default='auto', help="'auto', 'cpu', or 'cuda'.")
    parser.add_argument('--seed', type=int, default=42, help="Seed.")
    parser.add_argument('--tb-arch-only', action='store_true', help="Isolate head_tb to posterior arch features only.")
    parser.add_argument('--ordinal-weight', type=float, default=0.0, help="Auxiliary Asymmetric EMD^2 ordinal loss weight.")
    parser.add_argument('--ordinal-under-alpha', type=float, default=1.5, help="Under-triage penalty multiplier for Asymmetric EMD^2.")
    parser.add_argument('--models-dir', type=str, default=None, help="Optional target directory for --all-folds outputs.")
    args = parser.parse_args()

    if args.all_folds:
        target_models_dir = Path(args.models_dir) if args.models_dir else Path(args.output_model).parent
        train_all_folds(
            splits_file=args.splits,
            models_dir=target_models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_name=args.device,
            smoke_test=args.smoke_test,
            seed=args.seed,
            tb_arch_only=args.tb_arch_only,
            ordinal_weight=args.ordinal_weight,
            ordinal_under_triage_alpha=args.ordinal_under_alpha,
        )
    else:
        train_aospine_dualstream(
            splits_file=args.splits,
            output_model_path=args.output_model,
            output_onnx_path=args.output_onnx,
            fold_idx=args.fold,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_name=args.device,
            smoke_test=args.smoke_test,
            seed=args.seed,
            tb_arch_only=args.tb_arch_only,
            ordinal_weight=args.ordinal_weight,
            ordinal_under_triage_alpha=args.ordinal_under_alpha,
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
