"""5-Fold Mixed-Supervision MIL Training for 3-Branch 8-Class AO Spine Net (Stage 6).

Trains DualStreamAOSpineNet(use_wide_axial=True, num_ordinal_classes=8) combining:
- Strong vertebra-level supervision (50 patients/fold, T10-L5, rare challenge isolated)
- Weak patient-bag MIL supervision (34-35 bags/fold, T6-L5, LogSumExp pooling tau=0.5)

Hard safety guarantees:
- Writes checkpoints ONLY to .tmp/stage6_mil_8class/models/ (refuses to write inside models/).
- Asserts Zero Patient Leakage across Strong Train/Val, Rare Challenge, and Weak Train/Val.
- Applies Ch 4 mask channel dropout (p=0.30) on wide-axial ROI for 2D-fallback robustness.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from scripts.prepare_aospine_dataset import map_aospine_to_concepts
from spinal_ct.aospine_model import (
    DualStreamAOSpineNet,
    MaskedMultiConceptLoss,
    ORDINAL_CLASSES_8,
)
from spinal_ct.localization import THORACOLUMBAR_CNN_LEVELS

# Bag-level targets and masks for [frac, pw, ep2, tb, trans, split, process]
WEAK_BAG_TARGETS: dict[str, tuple[list[float], list[float]]] = {
    'A0': ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    'A1': ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
    'A2': ([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
    'C':  ([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
}

# Frozen-backbone auxiliary-only MIL targets and masks for [split, process]
WEAK_AUX_TARGETS: dict[str, tuple[list[float], list[float]]] = {
    'A0': ([0.0, 1.0], [1.0, 1.0]),
    'A1': ([0.0, 0.0], [1.0, 1.0]),
    'A2': ([1.0, 0.0], [1.0, 1.0]),
    'C':  ([0.0, 0.0], [0.0, 0.0]),
}
AUX_MIL_POS_WEIGHTS = [3.0, 2.0]  # [split, process]

FROZEN_BACKBONE_MODULES = (
    'body_encoder',
    'arch_encoder',
    'head_pw',
    'head_ep2',
    'head_fracture',
    'head_tb',
    'head_trans',
    'head_ordinal',
    'tb_body_dropout',
    'tb_arch_dropout',
)
TRAINABLE_AUX_MODULES = ('axial_encoder', 'head_split', 'head_process')
ALLOWED_AUX_MISSING_PREFIXES = ('axial_encoder.', 'head_split.', 'head_process.')

STRONG_AUX_SUPERVISED_CLASSES = frozenset({'NORMAL', 'A1', 'A3', 'A4'})
MIL_HEAD_POS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 2.0]  # [frac, pw, ep2, tb, trans, split, process]


def freeze_dualstream_backbone(model: DualStreamAOSpineNet) -> None:
    """Freeze all base 2-branch modules and keep only the 3rd wide-axial branch trainable."""
    for name in FROZEN_BACKBONE_MODULES:
        mod = getattr(model, name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
    for name in TRAINABLE_AUX_MODULES:
        mod = getattr(model, name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = True


def _set_model_train_mode(model: DualStreamAOSpineNet, freeze_backbone: bool) -> None:
    """Set train/eval mode per module so frozen backbone stays in .eval() throughout training."""
    if not freeze_backbone:
        model.train()
        return
    for name in FROZEN_BACKBONE_MODULES:
        mod = getattr(model, name, None)
        if mod is not None:
            mod.eval()
    for name in TRAINABLE_AUX_MODULES:
        mod = getattr(model, name, None)
        if mod is not None:
            mod.train()


def load_frozen_backbone_fold(
    model: DualStreamAOSpineNet,
    checkpoint_path: Path,
    map_location: str | torch.device = 'cpu',
) -> None:
    """Load base 2-branch fold weights strictly and freeze backbone modules."""
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    incompat = model.load_state_dict(state_dict, strict=False)
    invalid_missing = [
        k for k in incompat.missing_keys if not k.startswith(ALLOWED_AUX_MISSING_PREFIXES)
    ]
    if invalid_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"Frozen backbone checkpoint mismatch in {checkpoint_path}: "
            f"invalid_missing={invalid_missing}, unexpected={incompat.unexpected_keys}"
        )
    freeze_dualstream_backbone(model)


def filter_weak_bags_by_levels(
    bags: list[dict[str, Any]],
    scope: str,
) -> tuple[list[dict[str, Any]], int]:
    """Filter weak bag instances to THORACOLUMBAR_CNN_LEVELS when scope == 't10-l5'."""
    if scope != 't10-l5':
        return bags, 0
    allowed = set(THORACOLUMBAR_CNN_LEVELS)
    filtered: list[dict[str, Any]] = []
    skipped = 0
    for bag in bags:
        insts = [
            it for it in bag.get('instances', [])
            if str(it.get('level', '')).upper() in allowed
        ]
        if not insts:
            skipped += 1
            continue
        new_bag = dict(bag)
        new_bag['instances'] = insts
        new_bag['num_instances'] = len(insts)
        new_bag['levels'] = [it['level'] for it in insts]
        filtered.append(new_bag)
    return filtered, skipped


def map_aospine_to_ordinal_index_8(cls_name: str) -> int:
    """Map AO Spine class label to index in ORDINAL_CLASSES_8, or -1 if ignored (e.g. B3)."""
    c = str(cls_name).strip().upper()
    if c in ('NORMAL', 'NONE'):
        return ORDINAL_CLASSES_8.index('Normal')
    if c in ORDINAL_CLASSES_8:
        return ORDINAL_CLASSES_8.index(c)
    return -1


def _sync_augment_tri_roi(
    body_t: torch.Tensor,
    arch_t: torch.Tensor,
    axial_t: torch.Tensor,
    ch4_dropout_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply synchronous 2D affine + CT Gaussian noise + wide-axial Ch 4 dropout."""
    angle = float(torch.empty(1).uniform_(-8.0, 8.0).item())
    tx = round(float(torch.empty(1).uniform_(-6.4, 6.4).item()))
    ty = round(float(torch.empty(1).uniform_(-6.4, 6.4).item()))
    translate = [tx, ty]

    body_t = TF.affine(body_t, angle=angle, translate=translate, scale=1.0, shear=[0.0, 0.0])
    arch_t = TF.affine(arch_t, angle=angle, translate=translate, scale=1.0, shear=[0.0, 0.0])
    axial_t = TF.affine(axial_t, angle=angle, translate=translate, scale=1.0, shear=[0.0, 0.0])

    body_t[:4] = torch.clamp(body_t[:4] + torch.randn_like(body_t[:4]) * 0.02, 0.0, 1.0)
    arch_t[:4] = torch.clamp(arch_t[:4] + torch.randn_like(arch_t[:4]) * 0.02, 0.0, 1.0)
    axial_t[:4] = torch.clamp(axial_t[:4] + torch.randn_like(axial_t[:4]) * 0.02, 0.0, 1.0)

    if ch4_dropout_prob > 0.0 and float(torch.rand(1).item()) < ch4_dropout_prob:
        axial_t[4] = 0.0
    return body_t, arch_t, axial_t


class AOSpineTriROIDataset(Dataset):
    """Strong vertebra-level dataset loading (body, arch, wide-axial) 5-channel ROIs."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        augment: bool = False,
        ch4_dropout_prob: float = 0.30,
    ) -> None:
        self.records = records
        self.augment = augment
        self.ch4_dropout_prob = ch4_dropout_prob

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        cls_name = str(rec.get('aospine_class', 'Normal')).strip()
        cls_up = cls_name.upper()

        body_t = torch.from_numpy(np.load(rec['body_roi_path']).astype(np.float32))
        arch_t = torch.from_numpy(np.load(rec['arch_roi_path']).astype(np.float32))
        axial_t = torch.from_numpy(np.load(rec['axial_roi_path']).astype(np.float32))

        if self.augment:
            body_t, arch_t, axial_t = _sync_augment_tri_roi(
                body_t, arch_t, axial_t, ch4_dropout_prob=self.ch4_dropout_prob
            )

        target = map_aospine_to_concepts(cls_name, morph_metrics=rec)
        aux_mask = 1.0 if cls_up in STRONG_AUX_SUPERVISED_CLASSES else 0.0

        return {
            'body_roi': body_t,
            'arch_roi': arch_t,
            'axial_roi': axial_t,
            'y_concepts': torch.tensor(target['y_concepts'], dtype=torch.float32),
            'concept_mask': torch.tensor(target['concept_mask'], dtype=torch.float32),
            'is_fractured': torch.tensor(target['is_fractured'], dtype=torch.float32),
            'y_ordinal': torch.tensor(map_aospine_to_ordinal_index_8(cls_name), dtype=torch.long),
            'aux_mask': torch.tensor(aux_mask, dtype=torch.float32),
            'cls_name': cls_name,
            'sample_id': str(rec.get('sample_id', '')),
        }


def _load_weak_bag_tensors(
    bag: dict[str, Any],
    *,
    augment: bool = False,
    ch4_dropout_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load all T6-L5 instances in one weak bag as (K, 5, 128, 128) tensors."""
    bodies, arches, axials = [], [], []
    for inst in bag['instances']:
        b_t = torch.from_numpy(np.load(inst['body_roi_path']).astype(np.float32))
        a_t = torch.from_numpy(np.load(inst['arch_roi_path']).astype(np.float32))
        ax_t = torch.from_numpy(np.load(inst['axial_roi_path']).astype(np.float32))
        if augment:
            b_t, a_t, ax_t = _sync_augment_tri_roi(
                b_t, a_t, ax_t, ch4_dropout_prob=ch4_dropout_prob
            )
        bodies.append(b_t)
        arches.append(a_t)
        axials.append(ax_t)
    return torch.stack(bodies, dim=0), torch.stack(arches, dim=0), torch.stack(axials, dim=0)


def compute_strong_aux_loss(
    out: dict[str, torch.Tensor],
    aux_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked BCE encouraging logits_split=0 and logits_process=0 on Normal/A1/A3/A4."""
    m = aux_mask.float().view(-1, 1)
    m_sum = m.sum()
    if float(m_sum.item()) <= 0.0:
        return (out['logits_split'].sum() + out['logits_process'].sum()) * 0.0
    zeros = torch.zeros_like(out['logits_split'])
    loss_split = (F.binary_cross_entropy_with_logits(out['logits_split'], zeros, reduction='none') * m).sum() / m_sum
    loss_proc = (F.binary_cross_entropy_with_logits(out['logits_process'], zeros, reduction='none') * m).sum() / m_sum
    return 0.5 * (loss_split + loss_proc)


def compute_weak_bag_mil_loss(
    out: dict[str, torch.Tensor],
    patient_label: str,
    *,
    tau: float = 0.5,
    sparsity_weight: float = 0.05,
    device: torch.device,
) -> torch.Tensor:
    """LogSumExp MIL bag loss over [frac, pw, ep2, tb, trans, split, process] + sparsity reg."""
    lbl = str(patient_label).strip().upper()
    if lbl not in WEAK_BAG_TARGETS:
        raise ValueError(f"Unsupported weak bag label: {patient_label!r}")
    y_list, m_list = WEAK_BAG_TARGETS[lbl]

    head_keys = [
        'logits_fracture',
        'logits_pw',
        'logits_ep2',
        'logits_tb',
        'logits_trans',
        'logits_split',
        'logits_process',
    ]
    z_bag = torch.stack(
        [tau * torch.logsumexp(out[k].squeeze(-1) / tau, dim=0) for k in head_keys],
        dim=0,
    )
    y_bag = torch.tensor(y_list, dtype=torch.float32, device=device)
    m_bag = torch.tensor(m_list, dtype=torch.float32, device=device)
    pos_w = torch.tensor(MIL_HEAD_POS_WEIGHTS, dtype=torch.float32, device=device)

    bce = F.binary_cross_entropy_with_logits(z_bag, y_bag, pos_weight=pos_w, reduction='none')
    loss_mil = (bce * m_bag).sum() / m_bag.sum().clamp_min(1.0)
    loss_sparse = sparsity_weight * (
        torch.sigmoid(out['logits_process']).mean() + torch.sigmoid(out['logits_split']).mean()
    )
    return loss_mil + loss_sparse


def compute_weak_aux_mil_loss(
    out: dict[str, torch.Tensor],
    patient_label: str,
    *,
    tau: float = 0.5,
    sparsity_weight: float = 0.05,
    device: torch.device,
) -> torch.Tensor:
    """LogSumExp MIL loss ONLY on [logits_split, logits_process] (skips class C)."""
    lbl = str(patient_label).strip().upper()
    if lbl not in WEAK_AUX_TARGETS:
        raise ValueError(f"Unsupported weak bag label: {patient_label!r}")
    y_list, m_list = WEAK_AUX_TARGETS[lbl]
    m_bag = torch.tensor(m_list, dtype=torch.float32, device=device)
    if float(m_bag.sum().item()) <= 0.0:
        return (out['logits_split'].sum() + out['logits_process'].sum()) * 0.0

    z_bag = torch.stack(
        [
            tau * torch.logsumexp(out['logits_split'].squeeze(-1) / tau, dim=0),
            tau * torch.logsumexp(out['logits_process'].squeeze(-1) / tau, dim=0),
        ],
        dim=0,
    )
    y_bag = torch.tensor(y_list, dtype=torch.float32, device=device)
    pos_w = torch.tensor(AUX_MIL_POS_WEIGHTS, dtype=torch.float32, device=device)

    bce = F.binary_cross_entropy_with_logits(z_bag, y_bag, pos_weight=pos_w, reduction='none')
    loss_mil = (bce * m_bag).sum() / m_bag.sum().clamp_min(1.0)
    loss_sparse = sparsity_weight * (
        torch.sigmoid(out['logits_process']).mean() + torch.sigmoid(out['logits_split']).mean()
    )
    return loss_mil + loss_sparse


def _assert_zero_leakage(
    fold: dict[str, Any],
    rare_challenge: set[str],
) -> None:
    s_tr = set(fold['train_patient_ids'])
    s_va = set(fold['val_patient_ids'])
    w_tr = set(fold['weak_train_bags'])
    w_va = set(fold['weak_val_bags'])

    if s_tr & s_va:
        raise RuntimeError(f"Strong train/val leakage in fold {fold['fold_id']}: {s_tr & s_va}")
    if s_tr & rare_challenge:
        raise RuntimeError(f"Rare challenge leakage into strong train in fold {fold['fold_id']}: {s_tr & rare_challenge}")
    if w_tr & w_va:
        raise RuntimeError(f"Weak train/val leakage in fold {fold['fold_id']}: {w_tr & w_va}")
    cross = (s_tr | s_va | rare_challenge) & (w_tr | w_va)
    if cross:
        raise RuntimeError(f"Strong/weak patient overlap in fold {fold['fold_id']}: {cross}")


def _assert_safe_output_dir(models_dir: Path) -> None:
    prod_models = (ROOT / 'models').resolve()
    target = models_dir.resolve()
    if target == prod_models or target.is_relative_to(prod_models):
        raise RuntimeError(f"Refusing to write Stage 6 MIL checkpoints inside production models/: {target}")


@torch.no_grad()
def _evaluate_fold(
    model: DualStreamAOSpineNet,
    val_loader: DataLoader,
    weak_val_bags: list[dict[str, Any]],
    criterion: MaskedMultiConceptLoss,
    device: torch.device,
    *,
    strong_aux_weight: float,
    lambda_weak: float,
    tau: float,
    freeze_backbone: bool = False,
) -> dict[str, Any]:
    model.eval()
    s_losses = []
    buckets: dict[str, list[dict[str, float]]] = {'Normal': [], 'A3': [], 'A4': [], 'B2/C': []}

    for batch in val_loader:
        b = batch['body_roi'].to(device)
        a = batch['arch_roi'].to(device)
        ax = batch['axial_roi'].to(device)
        y_c = batch['y_concepts'].to(device)
        m_c = batch['concept_mask'].to(device)
        is_f = batch['is_fractured'].to(device)
        y_ord = batch['y_ordinal'].to(device)
        aux_m = batch['aux_mask'].to(device)

        out = model(b, a, ax)
        if freeze_backbone:
            loss_s = compute_strong_aux_loss(out, aux_m)
        else:
            loss_s = criterion(out, y_c, m_c, is_f, y_ordinal=y_ord) + strong_aux_weight * compute_strong_aux_loss(out, aux_m)
        s_losses.append(float(loss_s.item()))

        probs_list = model.predict_concept_probabilities(b, a, ax)
        if isinstance(probs_list, dict):
            probs_list = [probs_list]
        for cls_name, p_d in zip(batch['cls_name'], probs_list):
            c_up = str(cls_name).upper()
            if c_up == 'NORMAL':
                buckets['Normal'].append(p_d)
            elif c_up == 'A3':
                buckets['A3'].append(p_d)
            elif c_up == 'A4':
                buckets['A4'].append(p_d)
            elif c_up in ('B1', 'B2', 'B3', 'C'):
                buckets['B2/C'].append(p_d)

    w_losses = []
    bag_proc_a0, bag_proc_other = [], []
    bag_split_a2, bag_split_other = [], []
    for bag in weak_val_bags:
        b, a, ax = _load_weak_bag_tensors(bag, augment=False, ch4_dropout_prob=0.0)
        b, a, ax = b.to(device), a.to(device), ax.to(device)
        out = model(b, a, ax)
        lbl = str(bag['patient_label']).upper()
        if freeze_backbone:
            if lbl != 'C':
                loss_w = compute_weak_aux_mil_loss(out, lbl, tau=tau, device=device)
                w_losses.append(float(loss_w.item()))
        else:
            loss_w = compute_weak_bag_mil_loss(out, lbl, tau=tau, device=device)
            w_losses.append(float(loss_w.item()))

        p_proc_max = float(torch.sigmoid(out['logits_process']).max().item())
        p_split_max = float(torch.sigmoid(out['logits_split']).max().item())
        if lbl == 'A0':
            bag_proc_a0.append(p_proc_max)
        else:
            bag_proc_other.append(p_proc_max)
        if lbl == 'A2':
            bag_split_a2.append(p_split_max)
        else:
            bag_split_other.append(p_split_max)

    mean_s = float(np.mean(s_losses)) if s_losses else 0.0
    mean_w = float(np.mean(w_losses)) if w_losses else 0.0
    total_val = mean_s + lambda_weak * mean_w

    sep: dict[str, dict[str, float | int]] = {}
    for grp, items in buckets.items():
        entry: dict[str, float | int] = {'count': len(items)}
        for k in ('p_pw', 'p_ep2', 'p_post_tb', 'p_trans', 'p_fracture', 'p_split', 'p_process'):
            entry[k] = round(float(np.mean([it[k] for it in items])), 4) if items else 0.0
        sep[grp] = entry

    return {
        'strong_val_loss': round(mean_s, 4),
        'weak_val_loss': round(mean_w, 4),
        'total_val_loss': round(total_val, 4),
        'strong_concept_separation': sep,
        'weak_bag_diagnostics': {
            'a0_max_p_process_mean': round(float(np.mean(bag_proc_a0)), 4) if bag_proc_a0 else None,
            'non_a0_max_p_process_mean': round(float(np.mean(bag_proc_other)), 4) if bag_proc_other else None,
            'a2_max_p_split_mean': round(float(np.mean(bag_split_a2)), 4) if bag_split_a2 else None,
            'non_a2_max_p_split_mean': round(float(np.mean(bag_split_other)), 4) if bag_split_other else None,
        },
    }


def train_fold_mil(
    *,
    fold_idx: int,
    splits_data: dict[str, Any],
    manifest_data: dict[str, Any],
    models_dir: Path,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    lambda_weak: float = 0.5,
    strong_aux_weight: float = 0.25,
    tau: float = 0.5,
    ch4_dropout_prob: float = 0.30,
    seed: int = 42,
    device_name: str = 'auto',
    smoke_test: bool = False,
    freeze_backbone: bool = False,
    weak_levels_scope: str = 'all',
    base_models_dir: Path = ROOT / 'models',
) -> dict[str, Any]:
    """Train one fold of 3-branch Mixed-Supervision MIL model."""
    _assert_safe_output_dir(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    fold_seed = int(seed + fold_idx * 100)
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    fold = splits_data['folds'][fold_idx]
    rare_challenge = set(splits_data.get('rare_class_challenge_set', []))
    _assert_zero_leakage(fold, rare_challenge)

    strong_by_id = {s['sample_id']: s for s in manifest_data['samples']}
    bags_by_id = {b['patient_id']: b for b in manifest_data['weak_bags']}

    train_records = [strong_by_id[sid] for sid in fold['train_sample_ids'] if sid in strong_by_id]
    val_records = [strong_by_id[sid] for sid in fold['val_sample_ids'] if sid in strong_by_id]
    weak_train_bags = [bags_by_id[pid] for pid in fold['weak_train_bags'] if pid in bags_by_id]
    weak_val_bags = [bags_by_id[pid] for pid in fold['weak_val_bags'] if pid in bags_by_id]

    weak_train_bags, skipped_tr = filter_weak_bags_by_levels(weak_train_bags, weak_levels_scope)
    weak_val_bags, skipped_va = filter_weak_bags_by_levels(weak_val_bags, weak_levels_scope)
    if skipped_tr or skipped_va:
        print(
            f"[MIL Fold {fold_idx}] weak_levels_scope={weak_levels_scope}: "
            f"skipped empty bags train={skipped_tr}, val={skipped_va}"
        )

    for r in train_records:
        if r['patient_id'] in rare_challenge:
            raise RuntimeError(f"Rare patient {r['patient_id']} leaked into strong train!")

    if smoke_test:
        train_records = train_records[:16]
        val_records = val_records[:8]
        weak_train_bags = weak_train_bags[:2]
        weak_val_bags = weak_val_bags[:2]
        epochs = 2
        batch_size = 4

    weak_train_active = (
        [b for b in weak_train_bags if str(b['patient_label']).upper() != 'C']
        if freeze_backbone
        else weak_train_bags
    )

    train_ds = AOSpineTriROIDataset(train_records, augment=not smoke_test, ch4_dropout_prob=ch4_dropout_prob)
    val_ds = AOSpineTriROIDataset(val_records, augment=False, ch4_dropout_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    device = torch.device('cuda' if (device_name == 'auto' and torch.cuda.is_available()) else ('cpu' if device_name == 'auto' else device_name))

    # Positive class weights matching Stage 3/5 formula on strong cohort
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
        pw_c.append(1.0 if eff_pos == 0.0 else float(np.clip(np.sqrt(eff_neg / max(eff_pos, 1.0)), 1.0, 3.0)))
    pos_weight_concepts = torch.tensor(pw_c, dtype=torch.float32)

    if freeze_backbone:
        num_ord = 6
        model = DualStreamAOSpineNet(
            in_channels=5,
            feature_dim=128,
            tb_arch_only=False,
            num_ordinal_classes=num_ord,
            use_wide_axial=True,
        ).to(device)
        base_pt = Path(base_models_dir) / f'aospine_dualstream_fold{fold_idx}.pt'
        load_frozen_backbone_fold(model, base_pt, map_location=device)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
    else:
        num_ord = len(ORDINAL_CLASSES_8)
        model = DualStreamAOSpineNet(
            in_channels=5,
            feature_dim=128,
            tb_arch_only=False,
            num_ordinal_classes=num_ord,
            use_wide_axial=True,
        ).to(device)
        trainable_params = list(model.parameters())

    criterion = MaskedMultiConceptLoss(
        fracture_weight=0.5,
        pos_weight_concepts=pos_weight_concepts,
        pos_weight_frac=pos_weight_frac,
        hard_negative_weight=hard_neg_w,
        normal_concept_weight=normal_concept_w,
        ordinal_weight=0.25,
        ordinal_under_triage_alpha=1.5,
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(
        f"\n[MIL Fold {fold_idx}] freeze_backbone={freeze_backbone} | weak_scope={weak_levels_scope} | "
        f"Strong train={len(train_records)}, val={len(val_records)} | "
        f"Weak bags active_train={len(weak_train_active)}/{len(weak_train_bags)}, val={len(weak_val_bags)} | "
        f"device={device} | seed={fold_seed}"
    )

    best_val_loss = float('inf')
    best_weights = None
    best_eval: dict[str, Any] = {}
    epoch_history = []
    rng = np.random.RandomState(fold_seed)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        _set_model_train_mode(model, freeze_backbone=freeze_backbone)
        bag_order = rng.permutation(len(weak_train_active)).tolist() if weak_train_active else []
        bag_ptr = 0
        tr_strong_losses, tr_weak_losses, tr_total_losses = [], [], []

        for batch in train_loader:
            b = batch['body_roi'].to(device)
            a = batch['arch_roi'].to(device)
            ax = batch['axial_roi'].to(device)
            y_c = batch['y_concepts'].to(device)
            m_c = batch['concept_mask'].to(device)
            is_f = batch['is_fractured'].to(device)
            y_ord = batch['y_ordinal'].to(device)
            aux_m = batch['aux_mask'].to(device)

            optimizer.zero_grad()
            out_s = model(b, a, ax)
            if freeze_backbone:
                loss_s = compute_strong_aux_loss(out_s, aux_m)
            else:
                loss_s = criterion(out_s, y_c, m_c, is_f, y_ordinal=y_ord) + strong_aux_weight * compute_strong_aux_loss(out_s, aux_m)

            if bag_order:
                bag = weak_train_active[bag_order[bag_ptr % len(bag_order)]]
                bag_ptr += 1
                wb, wa, wax = _load_weak_bag_tensors(
                    bag, augment=not smoke_test, ch4_dropout_prob=ch4_dropout_prob
                )
                wb, wa, wax = wb.to(device), wa.to(device), wax.to(device)
                out_w = model(wb, wa, wax)
                if freeze_backbone:
                    loss_w = compute_weak_aux_mil_loss(out_w, bag['patient_label'], tau=tau, device=device)
                else:
                    loss_w = compute_weak_bag_mil_loss(out_w, bag['patient_label'], tau=tau, device=device)
                loss = loss_s + lambda_weak * loss_w
                w_val = float(loss_w.item())
            else:
                loss = loss_s
                w_val = 0.0

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected in fold {fold_idx} epoch {ep}!")

            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()

            tr_strong_losses.append(float(loss_s.item()))
            tr_weak_losses.append(w_val)
            tr_total_losses.append(float(loss.item()))

        scheduler.step()
        val_metrics = _evaluate_fold(
            model,
            val_loader,
            weak_val_bags,
            criterion,
            device,
            strong_aux_weight=strong_aux_weight,
            lambda_weak=lambda_weak,
            tau=tau,
            freeze_backbone=freeze_backbone,
        )
        v_loss = float(val_metrics['total_val_loss'])
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_eval = val_metrics

        epoch_history.append({
            'epoch': ep,
            'train_total': round(float(np.mean(tr_total_losses)), 4),
            'train_strong': round(float(np.mean(tr_strong_losses)), 4),
            'train_weak': round(float(np.mean(tr_weak_losses)), 4),
            'val_total': v_loss,
            'val_strong': val_metrics['strong_val_loss'],
            'val_weak': val_metrics['weak_val_loss'],
        })
        if ep % 5 == 0 or ep == epochs or smoke_test:
            wd = val_metrics['weak_bag_diagnostics']
            print(
                f"  Epoch [{ep:02d}/{epochs:02d}] "
                f"Tr: {epoch_history[-1]['train_total']:.4f} (S={epoch_history[-1]['train_strong']:.4f}, W={epoch_history[-1]['train_weak']:.4f}) | "
                f"Val: {v_loss:.4f} (Best={best_val_loss:.4f}) | "
                f"A0_proc={wd['a0_max_p_process_mean']} vs {wd['non_a0_max_p_process_mean']} | "
                f"A2_split={wd['a2_max_p_split_mean']} vs {wd['non_a2_max_p_split_mean']}"
            )

    elapsed = time.perf_counter() - t0
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    model.is_trained_checkpoint = True

    out_pt = models_dir / f"aospine_dualstream_fold{fold_idx}.pt"
    torch.save(model.state_dict(), str(out_pt))
    print(f"[MIL Fold {fold_idx}] Done in {elapsed:.1f}s | Best Val={best_val_loss:.4f} | Saved: {out_pt}")

    return {
        'fold_id': fold_idx,
        'seed': fold_seed,
        'epochs': epochs,
        'best_val_loss': round(best_val_loss, 4),
        'total_time_seconds': round(elapsed, 2),
        'model_path': str(out_pt),
        'pos_weight_concepts': [round(float(x), 4) for x in pos_weight_concepts.tolist()],
        'pos_weight_frac': round(pos_weight_frac, 4),
        'best_val_metrics': best_eval,
        'epoch_history': epoch_history,
        'use_wide_axial': True,
        'num_ordinal_classes': num_ord,
        'freeze_backbone': bool(freeze_backbone),
        'weak_levels_scope': weak_levels_scope,
        'skipped_empty_weak_bags': {'train': skipped_tr, 'val': skipped_va},
        'ch4_dropout_prob': ch4_dropout_prob,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 5-Fold 3-Branch Mixed-Supervision MIL AO Spine Net.")
    parser.add_argument('--splits', type=Path, default=ROOT / 'data/processed/aospine_splits_8class_mil.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/aospine_rois_8class/manifest_mil.json')
    parser.add_argument('--models-dir', type=Path, default=ROOT / '.tmp/stage6_mil_8class/models')
    parser.add_argument('--all-folds', action='store_true', default=False)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--lambda-weak', type=float, default=0.5)
    parser.add_argument('--strong-aux-weight', type=float, default=0.25)
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--ch4-dropout', type=float, default=0.30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--smoke-test', action='store_true', default=False)
    parser.add_argument('--freeze-backbone', action='store_true', default=False, help='Freeze base 2-branch weights from models/ and train only wide-axial branch')
    parser.add_argument('--weak-levels-scope', choices=['all', 't10-l5'], default='all', help='Restrict weak bag instances to T10-L5 to match CNN inference domain')
    args = parser.parse_args()

    _assert_safe_output_dir(args.models_dir)
    splits_data = json.loads(args.splits.read_text(encoding='utf-8'))
    manifest_data = json.loads(args.manifest.read_text(encoding='utf-8'))

    fold_ids = list(range(len(splits_data['folds']))) if args.all_folds else [args.fold]
    summaries = []
    for fid in fold_ids:
        res = train_fold_mil(
            fold_idx=fid,
            splits_data=splits_data,
            manifest_data=manifest_data,
            models_dir=args.models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_weak=args.lambda_weak,
            strong_aux_weight=args.strong_aux_weight,
            tau=args.tau,
            ch4_dropout_prob=args.ch4_dropout,
            seed=args.seed,
            device_name=args.device,
            smoke_test=args.smoke_test,
            freeze_backbone=args.freeze_backbone,
            weak_levels_scope=args.weak_levels_scope,
            base_models_dir=ROOT / 'models',
        )
        summaries.append(res)

    arch_str = (
        'DualStreamAOSpineNet(use_wide_axial=True, num_ordinal_classes=6, tb_arch_only=False, freeze_backbone=True)'
        if args.freeze_backbone
        else 'DualStreamAOSpineNet(use_wide_axial=True, num_ordinal_classes=8, tb_arch_only=False)'
    )
    summary_out = {
        'total_folds_trained': len(summaries),
        'architecture': arch_str,
        'hyperparameters': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'lambda_weak': args.lambda_weak,
            'strong_aux_weight': args.strong_aux_weight,
            'tau': args.tau,
            'ch4_dropout_prob': args.ch4_dropout,
            'freeze_backbone': bool(args.freeze_backbone),
            'weak_levels_scope': args.weak_levels_scope,
            'aux_mil_pos_weights': AUX_MIL_POS_WEIGHTS if args.freeze_backbone else None,
            'mil_head_pos_weights': None if args.freeze_backbone else MIL_HEAD_POS_WEIGHTS,
            'ordinal_weight': 0.0 if args.freeze_backbone else 0.25,
            'ordinal_under_triage_alpha': 1.5,
            'normal_concept_weight': 0.50,
            'hard_negative_weight': 1.5,
        },
        'zero_leakage_verified': True,
        'fold_summaries': summaries,
    }
    summary_path = args.models_dir / 'training_mil_5fold_summary.json'
    summary_path.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\nSaved MIL training summary: {summary_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
