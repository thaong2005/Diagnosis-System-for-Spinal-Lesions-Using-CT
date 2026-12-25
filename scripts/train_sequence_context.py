#!/usr/bin/env python3
"""Train 5-fold SpineSequenceContextRefiner strictly on OOF features (Zero Leakage)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_batch_diagnosis import strip_accents
from spinal_ct.aospine_model import AsymmetricEMDSquaredLoss
from spinal_ct.sequence_context import (
    FEATURE_DIM,
    NUM_FOLDS,
    SEQ_CLASSES,
    SEQ_CLASS_TO_IDX,
    SequenceContextInferenceEngine,
    SpineSequenceContextRefiner,
    extract_spine_sequence_features,
)


def _norm_id(val: str) -> str:
    return strip_accents(val).replace(' ', '').lower()


def _build_sequence_sample(diag: dict[str, Any]) -> dict[str, Any] | None:
    ranked = diag.get('ranked_vertebrae') or []
    gt = diag.get('ground_truth') or {}
    true_levels = [str(x).upper() for x in (gt.get('true_levels') or [])]
    true_class = str(gt.get('true_class') or '').strip()

    valid_indices, features, base_loc, base_probs_7 = extract_spine_sequence_features(ranked)
    if len(valid_indices) < 2 or not true_levels:
        return None

    seq_len = len(valid_indices)
    loc_target = np.zeros(seq_len, dtype=np.float32)
    y_cls = np.zeros(seq_len, dtype=np.int64)  # default 0 = Normal

    for seq_i, orig_idx in enumerate(valid_indices):
        lvl = str(ranked[orig_idx].get('level', '')).upper()
        if lvl in true_levels:
            loc_target[seq_i] = 1.0
            if true_class in SEQ_CLASS_TO_IDX:
                y_cls[seq_i] = SEQ_CLASS_TO_IDX[true_class]
            else:
                y_cls[seq_i] = -1

    has_gt_in_seq = bool(loc_target.sum() > 0)
    if has_gt_in_seq:
        loc_target = loc_target / float(loc_target.sum())

    return {
        'slug': str(diag.get('slug', '')),
        'patient_key': _norm_id(str(diag.get('slug', '') or diag.get('patient_id', ''))),
        'true_class': true_class,
        'has_gt_in_seq': has_gt_in_seq,
        'features': features,
        'base_loc': base_loc,
        'base_probs_7': base_probs_7,
        'loc_target': loc_target,
        'y_cls': y_cls,
    }


def _stratified_inner_split(
    samples: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_cls[s['true_class']].append(s)

    inner_train: list[dict[str, Any]] = []
    inner_val: list[dict[str, Any]] = []
    for cls_name in sorted(by_cls):
        grp = list(by_cls[cls_name])
        rng.shuffle(grp)
        if len(grp) <= 2:
            inner_train.extend(grp)
            continue
        n_val = max(1, int(round(len(grp) * val_ratio)))
        n_val = min(n_val, len(grp) - 1)
        inner_val.extend(grp[:n_val])
        inner_train.extend(grp[n_val:])

    if not inner_val and len(inner_train) > 4:
        inner_val.append(inner_train.pop())
    return inner_train, inner_val


def _compute_sequence_loss(
    model: SpineSequenceContextRefiner,
    sample: dict[str, Any],
    emd_loss_fn: AsymmetricEMDSquaredLoss,
    *,
    mode: str = 'loc_only',
) -> torch.Tensor:
    f_t = torch.from_numpy(sample['features'])
    l_t = torch.from_numpy(sample['base_loc'])
    p_t = torch.from_numpy(sample['base_probs_7'])
    loc_tgt = torch.from_numpy(sample['loc_target'])
    y_cls = torch.from_numpy(sample['y_cls'])

    out = model(f_t, l_t, p_t)

    # 1. Localization loss over spine sequence
    if sample['has_gt_in_seq']:
        log_p_loc = F.log_softmax(out['loc_logits'] / 0.5, dim=-1)
        loss_loc = -(loc_tgt * log_p_loc).sum()
    else:
        loss_loc = out['loc_logits'].sum() * 0.0

    if mode == 'loc_only':
        return loss_loc + 0.02 * (out['delta_loc'] ** 2).mean()

    # 2. Asymmetric EMD^2 classification loss (joint mode)
    loss_cls = emd_loss_fn(out['cls_logits'], y_cls)

    # 3. Preserve Normal probabilities on healthy vertebrae
    norm_mask = (y_cls == 0)
    if bool(norm_mask.any()):
        loss_norm = F.mse_loss(out['cls_probs'][norm_mask, 0], p_t[norm_mask, 0])
    else:
        loss_norm = out['cls_probs'].sum() * 0.0

    # 4. Residual magnitude regularization
    loss_reg = 0.02 * (out['delta_loc'] ** 2).mean() + 0.05 * (out['delta_cls'] ** 2).mean()

    return loss_loc + 0.8 * loss_cls + 0.5 * loss_norm + loss_reg


def train_all_folds(
    *,
    oof_json_path: Path = ROOT / 'data/output/aospine_batch_run/batch_run_results_3pillar_oof.json',
    splits_path: Path = ROOT / 'data/processed/aospine_splits.json',
    models_dir: Path = ROOT / 'models',
    summary_out: Path = ROOT / 'data/output/aospine_batch_run/seq_context_loc_only_training_summary.json',
    mode: str = 'loc_only',
    max_epochs: int | None = None,
    patience: int | None = None,
    fixed_epochs: int | None = None,
    lr: float | None = None,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> dict[str, Any]:
    if mode not in ('loc_only', 'joint'):
        raise ValueError(f"Unsupported mode: {mode}")
    if fixed_epochs is not None and int(fixed_epochs) < 1:
        raise ValueError(f"fixed_epochs must be >= 1, got {fixed_epochs}")
    eff_fixed_epochs = int(fixed_epochs) if fixed_epochs is not None else None
    eff_max_epochs = int(max_epochs if max_epochs is not None else (150 if mode == 'loc_only' else 120))
    eff_patience = int(patience if patience is not None else (25 if mode == 'loc_only' else 20))
    eff_lr = float(lr if lr is not None else (2e-3 if mode == 'loc_only' else 3e-3))
    schedule_name = 'fixed_cosine' if eff_fixed_epochs is not None else 'early_stopping'

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    oof_data = json.loads(oof_json_path.read_text(encoding='utf-8'))
    splits_data = json.loads(splits_path.read_text(encoding='utf-8'))

    samples_by_key: dict[str, dict[str, Any]] = {}
    for r in oof_data.get('results') or []:
        diag = r.get('diagnosis')
        if not diag or not diag.get('ground_truth'):
            continue
        s = _build_sequence_sample(diag)
        if s is not None:
            samples_by_key[s['patient_key']] = s

    rare_keys = {
        _norm_id(p)
        for p in (
            splits_data.get('rare_class_challenge_set')
            or splits_data.get('rare_class_challenge_patients')
            or []
        )
    }

    emd_loss_fn = AsymmetricEMDSquaredLoss(under_triage_alpha=1.5, normal_weight=0.35)
    fold_summaries: list[dict[str, Any]] = []
    trained_models: list[SpineSequenceContextRefiner] = []
    param_count = 0
    trainable_params = 0

    for fold in splits_data['folds']:
        fid = int(fold['fold_id'])
        train_keys = {_norm_id(p) for p in fold['train_patient_ids']}
        val_keys = {_norm_id(p) for p in fold['val_patient_ids']}

        # Strict Zero-Leakage verification
        if train_keys & val_keys:
            raise RuntimeError(f"Leakage in fold {fid}: train_keys & val_keys non-empty!")
        if train_keys & rare_keys:
            raise RuntimeError(f"Leakage in fold {fid}: rare_class_challenge_set in train_keys!")

        fold_train_samples = [samples_by_key[k] for k in sorted(train_keys) if k in samples_by_key]
        if eff_fixed_epochs is not None:
            inner_train = list(fold_train_samples)
            inner_val: list[dict[str, Any]] = []
        else:
            inner_train, inner_val = _stratified_inner_split(fold_train_samples, val_ratio=0.15, seed=seed + fid)

        # Compute class_update_mask (freeze classes with support < 3 in inner_train, e.g. A1/B3)
        cls_counts = Counter(s['true_class'] for s in inner_train)
        update_mask = torch.ones(len(SEQ_CLASSES), dtype=torch.float32)
        for idx_c, cname in enumerate(SEQ_CLASSES):
            if cname != 'Normal' and cls_counts.get(cname, 0) < 3:
                update_mask[idx_c] = 0.0

        torch.manual_seed(seed + fid)
        model = SpineSequenceContextRefiner(
            in_features=FEATURE_DIM,
            proj_dim=32,
            hidden_dim=32,
            mode=mode,
            refine_classification=(mode == 'joint'),
        )
        model.class_update_mask.copy_(update_mask)
        if mode == 'loc_only':
            for p in model.head_cls.parameters():
                p.requires_grad = False
            model.raw_gate_cls.requires_grad = False
        param_count = model.count_parameters()
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=eff_lr,
            weight_decay=weight_decay,
        )

        if eff_fixed_epochs is not None:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=eff_fixed_epochs,
                eta_min=1e-4,
            )
            final_train_loss = 0.0
            for epoch in range(1, eff_fixed_epochs + 1):
                model.train()
                rng_ep = random.Random(seed + fid * 1000 + epoch)
                order = list(inner_train)
                rng_ep.shuffle(order)

                train_loss_sum = 0.0
                for s in order:
                    optimizer.zero_grad()
                    loss = _compute_sequence_loss(model, s, emd_loss_fn, mode=mode)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    optimizer.step()
                    train_loss_sum += float(loss.item())
                scheduler.step()
                final_train_loss = train_loss_sum / max(len(order), 1)

            best_epoch = eff_fixed_epochs
            best_val_loss = final_train_loss
        else:
            best_val_loss = float('inf')
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = 0
            no_improve = 0
            final_train_loss = 0.0

            for epoch in range(1, eff_max_epochs + 1):
                model.train()
                rng_ep = random.Random(seed + fid * 1000 + epoch)
                order = list(inner_train)
                rng_ep.shuffle(order)

                train_loss_sum = 0.0
                for s in order:
                    optimizer.zero_grad()
                    loss = _compute_sequence_loss(model, s, emd_loss_fn, mode=mode)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    optimizer.step()
                    train_loss_sum += float(loss.item())
                final_train_loss = train_loss_sum / max(len(order), 1)

                model.eval()
                with torch.no_grad():
                    val_losses = [float(_compute_sequence_loss(model, s, emd_loss_fn, mode=mode).item()) for s in inner_val]
                    val_loss = float(np.mean(val_losses)) if val_losses else final_train_loss

                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= eff_patience:
                        break

            model.load_state_dict(best_state)
        model.eval()
        trained_patient_ids = sorted(train_keys)
        model.trained_patient_ids = trained_patient_ids

        ckpt_path = Path(models_dir) / f'seq_context_fold_{fid}.pt'
        model.save_checkpoint(
            ckpt_path,
            trained_patient_ids=trained_patient_ids,
            metadata={
                'fold_id': fid,
                'mode': mode,
                'schedule': schedule_name,
                'fixed_epochs': eff_fixed_epochs,
                'weight_decay': float(weight_decay),
                'refine_classification': bool(mode == 'joint'),
                'best_epoch': best_epoch,
                'best_inner_val_loss': None if eff_fixed_epochs is not None else round(best_val_loss, 5),
                'final_train_loss': round(final_train_loss, 5),
                'n_inner_train': len(inner_train),
                'n_inner_val': len(inner_val),
                'class_update_mask': update_mask.tolist(),
                'param_count': param_count,
                'trainable_params': trainable_params,
            },
        )
        trained_models.append(model)
        g_loc = float(torch.sigmoid(model.raw_gate_loc).item())
        g_cls = float(torch.sigmoid(model.raw_gate_cls).item())
        fold_summaries.append({
            'fold_id': fid,
            'checkpoint': str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
            'schedule': schedule_name,
            'n_train_patients': len(fold_train_samples),
            'n_inner_train': len(inner_train),
            'n_inner_val': len(inner_val),
            'best_epoch': best_epoch,
            'best_inner_val_loss': None if eff_fixed_epochs is not None else round(best_val_loss, 5),
            'final_train_loss': round(final_train_loss, 5),
            'gate_loc': round(g_loc, 4),
            'gate_cls': round(g_cls, 4),
            'class_update_mask': {c: float(update_mask[i].item()) for i, c in enumerate(SEQ_CLASSES)},
        })
        loss_disp = f"train_loss={final_train_loss:.4f}" if eff_fixed_epochs is not None else f"val_loss={best_val_loss:.4f}"
        print(
            f"[Fold {fid}] train={len(fold_train_samples)} (inner={len(inner_train)}/{len(inner_val)}) | "
            f"ep={best_epoch:3d} ({schedule_name}) | {loss_disp} | "
            f"gate_loc={g_loc:.4f}, gate_cls={g_cls:.4f}"
        )

    # Benchmark CPU latency for single-fold and 5-fold ensemble
    sample_test = next(iter(samples_by_key.values()))
    single_eng = SequenceContextInferenceEngine([trained_models[0]])
    ens_eng = SequenceContextInferenceEngine(trained_models)

    single_times, ens_times = [], []
    for _ in range(25):
        _, _, t_s = single_eng.predict(sample_test['features'], sample_test['base_loc'], sample_test['base_probs_7'])
        _, _, t_e = ens_eng.predict(sample_test['features'], sample_test['base_loc'], sample_test['base_probs_7'])
        single_times.append(t_s)
        ens_times.append(t_e)

    summary = {
        'mode': mode,
        'schedule': schedule_name,
        'fixed_epochs': eff_fixed_epochs,
        'refine_classification': bool(mode == 'joint'),
        'param_count': param_count,
        'trainable_params': trainable_params,
        'feature_dim': FEATURE_DIM,
        'num_folds': NUM_FOLDS,
        'lr': eff_lr,
        'weight_decay': float(weight_decay),
        'patience': None if eff_fixed_epochs is not None else eff_patience,
        'max_epochs': eff_fixed_epochs if eff_fixed_epochs is not None else eff_max_epochs,
        'single_fold_cpu_ms_mean': round(float(np.mean(single_times[3:])), 3),
        'ensemble_5fold_cpu_ms_mean': round(float(np.mean(ens_times[3:])), 3),
        'folds': fold_summaries,
        'trained_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    Path(summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f"\nSaved {NUM_FOLDS} fold checkpoints to {models_dir} | params={param_count} | "
        f"CPU latency: single={summary['single_fold_cpu_ms_mean']} ms, 5-fold={summary['ensemble_5fold_cpu_ms_mean']} ms"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oof-json', type=Path, default=ROOT / 'data/output/aospine_batch_run/batch_run_results_3pillar_oof.json')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data/processed/aospine_splits.json')
    parser.add_argument('--models-dir', type=Path, default=ROOT / 'models')
    parser.add_argument('--mode', choices=['loc_only', 'joint'], default='loc_only', help='Training mode: loc_only (default) or joint (2-branch)')
    parser.add_argument('--lr', type=float, default=None, help='Optional learning rate override')
    parser.add_argument('--patience', type=int, default=None, help='Optional early stopping patience override')
    parser.add_argument('--max-epochs', type=int, default=None, help='Optional max epochs override')
    parser.add_argument('--fixed-epochs', type=int, default=None, help='Train fixed epochs on 100%% fold train set with CosineAnnealingLR (no inner_val)')
    parser.add_argument('--weight-decay', type=float, default=1e-2, help='AdamW weight decay (default: 1e-2)')
    parser.add_argument('--summary-out', type=Path, default=ROOT / 'data/output/aospine_batch_run/seq_context_loc_only_training_summary.json')
    args = parser.parse_args()

    train_all_folds(
        oof_json_path=args.oof_json,
        splits_path=args.splits,
        models_dir=args.models_dir,
        summary_out=args.summary_out,
        mode=args.mode,
        lr=args.lr,
        patience=args.patience,
        max_epochs=args.max_epochs,
        fixed_epochs=args.fixed_epochs,
        weight_decay=args.weight_decay,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
