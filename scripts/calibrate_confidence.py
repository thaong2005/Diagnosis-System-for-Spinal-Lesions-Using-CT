#!/usr/bin/env python3
"""Post-hoc 5-Fold Out-Of-Fold Temperature Scaling calibration (Zero Leakage).

Optimizes a single scalar temperature T_k in [0.25, 2.0] per fold on train_patient_ids
by minimizing Negative Log-Likelihood (NLL), evaluates NLL / ECE (10 bins) / Brier Score
on val_patient_ids, and exports models/confidence_calibration.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_batch_diagnosis import run_batch_diagnosis, strip_accents
from spinal_ct.aospine_rules import apply_temperature_scaling


def _norm_key(val: str) -> str:
    return strip_accents(val).replace(' ', '').lower()


def compute_nll(records: list[dict[str, Any]], probs_fn: Callable[[dict[str, Any]], dict[str, float]]) -> float:
    losses = []
    for rec in records:
        p = probs_fn(rec)
        p_gt = max(float(p.get(rec['gt_class'], 1e-6)), 1e-6)
        losses.append(-float(np.log(p_gt)))
    return float(np.mean(losses)) if losses else 0.0


def compute_brier(records: list[dict[str, Any]], probs_fn: Callable[[dict[str, Any]], dict[str, float]]) -> float:
    scores = []
    for rec in records:
        p = probs_fn(rec)
        gt = rec['gt_class']
        b = sum((float(v) - (1.0 if k == gt else 0.0)) ** 2 for k, v in p.items())
        scores.append(float(b))
    return float(np.mean(scores)) if scores else 0.0


def compute_ece(
    records: list[dict[str, Any]],
    probs_fn: Callable[[dict[str, Any]], dict[str, float]],
    n_bins: int = 10,
) -> float:
    if not records:
        return 0.0
    confs = []
    accs = []
    for rec in records:
        p = probs_fn(rec)
        pred = rec['pred_class']
        confs.append(float(p.get(pred, 0.0)))
        accs.append(1.0 if pred == rec['gt_class'] else 0.0)
    conf_arr = np.asarray(confs, dtype=np.float64)
    acc_arr = np.asarray(accs, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf_arr >= lo) & (conf_arr <= hi) if i == 0 else (conf_arr > lo) & (conf_arr <= hi)
        if mask.any():
            ece += (float(mask.sum()) / len(conf_arr)) * abs(float(acc_arr[mask].mean()) - float(conf_arr[mask].mean()))
    return float(ece)


def compute_calibration_summary(
    records: list[dict[str, Any]],
    probs_fn: Callable[[dict[str, Any]], dict[str, float]],
) -> dict[str, float]:
    corr_confs: list[float] = []
    incorr_confs: list[float] = []
    for rec in records:
        p = probs_fn(rec)
        c = float(p.get(rec['pred_class'], 0.0))
        if rec['pred_class'] == rec['gt_class']:
            corr_confs.append(c)
        else:
            incorr_confs.append(c)
    return {
        'nll': round(compute_nll(records, probs_fn), 4),
        'ece': round(compute_ece(records, probs_fn, n_bins=10), 4),
        'brier': round(compute_brier(records, probs_fn), 4),
        'mean_conf_correct': round(float(np.mean(corr_confs)) if corr_confs else 0.0, 4),
        'mean_conf_incorrect': round(float(np.mean(incorr_confs)) if incorr_confs else 0.0, 4),
    }


def _optimize_temperature_nll(
    train_records: list[dict[str, Any]],
    t_min: float = 0.25,
    t_max: float = 2.0,
) -> float:
    """Grid + golden-section search minimizing NLL on train_records."""
    def _obj(t: float) -> float:
        return compute_nll(
            train_records,
            lambda rec: (
                apply_temperature_scaling(rec['class_probs'], t)
                if rec['pred_class'] not in ('Normal', 'A0')
                else rec['class_probs']
            ),
        )

    grid = np.linspace(t_min, t_max, 351)
    losses = [_obj(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _obj(c), _obj(d)
    for _ in range(25):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _obj(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _obj(d)
    return round((lo + hi) / 2.0, 4)


def fit_and_save_calibration(
    *,
    oof_h1_json: Path = ROOT / 'data/output/aospine_batch_run/batch_run_results_h1_only_oof.json',
    splits_path: Path = ROOT / 'data/processed/aospine_splits.json',
    output_config: Path = ROOT / 'models/confidence_calibration.json',
    run_oof_if_missing: bool = True,
) -> dict[str, Any]:
    if not oof_h1_json.is_file():
        if not run_oof_if_missing:
            raise FileNotFoundError(f"OOF H1 JSON not found: {oof_h1_json}")
        run_batch_diagnosis(
            oof=True,
            force=True,
            existing_masks_only=True,
            enable_sequence_context=True,
            calibration_temperature=1.0,
            save_per_patient=False,
            output_path=oof_h1_json,
        )

    oof_data = json.loads(oof_h1_json.read_text(encoding='utf-8'))
    if not oof_data.get('singleton_isolated', False) or oof_data.get('failure_count', 0) != 0:
        raise RuntimeError(
            f"OOF H1 JSON invalid: singleton_isolated={oof_data.get('singleton_isolated')}, "
            f"failure_count={oof_data.get('failure_count')}"
        )

    splits_data = json.loads(splits_path.read_text(encoding='utf-8'))
    by_key: dict[str, dict[str, Any]] = {}
    for r in oof_data.get('results') or []:
        diag = r.get('diagnosis')
        if not diag or not diag.get('ground_truth'):
            continue
        top1 = (diag.get('ranked_vertebrae') or [{}])[0]
        key = _norm_key(diag['slug'])
        by_key[key] = {
            'slug': diag['slug'],
            'key': key,
            'gt_class': diag['ground_truth']['true_class'],
            'pred_class': top1['predicted_class'],
            'class_probs': dict(top1['class_probabilities']),
        }

    fold_temps: dict[str, float] = {}
    val_temp_by_key: dict[str, float] = {}

    for f in splits_data['folds']:
        fid = int(f['fold_id'])
        tr_recs = [by_key[_norm_key(p)] for p in f['train_patient_ids'] if _norm_key(p) in by_key]
        va_keys = [_norm_key(p) for p in f['val_patient_ids'] if _norm_key(p) in by_key]
        t_k = _optimize_temperature_nll(tr_recs)
        fold_temps[str(fid)] = t_k
        for vk in va_keys:
            val_temp_by_key[vk] = t_k

    for rp in splits_data.get('rare_class_challenge_set') or []:
        rk = _norm_key(rp)
        if rk in by_key:
            val_temp_by_key[rk] = fold_temps['0']

    all_recs = [by_key[k] for k in sorted(by_key)]
    before_stats = compute_calibration_summary(all_recs, lambda rec: rec['class_probs'])
    after_stats = compute_calibration_summary(
        all_recs,
        lambda rec: (
            apply_temperature_scaling(rec['class_probs'], val_temp_by_key.get(rec['key'], 1.0))
            if rec['pred_class'] not in ('Normal', 'A0')
            else rec['class_probs']
        ),
    )

    temps_list = [fold_temps[str(f['fold_id'])] for f in splits_data['folds']]
    t_prod = round(float(np.median(temps_list)), 4)
    t_mean = round(float(np.mean(temps_list)), 4)

    payload = {
        'method': 'temperature_scaling',
        'enabled': True,
        'temperature': t_prod,
        'mean_fold_temperature': t_mean,
        'fold_temperatures': fold_temps,
        'oof_cases': len(all_recs),
        'oof_nll_before': before_stats['nll'],
        'oof_nll_after': after_stats['nll'],
        'oof_ece_before': before_stats['ece'],
        'oof_ece_after': after_stats['ece'],
        'oof_brier_before': before_stats['brier'],
        'oof_brier_after': after_stats['brier'],
        'oof_mean_conf_correct_before': before_stats['mean_conf_correct'],
        'oof_mean_conf_correct_after': after_stats['mean_conf_correct'],
        'oof_mean_conf_incorrect_before': before_stats['mean_conf_incorrect'],
        'oof_mean_conf_incorrect_after': after_stats['mean_conf_incorrect'],
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Saved calibration config -> {output_config}")
    print(f"Fold temperatures: {fold_temps} | T_prod (median) = {t_prod:.4f}")
    print(f"OOF (N={len(all_recs)}) Before: {before_stats}")
    print(f"OOF (N={len(all_recs)}) After : {after_stats}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--oof-h1-json',
        type=Path,
        default=ROOT / 'data/output/aospine_batch_run/batch_run_results_h1_only_oof.json',
        help='OOF results JSON after Step 1 (T=1.0). Generated automatically if missing.',
    )
    parser.add_argument('--splits', type=Path, default=ROOT / 'data/processed/aospine_splits.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'models/confidence_calibration.json')
    args = parser.parse_args()

    fit_and_save_calibration(
        oof_h1_json=args.oof_h1_json,
        splits_path=args.splits,
        output_config=args.output,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
