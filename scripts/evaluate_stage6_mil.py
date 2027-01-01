"""Isolated Evaluation for Stage 6 3-Branch MIL 8-Class Models (OOF N=52 + No-Fx + Weak-Val N=43).

Hard guarantees:
- NEVER modifies models/ or per-patient diagnosis_result.json files.
- Enforces strict global singleton isolation (_INFERENCE_ENGINE / _PROTOTYPE_BANK / _SEQUENCE_CONTEXT_ENGINE == None).
- Exports anonymized summary JSON to .tmp/stage6_mil_8class/eval/stage6_mil_evaluation.json (0 PHI).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.evaluate_aospine_baseline import discover_patient_cases
from scripts.run_batch_diagnosis import (
    _load_oof_engine_and_bank,
    compute_binary_triage_metrics,
    load_ct,
    normalize_class_name,
    run_batch_diagnosis,
    run_morphometry_and_classification,
    select_best_series,
    slugify,
    strip_accents,
)
from spinal_ct.aospine_model import (
    DualStreamAOSpineNet,
    EnsembleCPUInferenceEngine,
)
from spinal_ct.aospine_rules import load_confidence_calibration_temperature
from spinal_ct.localization import LEVELS
from spinal_ct.prototype_bank import AOSpinePrototypeBank
import spinal_ct.morphometry as morph_mod
import spinal_ct.sequence_context as seq_mod

WEAK_TRUE_ORDER = ['A0', 'A1', 'A2', 'C']
PRED_9_ORDER = ['Normal', 'A0', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'C']
INSTABILITY_CLASSES = ('C', 'B3', 'B2', 'A4')


def _find_best_mask(output_root: Path, slug: str) -> Path | None:
    out_dvcs = output_root / slug / 'dinh_vi_cot_song'
    if not out_dvcs.is_dir():
        return None
    key_fn = lambda p: (1 if '1.5mm' in str(p).lower() else 0, p.stat().st_mtime, p.stat().st_size)
    v_masks = sorted(out_dvcs.glob('**/vertebrae.nii.gz'), key=key_fn, reverse=True)
    if v_masks:
        return v_masks[0]
    c_masks = sorted(out_dvcs.glob('**/consensus.nii.gz'), key=key_fn, reverse=True)
    return c_masks[0] if c_masks else None


def _clear_singletons() -> None:
    morph_mod._INFERENCE_ENGINE = None
    morph_mod._PROTOTYPE_BANK = None
    seq_mod._SEQUENCE_CONTEXT_ENGINE = None


def _evaluate_no_fracture(
    models_dir: Path,
    raw_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    nf_dir = raw_root / 'No fracture'
    nf_cases = sorted([d for d in nf_dir.iterdir() if d.is_dir()]) if nf_dir.is_dir() else []

    _clear_singletons()
    ens_models = []
    for k in range(5):
        m = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        m.load_checkpoint(models_dir / f'aospine_dualstream_fold{k}.pt')
        m.eval()
        ens_models.append(m)
    ens_engine = EnsembleCPUInferenceEngine(ens_models)
    prod_bank = AOSpinePrototypeBank().load(ROOT / 'models' / 'aospine_prototype_bank.json')
    prod_seq = seq_mod.get_sequence_context_engine(use_ensemble=True, models_dir=ROOT / 'models')
    prod_temp = load_confidence_calibration_temperature()

    details = []
    tn_count = 0
    for idx, p_dir in enumerate(nf_cases, 1):
        slug = slugify(p_dir.name)
        mask_path = _find_best_mask(output_root, slug)
        if mask_path is None:
            details.append({'anon_id': f'NF_{idx:02d}', 'status': 'MISSING_MASK'})
            continue
        ser = select_best_series(p_dir, mask_path=mask_path)
        ct_img = load_ct(p_dir, ser['uid'])
        diag = run_morphometry_and_classification(
            mask_path,
            ct_img,
            patient_id=f'NF_{idx:02d}',
            spine_levels=LEVELS,
            inference_engine=ens_engine,
            prototype_bank=prod_bank,
            sequence_context_engine=prod_seq,
            enable_sequence_context=True,
            calibration_temperature=prod_temp,
        )
        top1 = diag['ranked_vertebrae'][0]
        pred_cls = normalize_class_name(top1['predicted_class'])
        pred_canon = 'Normal' if pred_cls == 'NORMAL' else pred_cls
        is_tn = (pred_canon == 'Normal')
        if is_tn:
            tn_count += 1

        fold_preds = {}
        for k in range(5):
            fe, fb = _load_oof_engine_and_bank(
                k, models_dir=models_dir, banks_dir=ROOT / 'data/processed/prototype_banks'
            )
            fseq = seq_mod.get_sequence_context_engine(
                model_path=ROOT / 'models' / f'seq_context_fold_{k}.pt', use_ensemble=False
            )
            fd = run_morphometry_and_classification(
                mask_path,
                ct_img,
                patient_id=f'NF_{idx:02d}',
                spine_levels=LEVELS,
                inference_engine=fe,
                prototype_bank=fb,
                sequence_context_engine=fseq,
                enable_sequence_context=True,
                calibration_temperature=load_confidence_calibration_temperature(fold_id=k),
            )
            ft1 = fd['ranked_vertebrae'][0]
            fcls = normalize_class_name(ft1['predicted_class'])
            fold_preds[str(k)] = 'Normal' if fcls == 'NORMAL' else fcls

        details.append({
            'anon_id': f'NF_{idx:02d}',
            'status': 'OK',
            'top1_level': top1['level'],
            'top1_class': pred_canon,
            'top1_confidence': round(float(top1['confidence']), 4),
            'is_tn': is_tn,
            'per_fold_preds': fold_preds,
        })

    _clear_singletons()
    total = sum(1 for d in details if d['status'] == 'OK')
    return {
        'total': total,
        'tn': tn_count,
        'fp': total - tn_count,
        'specificity': round(tn_count / total, 4) if total > 0 else None,
        'cases': details,
    }


def _summarize_weak_bucket(
    cm: np.ndarray,
    anon_records: list[dict[str, Any]],
    y_true_a1c_pos: list[bool],
    y_pred_a1c_pos: list[bool],
    proc_vals_by_cls: dict[str, list[float]],
    split_vals_by_cls: dict[str, list[float]],
    singleton_isolated: bool,
) -> dict[str, Any]:
    p_idx_map = {c: i for i, c in enumerate(PRED_9_ORDER)}
    t_idx_map = {c: i for i, c in enumerate(WEAK_TRUE_ORDER)}
    per_class_recall = {}
    for i, c in enumerate(WEAK_TRUE_ORDER):
        row_sum = int(cm[i].sum())
        tp = int(cm[i, p_idx_map[c]])
        per_class_recall[c] = {
            'hits': tp,
            'total': row_sum,
            'recall': round(tp / row_sum, 4) if row_sum > 0 else 0.0,
        }
    triage_a1_c = compute_binary_triage_metrics(y_true_a1c_pos, y_pred_a1c_pos)
    c_row_idx = t_idx_map['C']
    c_triage_hits = int(sum(cm[c_row_idx, p_idx_map[k]] for k in INSTABILITY_CLASSES))
    c_total = int(cm[c_row_idx].sum())
    return {
        'total_bags': len(anon_records),
        'singleton_isolated': singleton_isolated,
        'true_order': WEAK_TRUE_ORDER,
        'pred_order': PRED_9_ORDER,
        'confusion_matrix_4x9': cm.tolist(),
        'per_class_recall': per_class_recall,
        'c_triage_sensitivity': {
            'hits': c_triage_hits,
            'total': c_total,
            'sensitivity': round(c_triage_hits / c_total, 4) if c_total > 0 else 0.0,
        },
        'surgical_triage_a1_plus_c': triage_a1_c,
        'dl_concept_max_means': {
            c: {
                'mean_max_p_process': round(float(np.mean(proc_vals_by_cls[c])), 4) if proc_vals_by_cls[c] else 0.0,
                'mean_max_p_split': round(float(np.mean(split_vals_by_cls[c])), 4) if split_vals_by_cls[c] else 0.0,
            }
            for c in WEAK_TRUE_ORDER
        },
        'cases': anon_records,
    }


def _evaluate_weak_val(
    models_dir: Path,
    splits_data: dict[str, Any],
    manifest_data: dict[str, Any],
    raw_root: Path,
    output_root: Path,
    *,
    main_models_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    _clear_singletons()
    raw_by_slug = {strip_accents(c.name): c for c in discover_patient_cases(raw_root)}
    fold_for_weak: dict[str, int] = {}
    for f in splits_data['folds']:
        fid = int(f['fold_id'])
        w_tr = set(f['weak_train_bags'])
        for pid in f['weak_val_bags']:
            if pid in w_tr:
                raise RuntimeError(f"Weak leakage detected for fold {fid}!")
            fold_for_weak[pid] = fid

    engines: dict[int, Any] = {}
    main_engines: dict[int, Any] = {}
    banks: dict[int, Any] = {}
    seq_engines: dict[int, Any] = {}
    for k in range(len(splits_data['folds'])):
        engines[k], banks[k] = _load_oof_engine_and_bank(
            k, models_dir=models_dir, banks_dir=ROOT / 'data/processed/prototype_banks'
        )
        if main_models_dir is not None:
            main_engines[k], _ = _load_oof_engine_and_bank(
                k, models_dir=main_models_dir, banks_dir=ROOT / 'data/processed/prototype_banks'
            )
        seq_engines[k] = seq_mod.get_sequence_context_engine(
            model_path=ROOT / 'models' / f'seq_context_fold_{k}.pt', use_ensemble=False
        )

    t_idx_map = {c: i for i, c in enumerate(WEAK_TRUE_ORDER)}
    p_idx_map = {c: i for i, c in enumerate(PRED_9_ORDER)}

    def _new_acc():
        return {
            'cm': np.zeros((len(WEAK_TRUE_ORDER), len(PRED_9_ORDER)), dtype=int),
            'records': [],
            'yt': [],
            'yp': [],
            'proc': {c: [] for c in WEAK_TRUE_ORDER},
            'split': {c: [] for c in WEAK_TRUE_ORDER},
        }

    cand_acc = _new_acc()
    main_acc = _new_acc() if main_models_dir is not None else None
    lbl_counters: dict[str, int] = {c: 0 for c in WEAK_TRUE_ORDER}

    def _record_one(acc: dict[str, Any], diag: dict[str, Any], anon_id: str, fid: int, true_cls: str) -> tuple[str, str, float, float, float]:
        ranked = diag['ranked_vertebrae']
        top1 = ranked[0]
        pred_norm = normalize_class_name(top1['predicted_class'])
        pred_cls = 'Normal' if pred_norm == 'NORMAL' else pred_norm
        if true_cls in t_idx_map and pred_cls in p_idx_map:
            acc['cm'][t_idx_map[true_cls], p_idx_map[pred_cls]] += 1

        max_dl_proc = 0.0
        max_dl_split = 0.0
        for ev in ranked:
            raw_dl = ((ev.get('fusion_diagnostics') or {}).get('raw_p_dl') or {})
            max_dl_proc = max(max_dl_proc, float(raw_dl.get('p_process', 0.0)))
            max_dl_split = max(max_dl_split, float(raw_dl.get('p_split', 0.0)))
        acc['proc'][true_cls].append(max_dl_proc)
        acc['split'][true_cls].append(max_dl_split)
        if true_cls in ('A1', 'C'):
            acc['yt'].append(true_cls == 'C')
            acc['yp'].append(pred_cls in INSTABILITY_CLASSES)
        acc['records'].append({
            'anon_id': anon_id,
            'fold_id': fid,
            'true_class': true_cls,
            'top1_level': top1['level'],
            'pred_class': pred_cls,
            'top1_confidence': round(float(top1['confidence']), 4),
            'max_dl_p_process': round(max_dl_proc, 4),
            'max_dl_p_split': round(max_dl_split, 4),
        })
        return str(top1['level']), pred_cls, float(top1['confidence']), max_dl_proc, max_dl_split

    bags_sorted = sorted(manifest_data['weak_bags'], key=lambda b: (b['patient_label'], b['patient_id']))
    print(f"\n=== ĐÁNH GIÁ 5-FOLD WEAK-VAL (N = {len(bags_sorted)}, include_main={main_models_dir is not None}) ===")
    for i, bag in enumerate(bags_sorted, 1):
        pid = str(bag['patient_id'])
        true_cls = str(bag['patient_label']).upper()
        lbl_counters[true_cls] += 1
        anon_id = f"W_{true_cls}_{lbl_counters[true_cls]:02d}"
        fid = fold_for_weak[pid]

        c_dir = raw_by_slug[pid]
        slug = slugify(c_dir.name)
        mask_path = _find_best_mask(output_root, slug)
        if mask_path is None:
            raise FileNotFoundError(f"Missing mask for weak bag {anon_id} (fold {fid}).")
        ser = select_best_series(c_dir, mask_path=mask_path)
        ct_img = load_ct(c_dir, ser['uid'])
        cal_temp = load_confidence_calibration_temperature(fold_id=fid)

        diag_cand = run_morphometry_and_classification(
            mask_path,
            ct_img,
            patient_id=anon_id,
            spine_levels=LEVELS,
            inference_engine=engines[fid],
            prototype_bank=banks[fid],
            sequence_context_engine=seq_engines[fid],
            enable_sequence_context=True,
            calibration_temperature=cal_temp,
        )
        c_lvl, c_cls, c_conf, c_proc, c_split = _record_one(cand_acc, diag_cand, anon_id, fid, true_cls)

        main_note = ''
        if main_acc is not None:
            diag_main = run_morphometry_and_classification(
                mask_path,
                ct_img,
                patient_id=anon_id,
                spine_levels=LEVELS,
                inference_engine=main_engines[fid],
                prototype_bank=banks[fid],
                sequence_context_engine=seq_engines[fid],
                enable_sequence_context=True,
                calibration_temperature=cal_temp,
            )
            m_lvl, m_cls, m_conf, _, _ = _record_one(main_acc, diag_main, anon_id, fid, true_cls)
            main_note = f" | Main={m_lvl} {m_cls} ({m_conf:.1%})"

        print(
            f"  [{i:02d}/{len(bags_sorted)}] {anon_id} (Fold {fid}): "
            f"True={true_cls} -> Cand={c_lvl} {c_cls} ({c_conf:.1%}) "
            f"[max_p_proc={c_proc:.3f}, max_p_split={c_split:.3f}]{main_note}"
        )

    singleton_isolated = bool(
        morph_mod._INFERENCE_ENGINE is None
        and morph_mod._PROTOTYPE_BANK is None
        and seq_mod._SEQUENCE_CONTEXT_ENGINE is None
    )
    _clear_singletons()

    cand_summary = _summarize_weak_bucket(
        cand_acc['cm'], cand_acc['records'], cand_acc['yt'], cand_acc['yp'],
        cand_acc['proc'], cand_acc['split'], singleton_isolated,
    )
    main_summary = (
        _summarize_weak_bucket(
            main_acc['cm'], main_acc['records'], main_acc['yt'], main_acc['yp'],
            main_acc['proc'], main_acc['split'], singleton_isolated,
        )
        if main_acc is not None
        else None
    )
    return cand_summary, main_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated GO/NO-GO evaluation for Stage 6 MIL models.")
    parser.add_argument('--models-dir', type=Path, default=ROOT / '.tmp/stage6_mil_8class/models')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data/processed/aospine_splits_8class_mil.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/aospine_rois_8class/manifest_mil.json')
    parser.add_argument('--eval-dir', type=Path, default=ROOT / '.tmp/stage6_mil_8class/eval')
    parser.add_argument('--main-baseline', type=Path, default=ROOT / 'data/output/aospine_batch_run/batch_run_results_calibration_oof.json')
    parser.add_argument('--include-main-weak-baseline', action='store_true', default=False, help='Also evaluate main models/ fold checkpoints on the 43 Weak-Val bags')
    args = parser.parse_args()

    args.eval_dir.mkdir(parents=True, exist_ok=True)
    oof_out = args.eval_dir / 'batch_run_results_stage6_oof.json'

    print("=== [1/3] 5-FOLD OOF TRÊN 52 CA CHUẨN (ISOLATED, --no-save-per-patient) ===")
    oof_res = run_batch_diagnosis(
        oof=True,
        force=True,
        existing_masks_only=True,
        save_per_patient=False,
        models_dir=args.models_dir,
        splits_path=args.splits,
        output_path=oof_out,
        enable_sequence_context=True,
    )

    print("\n=== [2/3] KIỂM TRA CA ĐỐI CHỨNG ÂM TÍNH (No fracture) ===")
    nf_res = _evaluate_no_fracture(args.models_dir, ROOT / 'data/raw', ROOT / 'data/output')
    print(f"No fracture: TN={nf_res['tn']}/{nf_res['total']} (Spec={nf_res['specificity']})")

    splits_data = json.loads(args.splits.read_text(encoding='utf-8'))
    manifest_data = json.loads(args.manifest.read_text(encoding='utf-8'))
    print("\n=== [3/3] 5-FOLD WEAK-VAL TRÊN 43 TÚI MỚI ===")
    weak_res, main_weak_res = _evaluate_weak_val(
        args.models_dir,
        splits_data,
        manifest_data,
        ROOT / 'data/raw',
        ROOT / 'data/output',
        main_models_dir=(ROOT / 'models') if args.include_main_weak_baseline else None,
    )

    baseline = json.loads(args.main_baseline.read_text(encoding='utf-8')) if args.main_baseline.is_file() else {}

    # Evaluate GO / NO-GO gates
    oof_acc = float(oof_res['classification_6class']['accuracy'])
    oof_joint = float(oof_res['localization']['joint_top1_6class_accuracy'])
    oof_top1 = float(oof_res['localization']['top1_accuracy'])
    nf_spec = float(nf_res['specificity']) if nf_res['specificity'] is not None else 0.0
    a0_rec = float(weak_res['per_class_recall']['A0']['recall'])
    a2_rec = float(weak_res['per_class_recall']['A2']['recall'])
    c_triage_sens = float(weak_res['c_triage_sensitivity']['sensitivity'])

    gates = {
        'oof_6class_acc_ge_46_2': oof_acc >= 0.4615,
        'oof_joint_ge_42_3': oof_joint >= 0.4231,
        'oof_top1_ge_86_5': oof_top1 >= 0.8654,
        'no_fracture_spec_100': nf_spec >= 1.0,
        'weak_a0_recall_ge_40': a0_rec >= 0.40,
        'weak_a2_recall_ge_50': a2_rec >= 0.50,
        'weak_c_triage_sens_100': c_triage_sens >= 1.0,
    }
    decision = 'GO' if all(gates.values()) else 'NO-GO'

    report = {
        'decision': decision,
        'gates': gates,
        'oof_52': {
            'singleton_isolated': oof_res['singleton_isolated'],
            'evaluated_cases': oof_res['evaluated_cases'],
            'localization': oof_res['localization'],
            'lesion_detection': oof_res['lesion_detection'],
            'classification_6class': oof_res['classification_6class'],
            'surgical_instability_triage': oof_res['surgical_instability_triage']['instability_c_b3_b2_a4'],
            'mean_diagnosis_seconds': oof_res.get('mean_diagnosis_seconds'),
        },
        'main_baseline_52': {
            'localization': baseline.get('localization'),
            'lesion_detection': baseline.get('lesion_detection'),
            'classification_6class': baseline.get('classification_6class'),
            'surgical_instability_triage': (baseline.get('surgical_instability_triage') or {}).get('instability_c_b3_b2_a4'),
        },
        'no_fracture_control': nf_res,
        'weak_val_43': weak_res,
    }
    if main_weak_res is not None:
        report['main_baseline_weak_43'] = main_weak_res

    summary_path = args.eval_dir / 'stage6_mil_evaluation.json'
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\n=== KẾT LUẬN TỰ ĐỘNG: {decision} ===")
    print(json.dumps(gates, indent=2))
    print(f"Saved: {summary_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
