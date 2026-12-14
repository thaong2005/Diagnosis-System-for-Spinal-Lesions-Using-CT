"""Real 52-Case 5-Fold OOF Ablation Study & 3-Cluster Error Root-Cause Audit.

Evaluates 4 real architectural configurations on the exact 52 CSV-labeled CT cases
using strict 5-Fold Out-Of-Fold (OOF) isolation (Zero Patient Leakage,
_INFERENCE_ENGINE is None, _PROTOTYPE_BANK is None, existing masks only):
1. Model 1 — Rule-Only (Pillar 1): Pure morphometry + fuzzy rules.
2. Model 2 — Pure DL Concept CNN (Pillar 3): Raw fold CNN concept probs into decision tree.
3. Model 3 — 2-Pillar (Pillar 1 + Pillar 2): Rules + Fold Prototype Bank + Guards (CNN off).
4. Model 4 — Full 3-Pillar Fusion (Stage 1 Baseline): Rules + Prototype Bank + CNN + Guards.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import SimpleITK as sitk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_batch_diagnosis import (
    AOSPINE_6CLASSES,
    AOSPINE_GROUPS,
    DEFAULT_RAW_CATEGORIES,
    FRACTURE_CLASSES,
    INTERVENTION_CLASSES,
    ROOT,
    _load_oof_engine_and_bank,
    _read_series_patient_identity,
    compute_binary_triage_metrics,
    compute_evaluation_metrics,
    load_ground_truth_map,
    match_ground_truth_entry,
    normalize_class_name,
    resolve_oof_fold_for_patient,
    select_best_series,
    slugify,
    strip_accents,
    to_group,
)
from spinal_ct.aospine_fusion import fuse_and_classify_spine
from spinal_ct.aospine_rules import compute_anatomical_rule_probabilities, rank_and_classify_spine
from spinal_ct.body_region import propose_plane, same_geometry, sample_parasagittal_slices, sample_plane
from spinal_ct.ct_io import load_ct
from spinal_ct.localization import (
    AOSPINE_CLASSIFIABLE_LEVELS,
    AOSPINE_TARGET_LEVELS,
    LEVELS,
    THORACOLUMBAR_CNN_LEVELS,
    get_region_biomech_config,
)
from spinal_ct.morphometry import (
    BodySession,
    SpineSession,
    _is_regional_prototype_reliable,
    _mask_touches_ct_boundary,
    compute_endplate_deformities,
    compute_intervertebral_metrics,
    ct_fingerprint,
    is_vertebra_fov_truncated,
    measure_heights,
)
from spinal_ct.prototype_bank import extract_roi_prototype_features

MODEL_KEYS = (
    'model_1_rule_only',
    'model_2_pure_dl',
    'model_3_2pillar',
    'model_4_3pillar_full',
)

MODEL_LABELS = {
    'model_1_rule_only': 'Model 1 (Rule-Only)',
    'model_2_pure_dl': 'Model 2 (Pure DL)',
    'model_3_2pillar': 'Model 3 (2-Pillar)',
    'model_4_3pillar_full': 'Model 4 (Full 3-Pillar)',
}


def extract_patient_oof_inputs(
    mask_path: Path,
    ct_image: sitk.Image,
    patient_id: str = 'patient',
    spine_levels: tuple[str, ...] = LEVELS,
    *,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, float] | None] | None, list[dict[str, Any] | None] | None]:
    """Extract intervertebral morphometry, isolated OOF CNN probs, and isolated OOF prototype results."""
    mask_img = sitk.ReadImage(str(mask_path))
    if not same_geometry(ct_image, mask_img):
        raise RuntimeError(f"Mask geometry mismatch for {patient_id}: {mask_path}")

    fp = ct_fingerprint(ct_image)
    spine = SpineSession(patient_id=patient_id)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.SetComputePerimeter(False)
    stats.Execute(mask_img)

    for lvl in spine_levels:
        if lvl not in LEVELS:
            continue
        lbl_id = LEVELS.index(lvl) + 1
        if not stats.HasLabel(lbl_id) or stats.GetNumberOfPixels(lbl_id) < 30:
            continue
        try:
            plane = propose_plane(ct_image, mask_img, lbl_id)
            ct_slice, valid_s, hint = sample_plane(ct_image, plane, mask_img, lbl_id)
            para = sample_parasagittal_slices(ct_image, plane)
            sess = BodySession(
                fp, lvl, 'Baseline', plane, ct_slice, valid_s, hint,
                age_group='adult', parasagittal_slices=para, source_ct=ct_image,
            )
            sess.auto_populate(approve=False, recompute_classification=False)
            spine.add_session(sess)
        except Exception:
            continue

    raw_sessions = spine.sessions.values() if isinstance(spine.sessions, dict) else spine.sessions
    session_list = sorted(
        raw_sessions,
        key=lambda s: LEVELS.index(s.level) if getattr(s, 'level', '') in LEVELS else 999,
    )

    v_metrics_list: list[dict[str, Any]] = []
    for s in session_list:
        if not isinstance(s, BodySession) or len(s.landmarks) != 6:
            continue
        s._ensure_posterior_arch()
        s._ensure_retropulsion()
        h = measure_heights(s.landmarks, s.plane)
        pw_delta = s.retropulsion.get('delta_posterior_mm', 0.0) if s.retropulsion else 0.0
        sp_pt = s.spinous_tip.get('tip_xy_mm') if s.spinous_tip else None
        q_val = s.spinous_tip.get('q_seg', 1.0) if s.spinous_tip else 1.0
        if s.valid is not None and s.posterior_arch_mask is not None and _mask_touches_ct_boundary(s.valid, s.posterior_arch_mask):
            q_val = 0.0
        plane = getattr(s, 'plane', None)
        sp_lps = plane.point_lps(sp_pt) if (plane is not None and sp_pt is not None and hasattr(plane, 'point_lps')) else None
        lm_lps = [plane.point_lps(pt) for pt in s.landmarks] if (plane is not None and s.landmarks and hasattr(plane, 'point_lps')) else None
        up_d, lo_d = compute_endplate_deformities(s.landmarks, body_mask=s.mask, spacing_mm=s.plane.spacing_xy_mm)
        touches_m = _mask_touches_ct_boundary(s.valid, s.mask) if (s.mask is not None and s.mask.any()) else False
        touches_h = _mask_touches_ct_boundary(s.valid, s.hint) if (s.hint is not None and s.hint.any()) else False
        touches_b = bool(touches_m or touches_h)
        area_mm2_val = (
            float(np.sum(s.mask)) * s.plane.spacing_xy_mm[0] * s.plane.spacing_xy_mm[1]
            if (s.mask is not None and s.mask.any() and s.plane is not None)
            else 999.0
        )
        is_trunc = is_vertebra_fov_truncated(s)
        v_metrics_list.append({
            'level': s.level,
            'landmarks': s.landmarks,
            'landmarks_lps': lm_lps,
            'spinous_tip': sp_pt,
            'spinous_tip_lps': sp_lps,
            'plane': plane,
            'q_seg': q_val,
            'delta_posterior_mm': pw_delta,
            'heights': h,
            'area_mm2': area_mm2_val,
            'upper_endplate_deformity_mm': up_d,
            'lower_endplate_deformity_mm': lo_d,
            'touches_ct_boundary': touches_b,
            'is_fov_truncated': is_trunc,
        })

    if not v_metrics_list:
        raise RuntimeError(f"No valid 6-landmark vertebrae extracted for {patient_id}")

    inter_metrics = compute_intervertebral_metrics(v_metrics_list)

    # Isolated fold CNN inference on T10-L5 (never touch global singleton)
    dl_probs_map: dict[str, dict[str, float]] = {}
    if inference_engine is not None:
        sessions_to_infer = []
        body_rois = []
        arch_rois = []
        for s in session_list:
            if isinstance(s, BodySession) and s.mask is not None and s.mask.any() and str(s.level).upper() in THORACOLUMBAR_CNN_LEVELS:
                rois = s.extract_dualstream_rois()
                if rois is not None:
                    sessions_to_infer.append(s)
                    body_rois.append(rois[0])
                    arch_rois.append(rois[1])
        if sessions_to_infer:
            batch_probs, _ = inference_engine.predict_batch(body_rois, arch_rois)
            for sess, probs in zip(sessions_to_infer, batch_probs):
                dl_probs_map[sess.level] = probs

    dl_concept_probs_list = [dl_probs_map.get(m['level']) for m in inter_metrics] if dl_probs_map else None

    # Isolated fold Prototype Bank inference on C3-L5 (never touch global singleton)
    proto_results_map: dict[str, dict[str, Any]] = {}
    if prototype_bank is not None:
        for s in session_list:
            lvl_s = str(s.level).upper()
            if isinstance(s, BodySession) and s.mask is not None and s.mask.any() and lvl_s in AOSPINE_CLASSIFIABLE_LEVELS:
                rois = s.extract_dualstream_rois()
                if rois is not None:
                    feats = extract_roi_prototype_features(rois[0], rois[1])
                    res = prototype_bank.predict(feats, level=s.level)
                    if _is_regional_prototype_reliable(prototype_bank, lvl_s, res):
                        proto_results_map[s.level] = res

    proto_results_list = [proto_results_map.get(m['level']) for m in inter_metrics] if proto_results_map else None
    return inter_metrics, dl_concept_probs_list, proto_results_list


def evaluate_4_ablation_configs(
    inter_metrics: list[dict[str, Any]],
    dl_concept_probs_list: list[dict[str, float] | None] | None,
    proto_results_list: list[dict[str, Any] | None] | None,
) -> dict[str, dict[str, Any]]:
    """Evaluate all 4 ablation configurations on one patient's pre-extracted inputs."""
    outputs: dict[str, dict[str, Any]] = {}

    # Model 1: Rule-Only (Pillar 1)
    t0 = time.perf_counter()
    m1_res = rank_and_classify_spine([dict(m) for m in inter_metrics], fused_concept_probs_list=None)
    t1_ms = (time.perf_counter() - t0) * 1000.0
    m1_rule_by_lvl = {
        str(m.get('level', '')): compute_anatomical_rule_probabilities(m)
        for m in inter_metrics
    }
    m1_q_by_lvl = {str(m.get('level', '')): float(m.get('q_seg', 1.0)) for m in inter_metrics}
    for ev in m1_res.get('ranked_vertebrae', []):
        lvl = str(ev.get('level', ''))
        ev['fusion_diagnostics'] = {
            'raw_p_rule': m1_rule_by_lvl.get(lvl, {}),
            'raw_p_dl': {},
            'prototype_result': {},
            'triggered_guards': [],
            'q_seg': m1_q_by_lvl.get(lvl, 1.0),
        }
    m1_res['latency_ms'] = round(t1_ms, 3)
    outputs['model_1_rule_only'] = m1_res

    # Model 2: Pure DL Concept CNN (Pillar 3 only; neutral zeros on non-CNN levels so Pillar 1 never runs)
    dl_by_lvl: dict[str, dict[str, float] | None] = {}
    pure_dl_list: list[dict[str, float]] = []
    for idx, m in enumerate(inter_metrics):
        lvl = str(m.get('level', ''))
        dl_p = dl_concept_probs_list[idx] if (dl_concept_probs_list and idx < len(dl_concept_probs_list)) else None
        dl_by_lvl[lvl] = dl_p
        if dl_p is not None:
            p_copy = dict(dl_p)
            p_copy.setdefault('p_split', 0.0)
            p_copy['dl_p_fracture'] = round(float(dl_p.get('p_fracture', 0.0)), 4)
            pure_dl_list.append(p_copy)
        else:
            pure_dl_list.append({
                'p_pw': 0.0,
                'p_ep2': 0.0,
                'p_post_tb': 0.0,
                'p_ant_tb': 0.0,
                'p_trans': 0.0,
                'p_fracture': 0.0,
                'p_split': 0.0,
            })

    t0 = time.perf_counter()
    m2_res = rank_and_classify_spine([dict(m) for m in inter_metrics], fused_concept_probs_list=pure_dl_list)
    t2_ms = (time.perf_counter() - t0) * 1000.0
    for ev in m2_res.get('ranked_vertebrae', []):
        lvl = str(ev.get('level', ''))
        ev['fusion_diagnostics'] = {
            'raw_p_rule': {},
            'raw_p_dl': dl_by_lvl.get(lvl) or {},
            'prototype_result': {},
            'triggered_guards': [],
            'q_seg': m1_q_by_lvl.get(lvl, 1.0),
        }
    m2_res['latency_ms'] = round(t2_ms, 3)
    outputs['model_2_pure_dl'] = m2_res

    # Model 3: 2-Pillar (Pillar 1 Rules + Pillar 2 Prototype Bank + Guards, CNN disabled)
    t0 = time.perf_counter()
    m3_res = fuse_and_classify_spine(
        [dict(m) for m in inter_metrics],
        dl_concept_probs_list=None,
        dl_model_trained=False,
        prototype_results_list=proto_results_list,
    )
    t3_ms = (time.perf_counter() - t0) * 1000.0
    m3_res['latency_ms'] = round(t3_ms, 3)
    outputs['model_3_2pillar'] = m3_res

    # Model 4: Full 3-Pillar Fusion (Stage 1 Baseline)
    t0 = time.perf_counter()
    m4_res = fuse_and_classify_spine(
        [dict(m) for m in inter_metrics],
        dl_concept_probs_list=dl_concept_probs_list,
        dl_model_trained=True,
        prototype_results_list=proto_results_list,
    )
    t4_ms = (time.perf_counter() - t0) * 1000.0
    m4_res['latency_ms'] = round(t4_ms, 3)
    outputs['model_4_3pillar_full'] = m4_res

    return outputs


def _evaluate_case_predictions(
    diag_res: dict[str, Any],
    gt_entry: dict[str, Any],
) -> dict[str, Any]:
    """Build Stage 1 evaluation flags for a single model output against GT."""
    top1 = diag_res['ranked_vertebrae'][0]
    top2_lvls = [v['level'] for v in diag_res['ranked_vertebrae'][:2]]

    t_lvls = gt_entry['true_levels']
    t_cls = gt_entry['true_class']
    t_grp = gt_entry['true_group']

    loc_top1_match = bool(top1['level'] in t_lvls)
    loc_top2_match = bool(any(lvl in t_lvls for lvl in top2_lvls))
    cls_match = bool(top1['predicted_class'] == t_cls)
    grp_match = bool(to_group(top1['predicted_class']) == t_grp)
    loc_top1_strict_match = bool(
        loc_top1_match and normalize_class_name(top1['predicted_class']) in FRACTURE_CLASSES
    )
    joint_top1_cls_match = bool(loc_top1_match and cls_match)
    joint_top1_grp_match = bool(loc_top1_match and grp_match)

    return {
        'top1_level': top1['level'],
        'top1_class': top1['predicted_class'],
        'top1_confidence': top1['confidence'],
        'top2_levels': top2_lvls,
        'ground_truth': gt_entry,
        'ranked_vertebrae': diag_res['ranked_vertebrae'],
        'latency_ms': float(diag_res.get('latency_ms', 0.0)),
        'evaluation': {
            'loc_top1_match': loc_top1_match,
            'loc_top2_match': loc_top2_match,
            'cls_match': cls_match,
            'grp_match': grp_match,
            'loc_top1_strict_match': loc_top1_strict_match,
            'joint_top1_cls_match': joint_top1_cls_match,
            'joint_top1_grp_match': joint_top1_grp_match,
        },
    }


def _aggregate_model_metrics(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Stage 1 metrics for one model across all evaluated OOF cases."""
    n_eval = len(case_records)
    loc_top1_hits = sum(1 for e in case_records if e['evaluation']['loc_top1_match'])
    loc_top1_strict_hits = sum(1 for e in case_records if e['evaluation']['loc_top1_strict_match'])
    loc_top2_hits = sum(1 for e in case_records if e['evaluation']['loc_top2_match'])
    joint_top1_6class_hits = sum(1 for e in case_records if e['evaluation']['joint_top1_cls_match'])
    joint_top1_group_hits = sum(1 for e in case_records if e['evaluation']['joint_top1_grp_match'])

    y_true_cls = [e['ground_truth']['true_class'] for e in case_records]
    y_pred_cls = [e['top1_class'] for e in case_records]
    y_true_grp = [e['ground_truth']['true_group'] for e in case_records]
    y_pred_grp = [to_group(e['top1_class']) for e in case_records]

    metrics_6cls = compute_evaluation_metrics(y_true_cls, y_pred_cls, AOSPINE_6CLASSES)
    metrics_grp = compute_evaluation_metrics(y_true_grp, y_pred_grp, AOSPINE_GROUPS)

    fracture_detected_tp = sum(1 for p in y_pred_cls if normalize_class_name(p) in FRACTURE_CLASSES)
    fracture_missed_fn = n_eval - fracture_detected_tp
    lesion_detection = {
        'fracture_total': n_eval,
        'fracture_detected_tp': fracture_detected_tp,
        'fracture_missed_fn': fracture_missed_fn,
        'sensitivity': round(fracture_detected_tp / n_eval, 4) if n_eval > 0 else None,
        'no_fracture_total': 0,
        'no_fracture_tn': 0,
        'no_fracture_fp': 0,
        'specificity': None,
    }

    instability_classes = ('C', 'B3', 'B2', 'A4')
    surgical_instability_triage = {
        'instability_c_b3_b2_a4': compute_binary_triage_metrics(
            [c in instability_classes for c in y_true_cls],
            [normalize_class_name(p) in instability_classes for p in y_pred_cls],
        ),
        'non_a1_intervention': compute_binary_triage_metrics(
            [normalize_class_name(c) in INTERVENTION_CLASSES for c in y_true_cls],
            [normalize_class_name(p) in INTERVENTION_CLASSES for p in y_pred_cls],
        ),
    }

    region_buckets: dict[str, list[dict[str, Any]]] = {}
    for e in case_records:
        t_lvls = (e.get('ground_truth') or {}).get('true_levels') or []
        modes = [get_region_biomech_config(lvl)['ai_mode'] for lvl in t_lvls]
        reg_mode = 'full_3pillar' if 'full_3pillar' in modes else (modes[0] if modes else 'unknown')
        region_buckets.setdefault(reg_mode, []).append(e)

    breakdown_by_region: dict[str, dict[str, Any]] = {}
    for reg_mode, items in sorted(region_buckets.items()):
        cnt = len(items)
        r_top1 = sum(1 for it in items if it['evaluation']['loc_top1_match'])
        r_strict = sum(1 for it in items if it['evaluation']['loc_top1_strict_match'])
        r_joint = sum(1 for it in items if it['evaluation']['joint_top1_cls_match'])
        r_cls_hits = sum(1 for it in items if it['evaluation']['cls_match'])
        r_tp = sum(1 for it in items if it['ground_truth']['true_class'] in instability_classes and normalize_class_name(it['top1_class']) in instability_classes)
        r_fp = sum(1 for it in items if it['ground_truth']['true_class'] not in instability_classes and normalize_class_name(it['top1_class']) in instability_classes)
        r_tn = sum(1 for it in items if it['ground_truth']['true_class'] not in instability_classes and normalize_class_name(it['top1_class']) not in instability_classes)
        r_fn = sum(1 for it in items if it['ground_truth']['true_class'] in instability_classes and normalize_class_name(it['top1_class']) not in instability_classes)
        breakdown_by_region[reg_mode] = {
            'count': cnt,
            'top1_hits': r_top1,
            'top1_accuracy': round(r_top1 / cnt, 4) if cnt > 0 else None,
            'top1_strict_hits': r_strict,
            'top1_strict_accuracy': round(r_strict / cnt, 4) if cnt > 0 else None,
            'joint_top1_6class_hits': r_joint,
            'joint_top1_6class_accuracy': round(r_joint / cnt, 4) if cnt > 0 else None,
            'accuracy_6class': round(r_cls_hits / cnt, 4) if cnt > 0 else None,
            'triage_tp': r_tp,
            'triage_fp': r_fp,
            'triage_tn': r_tn,
            'triage_fn': r_fn,
            'triage_sensitivity': round(r_tp / (r_tp + r_fn), 4) if (r_tp + r_fn) > 0 else None,
            'triage_specificity': round(r_tn / (r_tn + r_fp), 4) if (r_tn + r_fp) > 0 else None,
            'triage_f1': round((2.0 * r_tp) / (2 * r_tp + r_fp + r_fn), 4) if (2 * r_tp + r_fp + r_fn) > 0 else None,
        }

    mean_latency = round(
        float(np.mean([float(e.get('latency_ms', 0.0)) for e in case_records])) if case_records else 0.0,
        3,
    )

    return {
        'evaluated_cases': n_eval,
        'localization': {
            'top1_hits': loc_top1_hits,
            'top1_accuracy': round(loc_top1_hits / n_eval, 4) if n_eval > 0 else None,
            'top1_strict_hits': loc_top1_strict_hits,
            'top1_strict_accuracy': round(loc_top1_strict_hits / n_eval, 4) if n_eval > 0 else None,
            'top2_hits': loc_top2_hits,
            'top2_accuracy': round(loc_top2_hits / n_eval, 4) if n_eval > 0 else None,
            'joint_top1_6class_hits': joint_top1_6class_hits,
            'joint_top1_6class_accuracy': round(joint_top1_6class_hits / n_eval, 4) if n_eval > 0 else None,
            'joint_top1_group_hits': joint_top1_group_hits,
            'joint_top1_group_accuracy': round(joint_top1_group_hits / n_eval, 4) if n_eval > 0 else None,
        },
        'lesion_detection': lesion_detection,
        'classification_6class': metrics_6cls,
        'classification_group': metrics_grp,
        'surgical_instability_triage': surgical_instability_triage,
        'breakdown_by_region': breakdown_by_region,
        'mean_decision_latency_ms': mean_latency,
    }


def _extract_vertebra_snapshot(rv: dict[str, Any]) -> dict[str, Any]:
    """Extract concise morphometry, pillar scores, and triggered guards for one vertebra."""
    fd = rv.get('fusion_diagnostics') or {}
    raw_m = rv.get('raw_metrics') or {}
    proto = fd.get('prototype_result') or {}
    proto_probs = proto.get('class_probabilities') or proto.get('confidence_distribution') or {}
    p_b2 = float(proto_probs.get('B2', 0.0))
    p_a3 = float(proto_probs.get('A3', 0.0))
    p_a4 = float(proto_probs.get('A4', 0.0))
    b2_margin = round(p_b2 - max(p_a3, p_a4), 4) if proto else None

    return {
        'level': rv.get('level'),
        'predicted_class': rv.get('predicted_class'),
        'confidence': rv.get('confidence'),
        'morphometry': {
            'delta_posterior_mm': raw_m.get('delta_posterior_mm'),
            'isp_ratio': raw_m.get('isp_ratio'),
            'relative_collapse_ratio': raw_m.get('relative_collapse_ratio'),
            'ha_hp_ratio': raw_m.get('ha_hp_ratio'),
            'hm_hp_ratio': raw_m.get('hm_hp_ratio'),
            'translation_mm': raw_m.get('translation_mm'),
            'anterior_disc_angle_deg': raw_m.get('anterior_disc_angle_deg'),
            'q_seg': fd.get('q_seg'),
        },
        'raw_p_rule': fd.get('raw_p_rule') or {},
        'raw_p_dl': fd.get('raw_p_dl') or {},
        'prototype_result': {
            'predicted_class': proto.get('predicted_class'),
            'p_anomaly': proto.get('p_anomaly'),
            'p_b2': round(p_b2, 4) if proto else None,
            'b2_margin': b2_margin,
            'class_probabilities': proto_probs,
        },
        'fused_probs': fd.get('fused_probs') or {},
        'triggered_guards': fd.get('triggered_guards') or [],
    }


def build_error_cluster_audit(per_case_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build detailed root-cause audit tables for the 3 primary OOF error clusters."""
    clusters: dict[str, list[dict[str, Any]]] = {
        'a4_a3_confusion': [],
        'b2_to_burst': [],
        'burst_to_a1': [],
    }

    for rec in per_case_records:
        gt = rec['ground_truth']
        t_cls = gt['true_class']
        t_lvls = gt['true_levels']
        m4_rec = rec['models']['model_4_3pillar_full']
        p_cls = m4_rec['top1_class']

        cluster_name = None
        if (t_cls == 'A4' and p_cls == 'A3') or (t_cls == 'A3' and p_cls == 'A4'):
            cluster_name = 'a4_a3_confusion'
        elif t_cls == 'B2' and p_cls in ('A4', 'A3'):
            cluster_name = 'b2_to_burst'
        elif t_cls in ('A3', 'A4') and p_cls == 'A1':
            cluster_name = 'burst_to_a1'

        if cluster_name is None:
            continue

        m4_top1_rv = m4_rec['ranked_vertebrae'][0]
        m4_snap = _extract_vertebra_snapshot(m4_top1_rv)

        gt_level_diagnostics = None
        if m4_rec['top1_level'] not in t_lvls:
            for rv in m4_rec['ranked_vertebrae']:
                if rv.get('level') in t_lvls:
                    gt_level_diagnostics = _extract_vertebra_snapshot(rv)
                    break

        model_preds = {
            k: {
                'level': rec['models'][k]['top1_level'],
                'class': rec['models'][k]['top1_class'],
                'confidence': rec['models'][k]['top1_confidence'],
            }
            for k in MODEL_KEYS
        }
        proto_cls = m4_snap['prototype_result'].get('predicted_class')
        pillar_hits = {
            'm1_rule_hit': model_preds['model_1_rule_only']['class'] == t_cls,
            'm2_dl_hit': model_preds['model_2_pure_dl']['class'] == t_cls,
            'm3_2pillar_hit': model_preds['model_3_2pillar']['class'] == t_cls,
            'proto_top1_hit': proto_cls == t_cls,
        }

        mp_low = rec['mask_path'].lower()
        mask_res = '1.5mm' if '1.5mm' in mp_low else ('3mm_fast' if 'fast' in mp_low else 'unknown')

        clusters[cluster_name].append({
            'slug': rec['slug'],
            'oof_fold_id': rec['oof_fold_id'],
            'gt_level': gt['true_level'],
            'gt_levels': t_lvls,
            'gt_class': t_cls,
            'mask_path': rec['mask_path'],
            'mask_resolution': mask_res,
            'predictions': model_preds,
            'top1_morphometry': m4_snap['morphometry'],
            'raw_p_rule': m4_snap['raw_p_rule'],
            'raw_p_dl': m4_snap['raw_p_dl'],
            'prototype_result': m4_snap['prototype_result'],
            'fused_probs': m4_snap['fused_probs'],
            'triggered_guards': m4_snap['triggered_guards'],
            'loc_top1_match': m4_rec['top1_level'] in t_lvls,
            'gt_level_diagnostics': gt_level_diagnostics,
            'pillar_hits': pillar_hits,
        })

    return {
        'counts': {k: len(v) for k, v in clusters.items()},
        'total_clustered_errors': sum(len(v) for v in clusters.values()),
        'clusters': clusters,
    }


def run_real_oof_ablation(
    *,
    splits_path: Path | str = ROOT / 'data/processed/aospine_splits.json',
    models_dir: Path | str = ROOT / 'models',
    banks_dir: Path | str = ROOT / 'data/processed/prototype_banks',
    manifest_path: Path | str = ROOT / 'data/processed/aospine_rois/manifest.json',
    baseline_oof_path: Path | str = ROOT / 'data/output/aospine_batch_run/batch_run_results_3pillar_oof.json',
    output_path: Path | str = ROOT / 'data/output/aospine_batch_run/real_oof_ablation_52cases.json',
    raw_root: Path | str = ROOT / 'data/raw',
    output_root: Path | str = ROOT / 'data/output',
    categories: tuple[str, ...] | list[str] | None = None,
    levels_scope: str = 'all',
    limit: int | None = None,
) -> dict[str, Any]:
    """Run strict 5-Fold OOF 4-configuration ablation on real CT cases with existing masks."""
    import spinal_ct.morphometry as morph_mod

    # Strict singleton isolation
    morph_mod._INFERENCE_ENGINE = None
    morph_mod._PROTOTYPE_BANK = None

    sp_file = Path(splits_path)
    if not sp_file.is_file():
        raise FileNotFoundError(f"OOF splits file not found: {sp_file}")
    splits_data = json.loads(sp_file.read_text(encoding='utf-8'))

    gt_path = Path(raw_root) / 'data ngay 27.09.2026.csv'
    gt_map = load_ground_truth_map(gt_path)
    scope_levels = AOSPINE_TARGET_LEVELS if levels_scope == 't10-l5' else LEVELS

    raw_categories = list(categories) if categories is not None else list(DEFAULT_RAW_CATEGORIES)
    patients: list[tuple[str, Path]] = []
    skipped_unlabeled_oof: list[str] = []
    skipped_missing_masks: list[str] = []

    for cat in raw_categories:
        cat_dir = Path(raw_root) / cat
        if not cat_dir.is_dir():
            continue
        for p_dir in sorted(cat_dir.iterdir()):
            if not p_dir.is_dir():
                continue
            clean_key = strip_accents(p_dir.name).replace(' ', '').lower()
            _, in_splits, _ = resolve_oof_fold_for_patient(clean_key, splits_data)
            if not in_splits:
                skipped_unlabeled_oof.append(f"{cat}/{p_dir.name}")
                continue
            dvcs_dir = Path(output_root) / slugify(p_dir.name) / 'dinh_vi_cot_song'
            has_existing_mask = dvcs_dir.is_dir() and (
                any(dvcs_dir.glob('**/vertebrae.nii.gz'))
                or any(dvcs_dir.glob('**/consensus.nii.gz'))
            )
            if not has_existing_mask:
                skipped_missing_masks.append(f"{cat}/{p_dir.name}")
                continue
            patients.append((cat, p_dir))

    if limit:
        patients = patients[:limit]

    print(f"=== BẮT ĐẦU ABLATION STUDY THỰC TẾ (5-FOLD OOF) TRÊN {len(patients)} CA CT ===")

    oof_engines_by_fold: dict[int, Any] = {}
    oof_banks_by_fold: dict[int, Any] = {}
    per_case_records: list[dict[str, Any]] = []
    model_case_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in MODEL_KEYS}
    failures: list[dict[str, Any]] = []

    for idx, (cat, p_dir) in enumerate(patients, 1):
        p_name = p_dir.name
        slug = slugify(p_name)
        clean_slug = strip_accents(p_name).replace(' ', '').lower()

        try:
            fold_id, in_splits, is_rare_challenge = resolve_oof_fold_for_patient(clean_slug, splits_data)
            if not in_splits or fold_id is None:
                raise RuntimeError(f"Zero-Leakage Guard: '{clean_slug}' not in {splits_path}.")
            if fold_id not in oof_engines_by_fold:
                oof_engines_by_fold[fold_id], oof_banks_by_fold[fold_id] = _load_oof_engine_and_bank(
                    fold_id,
                    models_dir=Path(models_dir),
                    banks_dir=Path(banks_dir),
                    splits_data=splits_data,
                    manifest_path=Path(manifest_path),
                )
            fold_engine = oof_engines_by_fold[fold_id]
            fold_bank = oof_banks_by_fold[fold_id]

            trained_keys = {strip_accents(p).replace(' ', '').lower() for p in fold_bank.trained_patient_ids}
            if clean_slug in trained_keys:
                raise RuntimeError(f"Patient Leakage Violation: '{clean_slug}' in Fold {fold_id} trained_patient_ids!")

            out_dvcs = Path(output_root) / slug / 'dinh_vi_cot_song'
            mask_sort_key = lambda p: (1 if '1.5mm' in str(p).lower() else 0, p.stat().st_mtime, p.stat().st_size)
            v_masks = sorted(out_dvcs.glob('**/vertebrae.nii.gz'), key=mask_sort_key, reverse=True)
            c_masks = sorted(out_dvcs.glob('**/consensus.nii.gz'), key=mask_sort_key, reverse=True)
            best_mask = v_masks[0] if v_masks else (c_masks[0] if c_masks else None)
            if best_mask is None:
                raise FileNotFoundError(f"Missing mask in {out_dvcs}")

            selected_series = select_best_series(p_dir, mask_path=best_mask)
            if not selected_series:
                raise ValueError("No valid axial CT series found.")
            series_uid = selected_series['uid']
            ct_img = load_ct(p_dir, series_uid)

            if not same_geometry(ct_img, sitk.ReadImage(str(best_mask))):
                matched_mask = None
                for cand_mask in v_masks + c_masks:
                    if cand_mask == best_mask:
                        continue
                    try:
                        if same_geometry(ct_img, sitk.ReadImage(str(cand_mask))):
                            matched_mask = cand_mask
                            break
                    except Exception:
                        continue
                if matched_mask is None:
                    raise RuntimeError("No geometry-matching mask found.")
                best_mask = matched_mask

            inter_metrics, dl_list, proto_list = extract_patient_oof_inputs(
                best_mask,
                ct_img,
                patient_id=slug,
                spine_levels=scope_levels,
                inference_engine=fold_engine,
                prototype_bank=fold_bank,
            )
            config_outputs = evaluate_4_ablation_configs(inter_metrics, dl_list, proto_list)

            if morph_mod._INFERENCE_ENGINE is not None or morph_mod._PROTOTYPE_BANK is not None:
                raise RuntimeError("Singleton Isolation Violation during OOF ablation!")

            dcm_pid, _ = _read_series_patient_identity(p_dir, series_uid)
            gt_entry = match_ground_truth_entry(
                clean_slug,
                gt_map,
                dicom_patient_id=dcm_pid,
                allow_fuzzy=False,
            )
            if gt_entry is None:
                raise RuntimeError(f"Missing CSV Ground Truth for OOF case '{slug}'")

            mask_path_str = str(best_mask.relative_to(ROOT)).replace('\\', '/') if best_mask.is_relative_to(ROOT) else str(best_mask).replace('\\', '/')
            evaluated_models: dict[str, dict[str, Any]] = {}
            for m_key in MODEL_KEYS:
                m_eval = _evaluate_case_predictions(config_outputs[m_key], gt_entry)
                evaluated_models[m_key] = m_eval
                model_case_buckets[m_key].append(m_eval)

            per_case_records.append({
                'slug': slug,
                'category': cat,
                'oof_fold_id': fold_id,
                'oof_rare_challenge': is_rare_challenge,
                'mask_path': mask_path_str,
                'ground_truth': gt_entry,
                'models': evaluated_models,
            })

            m1_c = evaluated_models['model_1_rule_only']['top1_class']
            m2_c = evaluated_models['model_2_pure_dl']['top1_class']
            m3_c = evaluated_models['model_3_2pillar']['top1_class']
            m4_c = evaluated_models['model_4_3pillar_full']['top1_class']
            print(
                f"[{idx}/{len(patients)}] {slug} (Fold {fold_id}) | GT: {gt_entry['true_level']}·{gt_entry['true_class']} "
                f"| M1:{m1_c} M2:{m2_c} M3:{m3_c} M4:{m4_c}"
            )
        except Exception as exc:
            failures.append({
                'slug': slug,
                'category': cat,
                'error_type': type(exc).__name__,
                'error_message': str(exc),
                'traceback': traceback.format_exc(),
            })
            print(f"[{idx}/{len(patients)}] {slug} FAILED: {exc}")

    singleton_isolated = bool(
        morph_mod._INFERENCE_ENGINE is None and morph_mod._PROTOTYPE_BANK is None
    )

    models_summary = {
        m_key: _aggregate_model_metrics(model_case_buckets[m_key])
        for m_key in MODEL_KEYS
    }

    # Baseline Parity Check vs batch_run_results_3pillar_oof.json
    baseline_parity: dict[str, Any] = {'checked': False, 'exact_match': None, 'mismatches': []}
    b_path = Path(baseline_oof_path)
    if b_path.is_file() and per_case_records:
        b_data = json.loads(b_path.read_text(encoding='utf-8'))
        b_by_slug = {
            r['slug']: r['diagnosis']
            for r in b_data.get('results', [])
            if r.get('diagnosis')
        }
        mismatches = []
        for rec in per_case_records:
            slug = rec['slug']
            m4 = rec['models']['model_4_3pillar_full']
            ref = b_by_slug.get(slug)
            if ref is None:
                mismatches.append({'slug': slug, 'reason': 'missing_in_baseline'})
                continue
            if (
                m4['top1_level'] != ref.get('top1_level')
                or m4['top1_class'] != ref.get('top1_class')
                or abs(float(m4['top1_confidence']) - float(ref.get('top1_confidence', -1.0))) > 1e-4
            ):
                mismatches.append({
                    'slug': slug,
                    'ablation_m4': (m4['top1_level'], m4['top1_class'], m4['top1_confidence']),
                    'baseline_oof': (ref.get('top1_level'), ref.get('top1_class'), ref.get('top1_confidence')),
                })
        baseline_parity = {
            'checked': True,
            'compared_cases': len(per_case_records),
            'exact_match': len(mismatches) == 0 and len(per_case_records) == len(b_by_slug),
            'mismatches': mismatches,
        }

    error_cluster_audit = build_error_cluster_audit(per_case_records)

    compact_cases = [
        {
            'slug': rec['slug'],
            'oof_fold_id': rec['oof_fold_id'],
            'oof_rare_challenge': rec['oof_rare_challenge'],
            'mask_path': rec['mask_path'],
            'ground_truth': rec['ground_truth'],
            'models': {
                m_key: {
                    'top1_level': rec['models'][m_key]['top1_level'],
                    'top1_class': rec['models'][m_key]['top1_class'],
                    'top1_confidence': rec['models'][m_key]['top1_confidence'],
                    'evaluation': rec['models'][m_key]['evaluation'],
                }
                for m_key in MODEL_KEYS
            },
        }
        for rec in per_case_records
    ]

    payload = {
        'evaluation_mode': '5fold_oof_real_ablation',
        'singleton_isolated': singleton_isolated,
        'skipped_unlabeled_oof': skipped_unlabeled_oof,
        'skipped_missing_masks': skipped_missing_masks,
        'total_cases': len(patients),
        'evaluated_cases': len(per_case_records),
        'failure_count': len(failures),
        'failures': failures,
        'baseline_parity': baseline_parity,
        'models': models_summary,
        'error_cluster_audit': error_cluster_audit,
        'cases': compact_cases,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    print("\n================ KẾT QUẢ ABLATION THỰC TẾ 52 CA (5-FOLD OOF) ================")
    print(f"Singleton Isolated: {singleton_isolated} | Evaluated: {len(per_case_records)}/{len(patients)} | Failures: {len(failures)}")
    print(f"Baseline Parity vs batch_run_results_3pillar_oof.json: {baseline_parity.get('exact_match')}")
    print(f"3-Cluster Errors: {error_cluster_audit['counts']}")
    print("-" * 86)
    print(f"{'Metric':<28} | {'M1 Rule':<11} | {'M2 DL':<11} | {'M3 2-Pil':<11} | {'M4 3-Pil':<11}")
    print("-" * 86)
    rows = [
        ('Lesion Det Sens', lambda m: f"{m['lesion_detection']['sensitivity']*100:.2f}%" if m['lesion_detection']['sensitivity'] is not None else "N/A"),
        ('Top-1 Loc Acc', lambda m: f"{m['localization']['top1_accuracy']*100:.2f}%" if m['localization']['top1_accuracy'] is not None else "N/A"),
        ('Top-1 Strict Acc', lambda m: f"{m['localization']['top1_strict_accuracy']*100:.2f}%" if m['localization']['top1_strict_accuracy'] is not None else "N/A"),
        ('Joint Top-1 + 6-Cls', lambda m: f"{m['localization']['joint_top1_6class_accuracy']*100:.2f}%" if m['localization']['joint_top1_6class_accuracy'] is not None else "N/A"),
        ('6-Class Acc', lambda m: f"{m['classification_6class']['accuracy']*100:.2f}%"),
        ('Balanced Acc', lambda m: f"{m['classification_6class']['balanced_accuracy']*100:.2f}%"),
        ('Macro-F1', lambda m: f"{m['classification_6class']['macro_f1']:.4f}"),
        ('QWK 6-Class', lambda m: f"{m['classification_6class']['quadratic_weighted_kappa']:.4f}"),
        ('Excluded from CM', lambda m: f"{m['classification_6class']['excluded_from_cm']}"),
        ('Group Acc (A/B/C)', lambda m: f"{m['classification_group']['accuracy']*100:.2f}%"),
        ('Triage C/B3/B2/A4 Sens', lambda m: f"{m['surgical_instability_triage']['instability_c_b3_b2_a4']['sensitivity']*100:.2f}%"),
        ('Triage C/B3/B2/A4 Spec', lambda m: f"{m['surgical_instability_triage']['instability_c_b3_b2_a4']['specificity']*100:.2f}%"),
        ('Triage C/B3/B2/A4 F1', lambda m: f"{m['surgical_instability_triage']['instability_c_b3_b2_a4']['f1']:.4f}"),
        ('Non-A1 Triage Sens', lambda m: f"{m['surgical_instability_triage']['non_a1_intervention']['sensitivity']*100:.2f}%"),
    ]
    for label, fmt in rows:
        vals = [fmt(models_summary[k]) for k in MODEL_KEYS]
        print(f"{label:<28} | {vals[0]:<11} | {vals[1]:<11} | {vals[2]:<11} | {vals[3]:<11}")
    print("=" * 86)
    print(f"Saved JSON: {out_file}")

    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real 52-case 5-Fold OOF 4-model ablation study.")
    parser.add_argument('--splits', type=str, default=str(ROOT / 'data/processed/aospine_splits.json'))
    parser.add_argument('--models-dir', type=str, default=str(ROOT / 'models'))
    parser.add_argument('--banks-dir', type=str, default=str(ROOT / 'data/processed/prototype_banks'))
    parser.add_argument('--output', type=str, default=str(ROOT / 'data/output/aospine_batch_run/real_oof_ablation_52cases.json'))
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    res = run_real_oof_ablation(
        splits_path=args.splits,
        models_dir=args.models_dir,
        banks_dir=args.banks_dir,
        output_path=args.output,
        limit=args.limit,
    )
    return 0 if res.get('failure_count', 1) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
