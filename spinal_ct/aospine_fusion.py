"""Adaptive Rule Fusion Layer for AO Spine Classification (Phase 3).

Dynamically balances deep visual features (DualStreamAOSpineNet) and
precise physical geometric rules (spinal_ct.morphometry) based on segmentation
quality (q_seg) and clinical Anatomical Boundary Guards.

Contract:
- Reciprocal Reliability:
  - High-quality mask (q_seg >= 0.75): favors geometry (alpha_dl ~ 0.35).
  - Comminuted / broken mask (q_seg < 0.50): favors visual features (alpha_dl ~ 0.80).
- Anatomical Boundary Guards:
  - Intact Wall Guard: Prevents false positive A3/A4 on A1 when delta_pw < 1.0mm.
  - Bone Fragment Floor Guard: Enforces burst suspicion when delta_pw >= 2.8mm.
  - Distraction Floor Guard: Enforces B2 suspicion when isp_ratio >= 1.35.
  - Translation Floor Guard: Enforces C suspicion when translation_mm >= 3.5mm.
"""
from __future__ import annotations

from typing import Any
import numpy as np

from spinal_ct.localization import get_region_biomech_config
from spinal_ct.aospine_rules import (
    compute_anatomical_rule_probabilities,
    rank_and_classify_spine,
    is_classic_wedge_fracture,
)


def compute_adaptive_fusion_weights(
    q_seg: float,
    morph_metrics: dict[str, Any] | None = None,
    dl_model_trained: bool = True,
) -> dict[str, float]:
    """Compute adaptive alpha weights for fusing Deep Learning and Geometric Rules.

    S_k = alpha_k * P_DL(k) + (1 - alpha_k) * P_Rule(k)

    Parameters
    ----------
    q_seg : float
        Segmentation quality score in [0.0, 1.0].
    morph_metrics : dict, optional
        Vertebra measurements dictionary.
    dl_model_trained : bool
        If False, returns all alphas = 0.0 (pure rule mode fallback).

    Returns
    -------
    dict[str, float]
        Dictionary mapping concept keys to alpha weights in [0.15, 0.85] (or 0.0 if not trained).
    """
    if not dl_model_trained:
        return {
            'pw': 0.0,
            'ep2': 0.0,
            'post_tb': 0.0,
            'ant_tb': 0.0,
            'trans': 0.0,
            'fracture': 0.0,
        }

    q = float(np.clip(q_seg, 0.0, 1.0))

    # Reciprocal Reliability mapping:
    # q_seg >= 0.75 -> alpha = 0.35 (trust crisp geometry)
    # q_seg <= 0.40 -> alpha = 0.80 (trust visual CNN when mask is comminuted/broken)
    if q >= 0.75:
        base_alpha = 0.35
    elif q <= 0.40:
        base_alpha = 0.80
    else:
        # Linear interpolation between 0.40 and 0.75
        ratio = (q - 0.40) / (0.75 - 0.40)
        base_alpha = 0.80 - ratio * (0.80 - 0.35)

    base_alpha = float(np.clip(base_alpha, 0.15, 0.85))

    return {
        'pw': round(base_alpha, 4),
        'ep2': round(base_alpha, 4),
        'post_tb': round(base_alpha, 4),
        'ant_tb': round(base_alpha, 4),
        'trans': round(base_alpha, 4),
        'fracture': round(base_alpha, 4),
    }


def fuse_vertebra_concept_probabilities(
    metrics: dict[str, Any],
    dl_probs: dict[str, float] | None = None,
    dl_model_trained: bool = True,
    prototype_result: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fuse physical rule probabilities with DL visual concept probabilities for one vertebra.

    Applies Anatomical Boundary Guards:
    - Intact Wall Guard: q_seg >= 0.70, delta_pw < 1.0mm, P_Rule(pw) < 0.15 -> S_pw <= 0.35
    - Bone Fragment Floor Guard: delta_pw >= 2.8mm -> S_pw >= 0.65
    - Distraction Floor Guard: isp_ratio >= 1.35 -> S_post_tb >= 0.65
    - Translation Floor Guard: translation_mm >= 3.5mm -> S_trans >= 0.65
    - 2-Step Prototype Bank Gating & Support:
      - Normal Prototype Anomaly Gating: p_anomaly < 0.35 -> suppresses false positive concept alarms.
      - Lesion Prototype Distraction / Burst Support: boosts tension band or burst concepts when confirmed by prototype.

    Parameters
    ----------
    metrics : dict[str, Any]
        Physical measurements dictionary from spinal_ct.morphometry.
    dl_probs : dict[str, float], optional
        Probabilities predicted by DualStreamAOSpineNet.
    dl_model_trained : bool
        Whether DL model is trained and active.
    prototype_result : dict[str, Any], optional
        Output from AOSpinePrototypeBank.predict() or compute_normal_anomaly_score().

    Returns
    -------
    tuple of (dict, dict)
        (fused_concept_probs, fusion_diagnostics)
    """
    level_str = str(metrics.get('level', '')).upper()
    cfg = get_region_biomech_config(level_str)
    pw_thresh = cfg['pw_thresh_mm']
    pw_floor_mm = cfg['pw_floor_mm']
    pw_intact_max_mm = cfg['pw_intact_max_mm']

    p_rule = compute_anatomical_rule_probabilities(metrics)
    q_seg = float(metrics.get('q_seg', 1.0))

    # Guard OOD: only fuse 2.5D CNN (trained exclusively on T10-L5) for full_3pillar levels.
    allow_dl = (cfg['ai_mode'] == 'full_3pillar')
    if dl_probs is None or not dl_model_trained or not allow_dl:
        # Fallback / regional_2pillar: use physical rules + optional prototype bank while preserving boundary guards
        alphas = {k: 0.0 for k in ('pw', 'ep2', 'post_tb', 'ant_tb', 'trans', 'fracture')}
        s_pw = p_rule['p_pw']
        s_ep2 = p_rule['p_ep2']
        s_post_tb = p_rule['p_post_tb']
        s_ant_tb = p_rule['p_ant_tb']
        s_trans = p_rule['p_trans']
        s_frac = p_rule['p_fracture']
        dl_probs_used = {}
    else:
        alphas = compute_adaptive_fusion_weights(q_seg, morph_metrics=metrics, dl_model_trained=True)
        # Initial convex combination: S_k = alpha_k * P_DL + (1 - alpha_k) * P_Rule
        s_pw = alphas['pw'] * dl_probs.get('p_pw', 0.5) + (1.0 - alphas['pw']) * p_rule['p_pw']
        s_ep2 = alphas['ep2'] * dl_probs.get('p_ep2', 0.5) + (1.0 - alphas['ep2']) * p_rule['p_ep2']
        s_post_tb = alphas['post_tb'] * dl_probs.get('p_post_tb', 0.5) + (1.0 - alphas['post_tb']) * p_rule['p_post_tb']

        # For anterior tension band (Type B3): do not suppress high geometric evidence if DL has default/dummy low probability
        p_dl_ant = dl_probs.get('p_ant_tb', 0.01)
        if p_dl_ant <= 0.02 and p_rule['p_ant_tb'] > 0.10:
            s_ant_tb = p_rule['p_ant_tb']
        else:
            s_ant_tb = alphas['ant_tb'] * p_dl_ant + (1.0 - alphas['ant_tb']) * p_rule['p_ant_tb']

        s_trans = alphas['trans'] * dl_probs.get('p_trans', 0.5) + (1.0 - alphas['trans']) * p_rule['p_trans']
        s_frac = alphas['fracture'] * dl_probs.get('p_fracture', 0.5) + (1.0 - alphas['fracture']) * p_rule['p_fracture']
        dl_probs_used = dl_probs

    triggered_guards: list[str] = []

    # Physical measurements for guards
    delta_pw = float(metrics.get('delta_posterior_mm', 0.0))
    isp_ratio = float(metrics.get('isp_ratio', 1.0))
    trans_mm = float(metrics.get('translation_mm', 0.0))
    disc_deg = float(metrics.get('anterior_disc_angle_deg', 0.0))
    disc_ratio = float(metrics.get('disc_opening_ratio', 1.0))
    h_info = metrics.get('heights') or {}
    ha_hp = float(metrics.get('ha_hp_ratio', h_info.get('anterior_posterior_ratio', 1.0)))
    hm_hp = float(metrics.get('hm_hp_ratio', h_info.get('middle_posterior_ratio', 1.0)))
    rel_coll = float(metrics.get('relative_collapse_ratio', 1.0))
    up_def = float(metrics.get('upper_endplate_deformity_mm', 0.0))
    lo_def = float(metrics.get('lower_endplate_deformity_mm', 0.0))

    has_morph_evidence = any(
        k in metrics for k in ('heights', 'ha_hp_ratio', 'hm_hp_ratio', 'relative_collapse_ratio')
    )
    ep_noise_thresh = 2.0
    if cfg['ai_mode'] == 'regional_2pillar' and rel_coll >= 0.85:
        if hm_hp >= 1.25 and ha_hp >= 0.75:
            ep_noise_thresh = 6.5
        elif rel_coll >= 0.90 and min(ha_hp, hm_hp) >= 0.84:
            ep_noise_thresh = 3.2

    is_body_intact = (
        ha_hp >= 0.80 and hm_hp >= 0.80 and rel_coll >= 0.85
        and up_def < ep_noise_thresh and lo_def < ep_noise_thresh
    )
    is_morphologically_intact = (
        is_body_intact and delta_pw < pw_intact_max_mm and trans_mm < min(2.0, cfg['trans_thresh_mm'] * 0.6)
    )

    is_classic_a1_wedge = is_classic_wedge_fracture(metrics, s_ep2=s_ep2)

    # --- Đọc sớm tín hiệu từ 2-Step Prototype Bank (đặt trước Guard 3, Guard 4 & Guard 6) ---
    p_anom_val = None
    p_anom = 0.5
    proto_cls = ''
    proto_probs: dict[str, Any] = {}
    if prototype_result:
        p_anom = float(prototype_result.get('p_anomaly', 0.5))
        p_anom_val = p_anom
        proto_cls = str(prototype_result.get('predicted_class', ''))
        proto_probs = (
            prototype_result.get('class_probabilities')
            or prototype_result.get('confidence_distribution')
            or {}
        )

    dl_tb = dl_probs_used.get('p_post_tb', 0.0) if dl_probs_used else 0.0
    dl_pw_val = dl_probs_used.get('p_pw', 0.0) if dl_probs_used else 0.0
    is_true_dl_distraction = (dl_tb >= 0.55) and not (dl_pw_val >= 0.80 and (dl_pw_val - dl_tb) >= 0.15)
    p_b2 = float(proto_probs.get('B2', 0.0))
    p_a3 = float(proto_probs.get('A3', 0.0))
    p_a4 = float(proto_probs.get('A4', 0.0))
    b2_margin = p_b2 - max(p_a3, p_a4)
    is_clear_burst_body = (
        delta_pw >= pw_floor_mm
        or (rel_coll < 0.78 and delta_pw >= min(2.0, pw_thresh))
        or (rel_coll < 0.72 and dl_pw_val >= 0.75)
    )
    if prototype_result is not None and p_anom >= 0.55 and not is_classic_a1_wedge:
        if is_clear_burst_body and isp_ratio < 1.85:
            if isp_ratio < 1.30:
                is_proto_b2 = (b2_margin >= 0.15) and (dl_tb >= 0.55)
            else:
                is_proto_b2 = (b2_margin >= 0.12) or (
                    proto_cls == 'B2' and (is_true_dl_distraction or b2_margin >= 0.05)
                )
        else:
            is_proto_b2 = (b2_margin >= 0.12) or (
                proto_cls == 'B2' and (isp_ratio >= 1.30 or dl_tb >= 0.55)
            )
    else:
        is_proto_b2 = False

    # Regional Level-Aware Thresholds (computed before guards for multimodal / regional normal consensus)
    is_lower_lumbar = level_str in ('L4', 'L5')
    trans_thresh = cfg['trans_thresh_mm']
    disc_angle_thresh = cfg['disc_angle_thresh_deg']
    disc_ratio_thresh = cfg['disc_opening_thresh']

    # Guard 4 pre-thresholds (burst collapse vs lower lumbar slip vs dislocation)
    is_burst_collapse = (
        (rel_coll < 0.78 and delta_pw >= max(1.9, pw_floor_mm - 0.3))
        or (rel_coll < 0.65)
        or (rel_coll < 0.68 and (ha_hp < 0.80 or hm_hp < 0.75))
    )
    dl_trans_val = dl_probs_used.get('p_trans', 0.5) if dl_probs_used else 0.5
    dl_trans_low = (dl_trans_val < 0.50) if dl_probs_used else False
    dl_trans_high = (dl_trans_val >= 0.65) if dl_probs_used else False
    proto_is_burst = (proto_cls in ('A3', 'A4'))
    p_c_proto = float(proto_probs.get('C', 0.0))
    proto_is_c = (
        prototype_result is not None
        and (proto_cls == 'C' or p_c_proto >= 0.45)
        and p_anom >= 0.55
    )

    is_regional_intact_slip = (
        cfg['ai_mode'] == 'regional_2pillar'
        and has_morph_evidence
        and is_body_intact
        and delta_pw < 1.5
        and isp_ratio < 1.55
    )

    if is_burst_collapse and (proto_is_burst or dl_trans_low):
        effective_trans_thresh = trans_thresh + 1.5
    elif (
        has_morph_evidence
        and is_body_intact
        and is_lower_lumbar
        and delta_pw < 1.5
        and not (proto_is_c or dl_trans_high)
    ):
        effective_trans_thresh = max(trans_thresh, 7.5)
    elif is_regional_intact_slip:
        effective_trans_thresh = max(trans_thresh, 7.5)
    else:
        effective_trans_thresh = trans_thresh

    is_intact_lumbar_slip = (
        has_morph_evidence
        and is_body_intact
        and is_lower_lumbar
        and delta_pw < 1.5
        and not (proto_is_c or dl_trans_high)
    )

    # Principle 1: Multi-modal / Regional Normal Consensus (preserves true Type C / extreme instability)
    cond_morph_normal = (
        has_morph_evidence
        and rel_coll >= 0.85
        and (0.80 <= ha_hp <= 1.35)
        and (0.80 <= hm_hp <= 1.35)
    )
    cond_regional_morph_normal = (
        has_morph_evidence
        and rel_coll >= 0.82
        and (0.78 <= ha_hp <= 1.35)
        and (0.78 <= hm_hp <= 1.35)
        and delta_pw <= 2.3
    )
    cond_proto_normal = (
        prototype_result is not None
        and (not bool(prototype_result.get('is_anomaly', False)))
        and p_anom < 0.50
    )
    cond_cnn_normal = (
        bool(dl_probs_used)
        and dl_probs_used.get('p_fracture', 1.0) < 0.45
        and dl_probs_used.get('p_pw', 1.0) < 0.45
        and dl_probs_used.get('p_post_tb', 1.0) < 0.45
        and dl_probs_used.get('p_trans', 1.0) < 0.45
    )
    strong_visual_normal = (
        prototype_result is not None
        and (not bool(prototype_result.get('is_anomaly', False)))
        and bool(dl_probs_used)
        and (
            (
                p_anom < 0.40
                and dl_probs_used.get('p_fracture', 1.0) < 0.25
                and dl_probs_used.get('p_pw', 1.0) < 0.25
                and dl_probs_used.get('p_post_tb', 1.0) < 0.25
                and dl_probs_used.get('p_trans', 1.0) < 0.25
            )
            or (
                p_anom < 0.48
                and dl_probs_used.get('p_fracture', 1.0) < 0.15
                and dl_probs_used.get('p_pw', 1.0) < 0.15
                and dl_probs_used.get('p_post_tb', 1.0) < 0.15
                and dl_probs_used.get('p_trans', 1.0) < 0.15
            )
        )
    )
    normal_trans_cap = (effective_trans_thresh + 3.5) if strong_visual_normal else effective_trans_thresh
    cond_no_extreme = (trans_mm < normal_trans_cap and isp_ratio < 1.55)
    is_multimodal_normal = (
        cond_morph_normal and cond_proto_normal and cond_cnn_normal and cond_no_extreme
    )
    is_regional_normal = (
        cfg['ai_mode'] == 'regional_2pillar'
        and not dl_probs_used
        and cond_regional_morph_normal
        and cond_proto_normal
        and cond_no_extreme
    )
    is_normal_consensus = (is_multimodal_normal or is_regional_normal)

    # Guard 1: Intact Wall Guard (Rescues pure A1 from CNN false alarms)
    severe_visual_burst = (
        (not is_classic_a1_wedge)
        and (not is_normal_consensus)
        and (not is_body_intact)
        and (dl_pw_val >= 0.85)
        and (p_anom >= 0.55)
        and (proto_cls not in ('', 'Normal'))
        and (rel_coll < 0.72 or (delta_pw >= 0.70 and rel_coll < 0.85))
    )
    if q_seg >= 0.70 and delta_pw < pw_intact_max_mm and p_rule['p_pw'] < 0.15 and not severe_visual_burst:
        max_pw = 0.05 if is_classic_a1_wedge else 0.35
        s_pw = min(s_pw, max_pw)
        if (dl_pw_val >= 0.40 or s_pw >= max_pw) and dl_probs_used:
            triggered_guards.append(
                f"Intact Wall Guard (q_seg={q_seg:.2f}, delta_pw={delta_pw:.1f}mm: S_pw constrained to {s_pw:.4f} <= {max_pw:.2f})"
            )

    if severe_visual_burst and s_pw < 0.55:
        s_pw = max(s_pw, 0.55)
        s_frac = max(s_frac, 0.65)
        triggered_guards.append(
            f"Multimodal Visual Burst Support (dl_pw={dl_pw_val:.2f}, p_anom={p_anom:.2f}, rel_coll={rel_coll:.2f}, delta_pw={delta_pw:.2f}mm: S_pw >= 0.55)"
        )

    # Guard 2: Bone Fragment Floor Guard (Burst fracture with clear retropulsion)
    if delta_pw >= pw_floor_mm and not is_normal_consensus:
        s_pw = max(s_pw, 0.65)
        s_frac = max(s_frac, 0.70)
        triggered_guards.append(
            f"Bone Fragment Floor Guard (delta_pw={delta_pw:.1f}mm >= {pw_floor_mm:.1f}mm: S_pw and S_frac floored to >= 0.65)"
        )

    # Guard 3: Distraction Floor Guard (Interspinous widening B2 vs Burst A3/A4 vs Classic A1 Wedge / Intact Neighbor)
    intact_for_distraction = (
        has_morph_evidence and is_body_intact and delta_pw < pw_thresh and p_rule['p_fracture'] < 0.20
    )

    if not is_normal_consensus:
        # On C3-T9 without CNN or prototype confirmation, thoracic spinous slice obliquity
        # requires structural trauma evidence or extreme widening (>= 2.10x) before flagging B2.
        regional_unconfirmed_intact = (
            cfg['ai_mode'] == 'regional_2pillar'
            and (not is_proto_b2)
            and rel_coll >= 0.85
            and hm_hp >= 0.78
            and delta_pw < pw_thresh
            and trans_mm < 2.5
            and disc_deg < 10.0
        )
        is_burst_or_collapsed = (
            delta_pw >= min(2.0, pw_thresh)
            or rel_coll < 0.78
        )
        if regional_unconfirmed_intact:
            if isp_ratio >= 2.10:
                s_post_tb = max(s_post_tb, 0.65)
                s_frac = max(s_frac, 0.65)
                triggered_guards.append(
                    f"Distraction Floor Guard (regional extreme widening, isp_ratio={isp_ratio:.2f} >= 2.10: S_post_tb and S_frac floored to 0.65)"
                )
            elif isp_ratio >= 1.45:
                s_post_tb = min(s_post_tb, 0.35)
                triggered_guards.append(
                    f"Thoracic Spinous Obliquity Guard (rel_coll={rel_coll:.2f}, delta_pw={delta_pw:.1f}mm, isp={isp_ratio:.2f}: S_post_tb <= 0.35)"
                )
        elif intact_for_distraction:
            if isp_ratio >= 1.65 or (isp_ratio >= 1.45 and (is_proto_b2 or is_true_dl_distraction)):
                s_post_tb = max(s_post_tb, 0.65)
                s_frac = max(s_frac, 0.65)
                if isp_ratio >= 1.65:
                    triggered_guards.append(
                        f"Distraction Floor Guard (intact body, isp_ratio={isp_ratio:.2f} >= 1.65: S_post_tb and S_frac floored to 0.65)"
                    )
                else:
                    triggered_guards.append(
                        f"Distraction Floor Guard (intact body + multimodal, isp_ratio={isp_ratio:.2f}: S_post_tb and S_frac floored to 0.65)"
                    )
        elif is_burst_or_collapsed and prototype_result is not None:
            # Principle 2: Separate burst/collapsed vertebral body (A3/A4) from true B2 tension band disruption
            if is_proto_b2 or (isp_ratio >= 1.45 and is_true_dl_distraction) or isp_ratio >= 2.15:
                s_post_tb = max(s_post_tb, 0.65)
                s_frac = max(s_frac, 0.65)
                triggered_guards.append(
                    f"Distraction Floor Guard (isp_ratio={isp_ratio:.2f}: S_post_tb and S_frac floored to 0.65)"
                )
            elif s_post_tb > 0.25:
                s_post_tb = min(s_post_tb, 0.25)
                triggered_guards.append(
                    f"Burst vs B2 Consensus Guard (proto={proto_cls or 'none'}, delta_pw={delta_pw:.1f}mm, rel_coll={rel_coll:.2f}, isp_ratio={isp_ratio:.2f} < 2.15: S_post_tb <= 0.25)"
                )
        elif isp_ratio >= 1.45 or (isp_ratio >= 1.35 and is_true_dl_distraction):
            s_post_tb = max(s_post_tb, 0.65)
            s_frac = max(s_frac, 0.65)
            triggered_guards.append(
                f"Distraction Floor Guard (isp_ratio={isp_ratio:.2f}: S_post_tb and S_frac floored to 0.65)"
            )
        elif is_classic_a1_wedge and not is_true_dl_distraction and isp_ratio < 1.45:
            max_tb = 0.02 if isp_ratio < 1.30 else 0.10
            s_post_tb = min(s_post_tb, max_tb)
            triggered_guards.append(
                f"Classic A1 Wedge Guard (Ha/Hp={ha_hp:.2f}, delta_pw={delta_pw:.1f}mm: S_post_tb constrained to <= {max_tb:.2f})"
            )

    # Guard 4: Translation Floor Guard (phân tách Burst Collapse A3/A4 vs Dislocation C)
    if trans_mm >= effective_trans_thresh and not is_normal_consensus:
        excess_mm = max(0.0, trans_mm - effective_trans_thresh)
        trans_floor = round(min(0.90, 0.65 + 0.08 * excess_mm), 4)
        s_trans = max(s_trans, trans_floor)
        s_frac = max(s_frac, trans_floor)
        triggered_guards.append(
            f"Translation Floor Guard (translation_mm={trans_mm:.1f}mm >= {effective_trans_thresh:.1f}mm: S_trans floored to {trans_floor:.2f})"
        )
    elif is_intact_lumbar_slip and trans_mm < effective_trans_thresh:
        s_trans = min(s_trans, 0.45)
        triggered_guards.append(
            f"Lower Lumbar Degenerative Slip Guard (level={level_str}, trans={trans_mm:.1f}mm < {effective_trans_thresh:.1f}mm: S_trans capped <= 0.45)"
        )
    elif is_regional_intact_slip and trans_mm < effective_trans_thresh:
        s_trans = min(s_trans, 0.45)
        triggered_guards.append(
            f"Regional Intact Slip Guard (level={level_str}, trans={trans_mm:.1f}mm < {effective_trans_thresh:.1f}mm: S_trans capped <= 0.45)"
        )
    elif is_burst_collapse and (proto_is_burst or dl_trans_low) and trans_mm < effective_trans_thresh:
        s_trans = min(s_trans, 0.45)
        triggered_guards.append(
            f"Burst Collapse Guard (rel_coll={rel_coll:.2f}, delta_pw={delta_pw:.1f}mm: S_trans capped <= 0.45)"
        )

    # Guard 5: Hyperextension / Anterior Tension Band Floor Guard (Type B3)
    is_severe_burst_or_collapse = is_burst_collapse or (rel_coll < 0.72) or (ha_hp < 0.72 and delta_pw >= 2.0)
    allow_b3_on_burst = (disc_deg >= 25.0 and delta_pw < 2.0)
    if is_severe_burst_or_collapse and not allow_b3_on_burst:
        s_ant_tb = min(s_ant_tb, 0.25)
        triggered_guards.append(
            f"Burst Kyphosis B3 Suppression (rel_coll={rel_coll:.2f}, delta_pw={delta_pw:.1f}mm: S_ant_tb capped <= 0.25)"
        )
    elif (not is_normal_consensus) and (
        (disc_deg >= disc_angle_thresh and disc_ratio >= disc_ratio_thresh) or p_rule['p_ant_tb'] >= 0.65
    ):
        s_ant_tb = max(s_ant_tb, 0.65)
        intact_neighbor = (
            has_morph_evidence and is_body_intact and delta_pw < 1.5 and p_rule['p_fracture'] < 0.20
        )
        if not intact_neighbor:
            s_frac = max(s_frac, 0.65)
        triggered_guards.append(
            f"Anterior Tension Band Floor Guard (angle={disc_deg:.1f}deg, ratio={disc_ratio:.2f}: S_ant_tb floored to 0.65)"
        )

    # Guard 6: Intact Tension Band Guard (không triệt tiêu khi Prototype xác nhận B2)
    if (not is_proto_b2) and q_seg >= 0.75 and isp_ratio < 1.12 and p_rule['p_post_tb'] < 0.15:
        s_post_tb = min(s_post_tb, 0.35)
        if (dl_probs_used.get('p_post_tb', 0.0) >= 0.40 or s_post_tb >= 0.35) and dl_probs_used:
            triggered_guards.append(
                f"Intact Tension Band Guard (q_seg={q_seg:.2f}, isp_ratio={isp_ratio:.2f}: S_post_tb constrained to {s_post_tb:.4f} <= 0.35)"
            )

    if is_multimodal_normal:
        s_pw = min(s_pw, 0.35)
        s_trans = min(s_trans, 0.35)
        s_post_tb = min(s_post_tb, 0.35)
        s_ant_tb = min(s_ant_tb, 0.25)
        s_frac = min(s_frac, 0.35)
        triggered_guards.append(
            f"Multimodal Normal Consensus (rel_coll={rel_coll:.2f}, ha={ha_hp:.2f}, hm={hm_hp:.2f}, p_anom={p_anom:.2f}: S_pw/S_trans/S_post_tb/S_ant_tb/S_frac <= 0.35)"
        )
    elif is_regional_normal:
        s_pw = min(s_pw, 0.35)
        s_trans = min(s_trans, 0.35)
        s_post_tb = min(s_post_tb, 0.35)
        s_ant_tb = min(s_ant_tb, 0.25)
        s_frac = min(s_frac, 0.35)
        triggered_guards.append(
            f"Regional Normal Consensus ({cfg['region']}, rel_coll={rel_coll:.2f}, ha={ha_hp:.2f}, hm={hm_hp:.2f}, p_anom={p_anom:.2f}: S_pw/S_trans/S_post_tb/S_ant_tb/S_frac <= 0.35)"
        )

    # Guard 7 & 8: 2-Step Prototype Bank Gating & Support
    if prototype_result:
        # 1. Anomaly Gating
        if (
            p_anom < 0.35
            and delta_pw < min(1.5, pw_thresh)
            and trans_mm < max(3.5, trans_thresh)
            and isp_ratio < 1.55
            and (not dl_probs_used or dl_probs_used.get('p_fracture', 0.0) < 0.55)
        ):
            s_pw = min(s_pw, 0.20)
            s_post_tb = min(s_post_tb, 0.20)
            s_frac = min(s_frac, 0.25)
            if disc_deg < 25.0 and rel_coll >= 0.90:
                s_ant_tb = min(s_ant_tb, 0.35)
            triggered_guards.append(
                f"Prototype Anomaly Gating (p_anomaly={p_anom:.3f} < 0.35: suppressed concept activations)"
            )

        # 2. Distraction / B2 Support (đồng bộ ngưỡng >= 0.70 với aospine_rules.py)
        if is_proto_b2:
            s_post_tb = max(s_post_tb, 0.70)
            s_frac = max(s_frac, 0.65)
            triggered_guards.append(
                f"Prototype B2 Support (B2 prob={p_b2:.2f}, p_anomaly={p_anom:.2f}: S_post_tb floored to 0.70)"
            )

        # 3. Burst / Retropulsion Support
        p_burst = float(proto_probs.get('A3', 0.0)) + float(proto_probs.get('A4', 0.0))
        if (proto_cls in ('A3', 'A4') or p_burst >= 0.50) and p_anom >= 0.50 and delta_pw >= pw_thresh:
            s_pw = max(s_pw, 0.60)
            s_frac = max(s_frac, 0.65)
            triggered_guards.append(
                f"Prototype Burst Support (p_anomaly={p_anom:.2f}, delta_pw={delta_pw:.1f}mm)"
            )

    # Guard 9: Mid-Thoracic Regional Borderline Guard (T5-T9 without CNN)
    is_mid_thoracic_borderline = (
        (not is_normal_consensus)
        and bool(cfg.get('mid_thoracic_border_guard', False))
        and cfg['ai_mode'] == 'regional_2pillar'
        and (not dl_probs_used)
        and has_morph_evidence
        and rel_coll >= 0.82
        and (0.80 <= ha_hp <= 1.35)
        and delta_pw <= 2.3
        and trans_mm < effective_trans_thresh
        and isp_ratio < 1.55
        and not (proto_cls in ('A3', 'A4') and p_anom >= 0.75)
        and (
            ((0.78 <= hm_hp <= 1.35) and max(up_def, lo_def) < 2.5)
            or (
                (0.72 <= hm_hp <= 1.35)
                and min(up_def, lo_def) < 1.0
                and max(up_def, lo_def) < 4.5
                and (
                    prototype_result is None
                    or (p_anom < 0.65 and proto_cls not in ('A3', 'A4', 'B2', 'C'))
                )
            )
        )
    )
    if is_mid_thoracic_borderline:
        s_pw = min(s_pw, 0.25)
        s_frac = min(s_frac, 0.35)
        triggered_guards.append(
            f"Mid-Thoracic Regional Borderline Guard (level={level_str}, rel_coll={rel_coll:.2f}, ha={ha_hp:.2f}, hm={hm_hp:.2f}, delta_pw={delta_pw:.1f}mm: S_pw <= 0.25, S_frac <= 0.35)"
        )

    dl_split = float(dl_probs_used.get('p_split', 0.0)) if dl_probs_used else 0.0
    dl_proc = float(dl_probs_used.get('p_process', 0.0)) if dl_probs_used else 0.0
    raw_split = max(float(p_rule.get('p_split', 0.0)), dl_split)
    s_split = raw_split if raw_split >= 0.45 else 0.0
    s_process = (
        dl_proc
        if (dl_proc >= 0.50 and (not is_clear_burst_body) and (trans_mm < effective_trans_thresh))
        else 0.0
    )

    fused_probs = {
        'p_pw': float(round(float(np.clip(s_pw, 0.01, 0.99)), 4)),
        'p_ep2': float(round(float(np.clip(s_ep2, 0.01, 0.99)), 4)),
        'p_post_tb': float(round(float(np.clip(s_post_tb, 0.01, 0.99)), 4)),
        'p_ant_tb': float(round(float(np.clip(s_ant_tb, 0.01, 0.99)), 4)),
        'p_trans': float(round(float(np.clip(s_trans, 0.01, 0.99)), 4)),
        'p_fracture': float(round(float(np.clip(s_frac, 0.01, 0.99)), 4)),
        'p_split': float(round(s_split, 4)),
        'p_process': float(round(s_process, 4)),
    }
    if p_anom_val is not None:
        fused_probs['p_anomaly'] = p_anom_val
    if dl_probs_used and 'p_fracture' in dl_probs_used:
        fused_probs['dl_p_fracture'] = float(round(float(dl_probs_used['p_fracture']), 4))

    diagnostics = {
        'alpha_weights': alphas,
        'raw_p_rule': p_rule,
        'raw_p_dl': dl_probs_used,
        'fused_probs': fused_probs,
        'triggered_guards': triggered_guards,
        'q_seg': q_seg,
        'prototype_result': prototype_result or {},
        'ai_mode': cfg['ai_mode'],
        'spine_region': cfg['region'],
    }

    return fused_probs, diagnostics


def fuse_and_classify_spine(
    vertebrae_metrics: list[dict[str, Any]],
    dl_concept_probs_list: list[dict[str, float]] | None = None,
    dl_model_trained: bool = True,
    prototype_results_list: list[dict[str, Any]] | None = None,
    sequence_context_engine: Any = None,
    enable_sequence_context: bool = True,
    calibration_temperature: float | None = None,
) -> dict[str, Any]:
    """Fuse physical rules, 2-step prototype bank, and DL visual features across spine.

    Parameters
    ----------
    vertebrae_metrics : list of dict
        Physical measurements for each vertebra in cranial-to-caudal order.
    dl_concept_probs_list : list of dict, optional
        Precomputed DL concept probabilities matching vertebrae_metrics.
    dl_model_trained : bool
        Whether DL concept predictions should be dynamically fused.
    prototype_results_list : list of dict, optional
        Precomputed 2-step prototype inference results matching vertebrae_metrics.
    sequence_context_engine : Any, optional
        Optional SpineSequenceContextRefiner inference engine for Stage-4 sequence refinement.
    enable_sequence_context : bool
        Feature flag enabling Stage-4 sequence context refinement when engine is provided.

    Returns
    -------
    dict[str, Any]
        Dictionary with:
        - 'ranked_vertebrae': list of vertebrae classified and sorted by severity,
          each equipped with 'fusion_diagnostics'.
        - 'patient_summary': high-level diagnosis and triage summary.
    """
    if not vertebrae_metrics:
        return {'ranked_vertebrae': [], 'patient_summary': {}}

    fused_probs_list: list[dict[str, float]] = []
    diagnostics_by_level: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(vertebrae_metrics):
        dl_p = None
        if dl_concept_probs_list and idx < len(dl_concept_probs_list):
            dl_p = dl_concept_probs_list[idx]

        proto_r = None
        if prototype_results_list and idx < len(prototype_results_list):
            proto_r = prototype_results_list[idx]

        fused_p, diag = fuse_vertebra_concept_probabilities(
            item,
            dl_probs=dl_p,
            dl_model_trained=dl_model_trained,
            prototype_result=proto_r,
        )
        fused_probs_list.append(fused_p)
        level_key = str(item.get('level', f"V_{idx}"))
        diagnostics_by_level[level_key] = diag

    # Call rank_and_classify_spine with fused probabilities
    result = rank_and_classify_spine(
        vertebrae_metrics,
        fused_concept_probs_list=fused_probs_list,
        calibration_temperature=calibration_temperature,
    )

    # Attach fusion_diagnostics to each ranked vertebra
    for ev in result.get('ranked_vertebrae', []):
        lvl = str(ev.get('level', ''))
        ev['fusion_diagnostics'] = diagnostics_by_level.get(lvl, {})

    if enable_sequence_context and sequence_context_engine is not None:
        from spinal_ct.sequence_context import apply_sequence_context_refinement
        result = apply_sequence_context_refinement(
            result,
            enable_sequence_context=True,
            sequence_context_engine=sequence_context_engine,
            autoload=False,
            refine_classification=bool(getattr(sequence_context_engine, 'refine_classification', False)),
        )

    return result
