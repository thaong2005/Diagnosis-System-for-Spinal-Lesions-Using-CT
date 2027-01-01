"""AO Spine fuzzy clinical reasoning, probabilistic decision tree, and vertebra ranking."""
import json
from pathlib import Path
from typing import Any
import numpy as np

from spinal_ct.localization import (
    LEVELS,
    AOSPINE_TARGET_LEVELS,
    UPPER_CERVICAL_LEVELS,
    SACRAL_LEVELS,
    ANATOMICAL_REFERENCE_LEVELS,
    get_region_biomech_config,
)

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / 'models' / 'confidence_calibration.json'

# Standard international AO Spine classes and severity weights
AOSPINE_CLASSES = ('C', 'B3', 'B2', 'A4', 'A3', 'A2', 'A1', 'A0', 'Normal')

SEVERITY_WEIGHTS = {
    'C': 1.00,
    'B3': 0.90,
    'B2': 0.85,
    'A4': 0.70,
    'A3': 0.55,
    'A2': 0.45,
    'A1': 0.35,
    'A0': 0.15,
    'Normal': 0.02,
}

LOCALIZATION_CLASS_PRIOR = {
    'C': 0.20,
    'B3': 0.18,
    'B2': 0.16,
    'A4': 0.16,
    'A3': 0.14,
    'A2': 0.12,
    'A1': 0.10,
    'A0': 0.02,
    'Normal': 0.00,
}


def fuzzy_sigmoid(x: float, threshold: float, temperature: float, invert: bool = False) -> float:
    """Map a physical measurement to a calibrated probability in [0.01, 0.99].

    Parameters
    ----------
    x : float
        Measured physical or morphometric value.
    threshold : float
        Clinical cutoff value where sigmoid probability is exactly 0.50.
    temperature : float
        Slope/scale parameter controlling transition sharpness (must be > 0).
    invert : bool
        If True, smaller x yields higher probability (for collapse/height loss).

    Returns
    -------
    float
        Probability clipped to [0.01, 0.99] to prevent zero-probability collapse.
    """
    if temperature <= 0:
        raise ValueError('temperature must be strictly positive.')
    if not np.isfinite(x) or not np.isfinite(threshold):
        return 0.01 if not invert else 0.99

    diff = (x - threshold) / temperature
    if invert:
        diff = -diff

    diff_clipped = float(np.clip(diff, -50.0, 50.0))
    p = 1.0 / (1.0 + np.exp(-diff_clipped))
    return float(np.clip(p, 0.01, 0.99))


def apply_temperature_scaling(
    class_probs: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    """Apply post-hoc temperature scaling over positive probability classes.

    Preserves exact argmax ordering, structural zero classes (e.g. A2=0.0 without
    coronal split, C=0.0 without translation), and unit probability sum.
    """
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    keys = list(class_probs.keys())
    if not keys:
        return {}

    if abs(temp - 1.0) <= 1e-9:
        raw = np.array([max(0.0, float(class_probs[k])) for k in keys], dtype=np.float64)
        tot = float(raw.sum())
        if tot > 0.0:
            raw = raw / tot
        return {k: round(float(raw[i]), 4) for i, k in enumerate(keys)}

    active_idx = [i for i, k in enumerate(keys) if float(class_probs[k]) > 0.0]
    if not active_idx:
        return {k: 0.0 for k in keys}

    vals = np.clip(
        np.array([float(class_probs[keys[i]]) for i in active_idx], dtype=np.float64),
        1e-6,
        1.0,
    )
    logits = np.log(vals) / temp
    logits = logits - float(np.max(logits))
    ex = np.exp(logits)
    ex = ex / float(np.sum(ex))

    out = {k: 0.0 for k in keys}
    for pos, i in enumerate(active_idx):
        out[keys[i]] = round(float(ex[pos]), 4)
    return out


def load_confidence_calibration_temperature(
    config_path: str | Path | None = None,
    fold_id: int | None = None,
) -> float:
    """Load calibrated temperature from JSON config with graceful fallback to 1.0."""
    path = Path(config_path) if config_path is not None else DEFAULT_CALIBRATION_PATH
    if not path.is_file():
        return 1.0
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or data.get('enabled', True) is False:
            return 1.0
        if fold_id is not None:
            fold_map = data.get('fold_temperatures')
            if isinstance(fold_map, dict) and str(fold_id) in fold_map:
                t_fold = float(fold_map[str(fold_id)])
                if np.isfinite(t_fold) and t_fold > 0.0:
                    return t_fold
        t_val = float(data.get('temperature', 1.0))
        if np.isfinite(t_val) and t_val > 0.0:
            return t_val
    except Exception:
        return 1.0
    return 1.0


def is_classic_wedge_fracture(metrics: dict[str, Any], s_ep2: float = 0.0) -> bool:
    """Biomechanical consistency check for isolated anterior wedge compression fracture (A1).
    
    Clinical criteria:
    - Anterior height loss (Ha/Hp < 0.82)
    - Asymmetric anterior vs middle/posterior (Ha/Hp <= Hm/Hp + 0.05)
    - Preserved overall body height (RelColl >= 0.78)
    - Intact inferior endplate (lower_endplate_deformity < 1.5 mm)
    - Intact posterior wall (delta_posterior_mm < 1.0 mm)
    - No sagittal translation (translation_mm < 1.5 mm)
    - No hyperextension gaping (anterior_disc_angle_deg < 15.0 deg)
    - No comminuted endplate fracture (s_ep2 < 0.40)
    """
    h_info = metrics.get('heights') or {}
    ha_hp = float(metrics.get('ha_hp_ratio', h_info.get('anterior_posterior_ratio', 1.0)))
    hm_hp = float(metrics.get('hm_hp_ratio', h_info.get('middle_posterior_ratio', 1.0)))
    rel_coll = float(metrics.get('relative_collapse_ratio', 1.0))
    delta_pw = float(metrics.get('delta_posterior_mm', 0.0))
    trans_mm = float(metrics.get('translation_mm', 0.0))
    disc_deg = float(metrics.get('anterior_disc_angle_deg', 0.0))
    lo_def = float(metrics.get('lower_endplate_deformity_mm', 0.0))

    return bool(
        ha_hp < 0.82
        and ha_hp <= hm_hp + 0.05
        and rel_coll >= 0.78
        and s_ep2 < 0.40
        and delta_pw < 1.5
        and trans_mm < 1.5
        and disc_deg < 15.0
        and lo_def < 1.5
    )


def compute_anatomical_rule_probabilities(metrics: dict[str, Any]) -> dict[str, float]:
    """Compute calibrated probabilities for 6 core anatomical concepts from physical metrics.

    Concepts:
    - p_trans: Vertebral body displacement/translation (Type C)
    - p_ant_tb: Anterior tension band disruption / hyperextension (Type B3)
    - p_post_tb: Posterior tension band disruption / interspinous distraction (Type B2)
    - p_pw: Posterior wall fragment retropulsion into spinal canal (Type A3/A4)
    - p_ep2: Both endplates comminution / complete vertebral collapse (A4 vs A3/A1)
    - p_fracture: Presence of vertebral body fracture / height loss

    Parameters
    ----------
    metrics : dict[str, Any]
        Dictionary of measurements from spinal_ct.morphometry.

    Returns
    -------
    dict[str, float]
        Calibrated probabilities for each anatomical concept in [0.01, 0.99].
    """
    # 0. Morphological intactness analysis
    level_name_up = str(metrics.get('level', '')).upper()
    cfg = get_region_biomech_config(level_name_up)
    pw_thresh = cfg['pw_thresh_mm']

    h_info = metrics.get('heights') or {}
    ha_hp = float(metrics.get('ha_hp_ratio', h_info.get('anterior_posterior_ratio', 1.0)))
    hm_hp = float(metrics.get('hm_hp_ratio', h_info.get('middle_posterior_ratio', 1.0)))
    relative_collapse_ratio = float(metrics.get('relative_collapse_ratio', 1.0))
    upper_deformity = metrics.get('upper_endplate_deformity_mm')
    lower_deformity = metrics.get('lower_endplate_deformity_mm')
    coronal_split_mm = float(metrics.get('coronal_split_mm', 0.0))
    up_def_val = float(upper_deformity) if upper_deformity is not None else 0.0
    lo_def_val = float(lower_deformity) if lower_deformity is not None else 0.0

    has_endplate_data = (upper_deformity is not None and lower_deformity is not None)
    ep_noise_thresh = 2.0
    if cfg['ai_mode'] == 'regional_2pillar' and relative_collapse_ratio >= 0.85:
        if hm_hp >= 1.25 and ha_hp >= 0.75:
            # Cervicothoracic beveling (short Hp relative to Hm without collapse) causes artificial endplate bulge
            ep_noise_thresh = 6.5
        elif relative_collapse_ratio >= 0.90 and min(ha_hp, hm_hp) >= 0.84:
            ep_noise_thresh = 3.2

    if has_endplate_data:
        is_morphologically_intact = (
            ha_hp >= 0.80 and hm_hp >= 0.80 and relative_collapse_ratio >= 0.85
            and up_def_val < ep_noise_thresh and lo_def_val < ep_noise_thresh and coronal_split_mm <= 2.0
        )
    else:
        is_morphologically_intact = (
            ha_hp >= 0.85 and hm_hp >= 0.85 and relative_collapse_ratio >= 0.88
            and float(metrics.get('delta_posterior_mm', 0.0)) < pw_thresh and coronal_split_mm <= 2.0
        )

    # 1. Translation / dislocation (Type C)
    translation_mm = float(metrics.get('translation_mm', 0.0))
    trans_thresh = cfg['trans_thresh_mm']
    p_trans = fuzzy_sigmoid(translation_mm, threshold=trans_thresh, temperature=0.8)
    if is_morphologically_intact and translation_mm < trans_thresh + 1.0:
        p_trans = min(p_trans, 0.05)

    # 2. Anterior tension band (Type B3): geometric mean of opening angle and height ratio
    # Physiological lumbar lordotic disc angle is naturally 10°-14°, increasing to 15°-20° at L4-L5.
    anterior_disc_angle_deg = float(metrics.get('anterior_disc_angle_deg', 0.0))
    disc_opening_ratio = float(metrics.get('disc_opening_ratio', 1.0))
    angle_thresh = cfg['disc_angle_thresh_deg']
    opening_thresh = cfg['disc_opening_thresh']

    if anterior_disc_angle_deg < angle_thresh or disc_opening_ratio < opening_thresh:
        p_ant_tb = 0.01
    else:
        p_angle = fuzzy_sigmoid(anterior_disc_angle_deg, threshold=angle_thresh + 2.5, temperature=1.5)
        p_open = fuzzy_sigmoid(disc_opening_ratio, threshold=opening_thresh + 0.4, temperature=0.35)
        p_ant_tb = float(np.clip(np.sqrt(p_angle * p_open), 0.01, 0.99))

    if is_morphologically_intact:
        intact_angle_thresh = (angle_thresh + 2.0) if level_name_up in ('L2', 'L3', 'L4', 'L5') else angle_thresh
        if anterior_disc_angle_deg < intact_angle_thresh:
            p_ant_tb = min(p_ant_tb, 0.05)

    # 3. Posterior tension band (Type B2): interspinous distance ratio (ISP Ratio)
    isp_ratio = float(metrics.get('isp_ratio', 1.0))
    p_post_tb = fuzzy_sigmoid(isp_ratio, threshold=1.45, temperature=0.08)

    # 4. Posterior wall retropulsion (Type A3/A4)
    delta_posterior_mm = float(metrics.get('delta_posterior_mm', 0.0))
    if is_morphologically_intact:
        p_pw = 0.01
    else:
        p_pw = fuzzy_sigmoid(delta_posterior_mm, threshold=pw_thresh, temperature=0.5)

    # Guard against false A3/A4 on non-collapsed vertebra
    if relative_collapse_ratio >= 0.88 and min(ha_hp, hm_hp) >= 0.82 and max(up_def_val, lo_def_val) < 2.0:
        p_pw = min(p_pw, 0.15)

    # 5. Both endplates / symmetric collapse (A4 vs A3/A1)
    p_collapse = fuzzy_sigmoid(relative_collapse_ratio, threshold=0.78, temperature=0.06, invert=True)

    both_endplates_fractured = metrics.get('both_endplates_fractured')

    if both_endplates_fractured is not None:
        p_ep2 = max(p_collapse, 0.85) if bool(both_endplates_fractured) else min(p_collapse, 0.25)
    elif upper_deformity is not None and lower_deformity is not None:
        up_def = float(upper_deformity)
        lo_def = float(lower_deformity)
        p_up = fuzzy_sigmoid(up_def, threshold=2.0, temperature=0.5)
        p_lo = fuzzy_sigmoid(lo_def, threshold=2.0, temperature=0.5)
        p_ep_geom = float(np.sqrt(p_up * p_lo))
        is_isolated_single_ep = ((up_def < 0.8 or lo_def < 0.8) and relative_collapse_ratio >= 0.62)
        if (
            (up_def >= 1.5 and lo_def >= 1.5)
            or (relative_collapse_ratio < 0.72 and hm_hp < 0.75)
            or (relative_collapse_ratio < 0.65 and ha_hp >= 0.75)
            or (relative_collapse_ratio < 0.76 and ha_hp >= 0.85 and hm_hp >= 0.85)
            or (
                relative_collapse_ratio < 0.65
                and delta_posterior_mm >= cfg['pw_floor_mm']
                and not is_isolated_single_ep
            )
        ):
            # Bilateral endplate involvement, central crush, or severe burst collapse -> A4
            p_ep2 = max(p_ep_geom, p_collapse)
        elif (
            (relative_collapse_ratio >= 0.72 or hm_hp >= 0.75)
            and ((up_def >= 1.8 and lo_def < 1.5) or (lo_def >= 1.8 and up_def < 1.5))
        ):
            # Asymmetric single-endplate burst (A3)
            p_ep2 = min(p_ep_geom, 0.25)
        else:
            p_ep2 = p_ep_geom
    else:
        # Height symmetry analysis: distinguish A4 symmetric burst from A3 asymmetric wedge burst
        hp_rel = float(metrics.get('hp_relative_ratio', metrics.get('posterior_height_collapse_ratio', 1.0)))

        # In severe A3, an isolated single endplate crush can drop relative_collapse_ratio < 0.78,
        # but ha_hp_ratio is severely wedged (< 0.65) while posterior height Hp remains largely intact (hp_rel > 0.88).
        if relative_collapse_ratio < 0.78 and ha_hp < 0.65 and hp_rel > 0.88:
            # Asymmetric single-endplate wedge burst (A3): reduce p_ep2 to prevent false A4
            p_ep2 = float(np.clip(p_collapse * 0.30, 0.01, 0.35))
        elif relative_collapse_ratio < 0.78:
            # Symmetric or bilateral endplate burst (A4)
            p_ep2 = max(p_collapse, 0.78)
        else:
            p_ep2 = p_collapse

    # 6. Coronal split indicator (Type A2)
    p_split_input = metrics.get('p_split')
    if p_split_input is not None:
        p_split = float(np.clip(p_split_input, 0.0, 1.0))
    elif coronal_split_mm > 2.0:
        p_split = fuzzy_sigmoid(coronal_split_mm, threshold=2.5, temperature=0.5)
    else:
        p_split = 0.0

    # 7. Fracture presence: maximum of internal Genant drop, relative collapse, retropulsion, or coronal split
    if is_morphologically_intact:
        p_fracture = 0.01
    else:
        genant_ratio = min(ha_hp, hm_hp)
        p_genant = fuzzy_sigmoid(genant_ratio, threshold=0.82, temperature=0.05, invert=True)
        p_rel_frac = fuzzy_sigmoid(relative_collapse_ratio, threshold=0.84, temperature=0.05, invert=True)
        p_ep_max = fuzzy_sigmoid(max(up_def_val, lo_def_val), threshold=ep_noise_thresh, temperature=0.4)
        p_fracture = float(np.clip(max(p_genant, p_rel_frac, p_pw, p_split, p_ep_max), 0.01, 0.99))

        # Genant Grade 1-2 standard: height loss >= 20% (ha_hp <= 0.80 or hm_hp <= 0.80)
        # represents an unambiguous structural fracture with high clinical certainty.
        if (ha_hp <= 0.80 or hm_hp <= 0.80) and relative_collapse_ratio >= 0.70:
            p_fracture = max(p_fracture, 0.95)

    # Classic A1 Wedge Guard: isolated wedge compression fracture with intact posterior wall,
    # intact alignment, single endplate (rel_coll >= 0.78, p_ep2 < 0.40, lo_def < 1.5)
    is_classic_a1_wedge = is_classic_wedge_fracture(metrics, s_ep2=p_ep2)

    # Isolated B2 suppression: an intact vertebral body without translation cannot have isolated B2 disruption.
    # Similarly, a classic A1 wedge fracture with intact walls cannot be overridden into B2 unless substantial widening (>= 1.35)
    if is_morphologically_intact or (p_fracture < 0.40 and translation_mm < 2.0):
        p_post_tb = min(p_post_tb, 0.05)
    elif is_classic_a1_wedge and isp_ratio < 1.30:
        p_post_tb = min(p_post_tb, 0.02)
    elif is_classic_a1_wedge and isp_ratio < 1.35:
        p_post_tb = min(p_post_tb, 0.10)

    return dict(
        p_trans=round(p_trans, 4),
        p_ant_tb=round(p_ant_tb, 4),
        p_post_tb=round(p_post_tb, 4),
        p_pw=round(p_pw, 4),
        p_ep2=round(p_ep2, 4),
        p_fracture=round(p_fracture, 4),
        p_split=round(p_split, 4),
    )


def evaluate_aospine_decision_tree(
    metrics: dict[str, Any],
    fused_concept_probs: dict[str, float] | None = None,
    *,
    calibration_temperature: float | None = None,
) -> dict[str, Any]:
    """Evaluate AO Spine hierarchical decision tree from anatomical probabilities.

    Applies the international AO Spine priority order (C > B > A > Normal),
    the Combined Morphology rule for B2, Modifier M1/M2 flags, and indeterminate rejection.

    Parameters
    ----------
    metrics : dict[str, Any]
        Physical metrics dictionary for the vertebra.
    fused_concept_probs : dict[str, float] | None
        Optional externally fused probabilities (for Phase 2/3 DL fusion).
        If None, computed automatically via compute_anatomical_rule_probabilities.

    Returns
    -------
    dict[str, Any]
        Evaluation result including predicted_class, confidence, secondary_subtype,
        class_probabilities, modifiers, is_indeterminate, and clinical_rationale_vi.
    """
    lvl_raw = str(metrics.get('level', 'Đốt sống'))
    cfg = get_region_biomech_config(lvl_raw)

    if metrics.get('is_fov_truncated') or metrics.get('predicted_class') == 'Ngoài vùng khảo sát (Chạm biên CT)':
        level_name = lvl_raw
        clean_raw_metrics = dict(
            delta_posterior_mm=0.0,
            isp_ratio=1.0,
            translation_mm=0.0,
            relative_collapse_ratio=1.0,
            anterior_disc_angle_deg=0.0,
            ha_hp_ratio=1.0,
            hm_hp_ratio=1.0,
        )
        return dict(
            level=level_name,
            predicted_class='Ngoài vùng khảo sát (Chạm biên CT)',
            confidence=1.0,
            secondary_subtype=None,
            class_probabilities={c: (1.0 if c == 'Normal' else 0.0) for c in ('Normal', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'C')},
            concept_probs={k: 0.0 for k in ('p_trans', 'p_ant_tb', 'p_post_tb', 'p_pw', 'p_ep2', 'p_fracture', 'p_split')},
            raw_metrics=clean_raw_metrics,
            modifier_m1=False,
            modifier_m2=False,
            modifiers=[],
            is_indeterminate=True,
            rejection_reasons=['Đốt sống bị cắt cụt do chạm mép biên trường chụp (FOV Truncated)'],
            clinical_rationale_vi=f"{level_name} - Ngoài vùng khảo sát (Chạm biên CT): Đốt sống bị cắt cụt ở biên ảnh CT, không đủ cơ sở đánh giá biến dạng.",
            lesion_severity_score=0.0,
            ai_mode=cfg['ai_mode'],
            spine_region=cfg['region'],
        )

    lvl_upper = lvl_raw.upper()
    if lvl_upper in UPPER_CERVICAL_LEVELS:
        clean_raw_metrics = dict(
            delta_posterior_mm=0.0,
            isp_ratio=1.0,
            translation_mm=0.0,
            relative_collapse_ratio=1.0,
            anterior_disc_angle_deg=0.0,
            ha_hp_ratio=1.0,
            hm_hp_ratio=1.0,
        )
        anat_desc = 'C1 (Đốt đội/Atlas)' if lvl_upper == 'C1' else 'C2 (Đốt trục/Axis)'
        return dict(
            level=lvl_upper,
            predicted_class=f'{lvl_upper} (Cổ trên · Tham chiếu)',
            confidence=1.0,
            secondary_subtype=None,
            class_probabilities={c: (1.0 if c == 'Normal' else 0.0) for c in ('Normal', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'C')},
            concept_probs={k: 0.0 for k in ('p_trans', 'p_ant_tb', 'p_post_tb', 'p_pw', 'p_ep2', 'p_fracture', 'p_split')},
            raw_metrics=clean_raw_metrics,
            modifier_m1=False,
            modifier_m2=False,
            modifiers=[],
            is_indeterminate=False,
            rejection_reasons=[],
            clinical_rationale_vi=f"{lvl_upper} - {anat_desc}: Mốc tham chiếu giải phẫu cột sống cổ trên (C1–C2); không phân loại AO Spine Subaxial.",
            lesion_severity_score=0.0,
            ai_mode='anatomical_reference',
            spine_region='upper_cervical',
        )

    if lvl_upper in SACRAL_LEVELS:
        level_name = 'S1'
        clean_raw_metrics = dict(
            delta_posterior_mm=0.0,
            isp_ratio=1.0,
            translation_mm=0.0,
            relative_collapse_ratio=1.0,
            anterior_disc_angle_deg=0.0,
            ha_hp_ratio=1.0,
            hm_hp_ratio=1.0,
        )
        return dict(
            level=level_name,
            predicted_class='S1 (Tham chiếu)',
            confidence=1.0,
            secondary_subtype=None,
            class_probabilities={c: (1.0 if c == 'Normal' else 0.0) for c in ('Normal', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'C')},
            concept_probs={k: 0.0 for k in ('p_trans', 'p_ant_tb', 'p_post_tb', 'p_pw', 'p_ep2', 'p_fracture', 'p_split')},
            raw_metrics=clean_raw_metrics,
            modifier_m1=False,
            modifier_m2=False,
            modifiers=[],
            is_indeterminate=False,
            rejection_reasons=[],
            clinical_rationale_vi="S1 - Xương cùng (Sacrum): Dùng làm mốc giải phẫu tham chiếu cho tầng thắt lưng L5.",
            lesion_severity_score=0.0,
            ai_mode='anatomical_reference',
            spine_region='sacral',
        )

    probs = fused_concept_probs or compute_anatomical_rule_probabilities(metrics)

    s_trans = probs['p_trans']
    s_ant_tb = probs['p_ant_tb']
    s_post_tb = probs['p_post_tb']
    s_pw = probs['p_pw']
    s_ep2 = probs['p_ep2']
    s_frac = probs['p_fracture']
    s_split = probs.get('p_split', 0.0)
    s_process = float(probs.get('p_process', 0.0))

    isp_ratio = float(metrics.get('isp_ratio', 1.0))

    # Priority routing C > B > A > Normal
    # Type C requires confirmed translation/dislocation (s_trans >= 0.50)
    s_c = s_trans if s_trans >= 0.50 else 0.0
    # Clear burst (s_pw >= 0.50) requires confirmed distraction (s_post_tb >= 0.45 overall,
    # and >= 0.55 when isp_ratio < 1.45) before B2 overtakes A3/A4.
    b2_blocked_by_burst = (
        s_pw >= 0.50
        and (
            s_post_tb < 0.45
            or (isp_ratio < 1.45 and s_post_tb < 0.55)
        )
    )
    s_b2_eff = 0.0 if b2_blocked_by_burst else s_post_tb
    s_bc = max(s_c, s_ant_tb, s_b2_eff)
    s_bc_normal = max(s_c, s_ant_tb, s_post_tb)

    if s_c >= 0.65:
        rem_a = (1.0 - s_c) * (1.0 - s_ant_tb) * (1.0 - s_b2_eff)
        rem_norm = (1.0 - s_c) * (1.0 - s_ant_tb) * (1.0 - s_post_tb)
    else:
        rem_a = 1.0 - s_bc
        rem_norm = 1.0 - s_bc_normal

    raw_scores = {
        'C': s_c,
        'B3': (1.0 - s_c) * s_ant_tb,
        'B2': (1.0 - s_c) * (1.0 - s_ant_tb) * s_b2_eff if (s_frac >= 0.40 or s_c >= 0.40) else 0.0,
        'A4': rem_a * s_frac * s_pw * s_ep2,
        'A3': rem_a * s_frac * s_pw * (1.0 - s_ep2),
        'A0': rem_a * (1.0 - s_frac) * s_process if s_process > 0.0 else rem_a * (1.0 - s_frac) * 0.05,
        'Normal': rem_norm * (1.0 - s_frac) * (1.0 - s_process) if s_process > 0.0 else rem_norm * (1.0 - s_frac),
    }

    # A1 vs A2 routing: only activate A2 branch when explicit coronal split is present (> 2.0 mm)
    if s_split > 0.0:
        raw_scores['A2'] = rem_a * s_frac * (1.0 - s_pw) * s_split
        raw_scores['A1'] = rem_a * s_frac * (1.0 - s_pw) * (1.0 - s_split)
    else:
        raw_scores['A2'] = 0.0
        raw_scores['A1'] = rem_a * s_frac * (1.0 - s_pw)

    total_raw = sum(raw_scores.values())
    class_probs = {k: float(v / max(total_raw, 1e-6)) for k, v in raw_scores.items()}

    p_abnormal_val = 1.0 - float(class_probs.get('Normal', 0.0))
    predicted_class = max(class_probs, key=class_probs.get)
    if predicted_class == 'Normal' and p_abnormal_val >= 0.70:
        abnormal_candidates = {k: v for k, v in class_probs.items() if k not in ('Normal', 'A0')}
        predicted_class = max(abnormal_candidates, key=abnormal_candidates.get)
    confidence = float(class_probs[predicted_class])

    used_burst_split = False
    if predicted_class in ('A1', 'A2'):
        p_burst = float(class_probs.get('A3', 0.0)) + float(class_probs.get('A4', 0.0))
        p_non_burst = float(class_probs.get('A1', 0.0)) + float(class_probs.get('A2', 0.0))
        if p_burst > p_non_burst:
            predicted_class = 'A4' if class_probs.get('A4', 0.0) >= class_probs.get('A3', 0.0) else 'A3'
            confidence = float(p_burst)
            used_burst_split = True

    # Check for Classic A1 Wedge Guard
    is_classic_a1_wedge = is_classic_wedge_fracture(metrics, s_ep2=s_ep2)

    # Combined Morphology Rule for B2
    # If posterior tension band is disrupted and vertebral body has fracture:
    # AO Spine dictates primary class B2 with secondary A subtype
    secondary_subtype = None
    if (not b2_blocked_by_burst) and s_trans < 0.50 and s_frac >= 0.40 and (
        (s_post_tb >= 0.65 and isp_ratio >= 1.45) or s_post_tb >= 0.68
    ):
        predicted_class = 'B2'
        confidence = float(max(confidence, class_probs.get('B2', 0.50)))
        if s_pw >= 0.50 and s_ep2 >= 0.50:
            secondary_subtype = 'A4'
        elif s_pw >= 0.50:
            secondary_subtype = 'A3'
        elif s_split >= 0.50:
            secondary_subtype = 'A2'
        elif s_frac >= 0.50:
            secondary_subtype = 'A1'

    # Modifiers
    modifier_m1 = bool(isp_ratio > 1.15 and predicted_class not in ('B2', 'C', 'Normal'))
    modifier_m2 = bool(predicted_class == 'B3' or metrics.get('modifier_m2', False))

    modifiers: list[str] = []
    if modifier_m1:
        modifiers.append('M1: Nghi ngờ tổn thương dải căng sau trên CT (ISP ratio > 1.15)')
    if modifier_m2:
        modifiers.append('M2: Cột sống cứng khớp / Bệnh lý DISH đi kèm')

    # Rejection Flag / Indeterminate State
    q_seg = float(metrics.get('q_seg', 1.0))
    if isinstance(metrics.get('spinous_tip'), dict):
        q_seg = float(metrics['spinous_tip'].get('q_seg', q_seg))

    p_abnormal = float(1.0 - class_probs.get('Normal', 0.0))
    rejection_reasons: list[str] = []
    if q_seg < 0.40:
        rejection_reasons.append(f'Chất lượng phân đoạn mask thấp (q_seg={q_seg:.2f} < 0.40)')
    if confidence < 0.45 and p_abnormal < 0.70:
        rejection_reasons.append(f'Độ tin cậy phân loại chưa đủ cao (confidence={confidence:.2f} < 0.45, p_abnormal={p_abnormal:.2f} < 0.70)')

    is_indeterminate = len(rejection_reasons) > 0

    # Post-hoc temperature scaling for fractured vertebrae (preserves predicted_class, is_indeterminate & Normal)
    eff_temp = (
        load_confidence_calibration_temperature()
        if calibration_temperature is None
        else float(calibration_temperature)
    )
    if abs(eff_temp - 1.0) > 1e-9 and predicted_class not in ('Normal', 'A0'):
        class_probs = apply_temperature_scaling(class_probs, eff_temp)
        if used_burst_split:
            confidence = float(class_probs.get('A3', 0.0) + class_probs.get('A4', 0.0))
        else:
            confidence = float(class_probs[predicted_class])

    # Clinical Rationale Generation (Tiếng Việt súc tích)
    level_name = str(metrics.get('level', 'Đốt sống'))
    trans_mm = float(metrics.get('translation_mm', 0.0))
    disc_deg = float(metrics.get('anterior_disc_angle_deg', 0.0))
    disc_ratio = float(metrics.get('disc_opening_ratio', 1.0))
    delta_pw = float(metrics.get('delta_posterior_mm', 0.0))
    rel_coll = float(metrics.get('relative_collapse_ratio', 1.0))
    h_info = metrics.get('heights') or {}
    ha_hp = float(metrics.get('ha_hp_ratio', h_info.get('anterior_posterior_ratio', 1.0)))

    trans_thresh = cfg['trans_thresh_mm']

    if predicted_class == 'C':
        rationale = (f"{level_name} - Gãy trật cột sống loại C: Trượt/di lệch thân đốt {trans_mm:.1f} mm "
                     f"(vượt ngưỡng an toàn {trans_thresh:.1f} mm), mất vững hoàn toàn 3 cột.")
    elif predicted_class == 'B3':
        ang_th = cfg['disc_angle_thresh_deg']
        rat_th = cfg['disc_opening_thresh']
        rationale = (f"{level_name} - Tổn thương dải căng trước loại B3 (Hyperextension): "
                     f"Toác góc đĩa đệm trước {disc_deg:.1f}° (ngưỡng {ang_th:.0f}°) và tỷ số mở rộng đĩa đệm {disc_ratio:.2f} lần (ngưỡng {rat_th:.1f}).")
    elif predicted_class == 'B2':
        sub_note = f" (kèm gãy thân đốt kiểu {secondary_subtype})" if secondary_subtype else ""
        if isp_ratio >= 1.45:
            rationale = (
                f"{level_name} - Tổn thương dải căng sau B2{sub_note}: "
                f"Toác khoảng liên gai sau (tỷ lệ {isp_ratio:.2f} lần, vượt ngưỡng 1.45)."
            )
        else:
            rationale = (
                f"{level_name} - Tổn thương dải căng sau B2{sub_note}: "
                f"Phát hiện bất thường cung sau/dây chằng qua hợp nhất đa phương thức (ISP={isp_ratio:.2f})."
            )
    elif predicted_class == 'A4':
        pct_coll = max(0.0, (1.0 - rel_coll) * 100.0)
        pct_kept = min(100.0, rel_coll * 100.0)
        rationale = (f"{level_name} - Gãy vỡ nhiều mảnh hoàn toàn A4: Tường sau lồi {delta_pw:.1f} mm "
                     f"vào ống sống, sập lún toàn thân (xẹp lún -{pct_coll:.0f}%, bảo tồn {pct_kept:.0f}% chiều cao), tổn thương cả 2 mâm đốt.")
    elif predicted_class == 'A3':
        pct_coll = max(0.0, (1.0 - rel_coll) * 100.0)
        pct_kept = min(100.0, rel_coll * 100.0)
        rationale = (f"{level_name} - Gãy vỡ nhiều mảnh không hoàn toàn A3: Tường sau lồi {delta_pw:.1f} mm "
                     f"vào ống sống, tổn thương 1 mâm đốt (xẹp lún -{pct_coll:.0f}%, bảo tồn {pct_kept:.0f}% chiều cao).")
    elif predicted_class == 'A2':
        coronal_split = float(metrics.get('coronal_split_mm', 0.0))
        rationale = (f"{level_name} - Gãy chẻ/tách A2: Đường nứt chẻ dọc thân đốt "
                     f"({coronal_split:.1f} mm), tường sau nguyên vẹn.")
    elif predicted_class == 'A1':
        pct_ha_hp = ha_hp * 100.0
        rationale = (f"{level_name} - Gãy lún chêm A1: Chiều cao trước giảm (chiều cao trước/sau: {pct_ha_hp:.0f}%), "
                     f"tường sau nguyên vẹn (độ lồi {delta_pw:.1f} mm).")
    elif predicted_class == 'A0':
        rationale = f"{level_name} - Gãy phụ không đáng kể A0: Không ảnh hưởng thân đốt sống."
    else:
        rationale = (f"{level_name} - Đốt sống bình thường: Chiều cao thân đốt (trước/sau: {ha_hp*100:.0f}%), "
                     f"tường sau và dải căng sau đều trong giới hạn sinh lý.")

    raw_metrics = dict(
        delta_posterior_mm=round(delta_pw, 2),
        isp_ratio=round(isp_ratio, 3),
        translation_mm=round(trans_mm, 2),
        relative_collapse_ratio=round(rel_coll, 3),
        anterior_disc_angle_deg=round(disc_deg, 2),
        ha_hp_ratio=round(ha_hp, 3),
        hm_hp_ratio=round(float(metrics.get('hm_hp_ratio', h_info.get('middle_posterior_ratio', 1.0))), 3),
    )

    c_probs = dict(probs)
    c_probs['relative_collapse_ratio'] = round(rel_coll, 3)
    c_probs['isp_ratio'] = round(isp_ratio, 3)
    c_probs['translation_mm'] = round(trans_mm, 2)
    c_probs['delta_posterior_mm'] = round(delta_pw, 2)

    return dict(
        level=level_name,
        predicted_class=predicted_class,
        confidence=round(confidence, 4),
        secondary_subtype=secondary_subtype,
        class_probabilities={k: round(v, 4) for k, v in class_probs.items()},
        concept_probs=c_probs,
        raw_metrics=raw_metrics,
        modifier_m1=modifier_m1,
        modifier_m2=modifier_m2,
        modifiers=modifiers,
        is_indeterminate=is_indeterminate,
        rejection_reasons=rejection_reasons,
        clinical_rationale_vi=rationale,
        ai_mode=cfg['ai_mode'],
        spine_region=cfg['region'],
    )


def rank_and_classify_spine(
    vertebrae_metrics: list[dict[str, Any]],
    fused_concept_probs_list: list[dict[str, float]] | None = None,
    *,
    calibration_temperature: float | None = None,
) -> dict[str, Any]:
    """Evaluate and rank a sequence of vertebrae (e.g. T10 to L5) by lesion severity.

    Implements smart intervertebral pairing resolution: when interspinous widening
    or disc gaping occurs between adjacent vertebrae (i, i+1), the lesion is
    attributed to the vertebra exhibiting greater vertebral body comminution/fracture.

    Parameters
    ----------
    vertebrae_metrics : list[dict[str, Any]]
        List of vertebra morphometry dictionaries along the spine.
    fused_concept_probs_list : list[dict[str, float]] | None
        Optional list of fused concept probability dicts matching vertebrae_metrics.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - 'ranked_vertebrae': list of evaluated vertebrae sorted descending by severity
        - 'patient_summary': high-level diagnosis and surgical triage summary
    """
    if not vertebrae_metrics:
        return dict(ranked_vertebrae=[], patient_summary={})

    n = len(vertebrae_metrics)
    evaluations: list[dict[str, Any]] = []

    for idx, item in enumerate(vertebrae_metrics):
        fused = fused_concept_probs_list[idx] if fused_concept_probs_list else None
        res = evaluate_aospine_decision_tree(
            item,
            fused_concept_probs=fused,
            calibration_temperature=calibration_temperature,
        )
        evaluations.append(res)

    # Smart intervertebral pairing resolution for B2/B3/C
    # Avoid duplicate B2/B3/C diagnosis on pristine adjacent vertebra
    for i in range(n):
        curr_eval = evaluations[i]
        if curr_eval['predicted_class'] in ('B2', 'B3', 'C'):
            curr_cprobs = curr_eval['concept_probs']
            curr_raw = curr_eval.get('raw_metrics') or {}
            curr_frac = float(curr_cprobs.get('p_fracture', 0.0))
            curr_rel_coll = float(curr_raw.get('relative_collapse_ratio', 1.0))
            curr_delta_pw = float(curr_raw.get('delta_posterior_mm', 0.0))
            curr_p_anom = curr_cprobs.get('p_anomaly')
            curr_body_injured = (
                curr_frac >= 0.50
                or curr_rel_coll < 0.82
                or curr_delta_pw >= 2.0
                or (curr_p_anom is not None and float(curr_p_anom) >= 0.55)
            )
            if not curr_body_injured:
                continue

            # Check neighbors
            for neighbor_idx in (i - 1, i + 1):
                if 0 <= neighbor_idx < n:
                    neigh_eval = evaluations[neighbor_idx]
                    if neigh_eval['predicted_class'] not in ('B2', 'B3', 'C'):
                        continue
                    neigh_cprobs = neigh_eval['concept_probs']
                    neigh_raw = neigh_eval.get('raw_metrics') or {}
                    neigh_frac = float(neigh_cprobs.get('p_fracture', 0.0))
                    neigh_pw = float(neigh_cprobs.get('p_pw', 0.0))
                    neigh_rel_coll = float(neigh_raw.get('relative_collapse_ratio', 1.0))
                    neigh_ha = float(neigh_raw.get('ha_hp_ratio', 1.0))
                    neigh_hm = float(neigh_raw.get('hm_hp_ratio', 1.0))
                    neigh_delta_pw = float(neigh_raw.get('delta_posterior_mm', 0.0))
                    neigh_p_anom = neigh_cprobs.get('p_anomaly')

                    neigh_body_intact = (
                        (neigh_frac < 0.25 and neigh_pw < 0.25)
                        or (
                            neigh_rel_coll >= 0.90
                            and neigh_ha >= 0.82
                            and neigh_hm >= 0.82
                            and neigh_delta_pw < 1.5
                            and (neigh_p_anom is None or float(neigh_p_anom) < 0.35)
                        )
                    )

                    # If neighbor has pristine body while current vertebra is injured:
                    if neigh_body_intact:
                        # Demote neighbor to Normal with adjacent note
                        neigh_eval['predicted_class'] = 'Normal'
                        neigh_eval['confidence'] = round(float(neigh_eval['class_probabilities'].get('Normal', 0.70)), 4)
                        neigh_eval['clinical_rationale_vi'] = (
                            f"{neigh_eval['level']} - Đốt lành tiếp giáp khe tổn thương dải căng/di lệch của {curr_eval['level']}."
                        )

    # Calculate lesion severity score across whole-spine classifiable levels (C3-L5);
    # keep anatomical references (C1, C2, S1) and truncated vertebrae excluded from lesion ranking.
    for idx, ev in enumerate(evaluations):
        cls_name = ev['predicted_class']
        lvl = str(ev.get('level', '')).upper()
        is_ref_level = (lvl in ANATOMICAL_REFERENCE_LEVELS or ev.get('ai_mode') == 'anatomical_reference')
        s_proc_ev = float((ev.get('concept_probs') or {}).get('p_process', 0.0))
        if (
            cls_name == 'A0'
            and s_proc_ev >= 0.50
            and not ev.get('is_indeterminate')
            and not is_ref_level
            and not ev.get('is_fov_truncated', False)
        ):
            ev['lesion_severity_score'] = round(0.15 * s_proc_ev, 4)
            ev['localization_score'] = round(0.20 * s_proc_ev, 4)
            continue
        if (
            cls_name in (
                'Normal',
                'A0',
                'Ngoài vùng khảo sát (Chạm biên CT)',
                'S1 (Tham chiếu)',
                'C1 (Cổ trên · Tham chiếu)',
                'C2 (Cổ trên · Tham chiếu)',
                'Chưa đặt đủ 6 mốc',
            )
            or ev.get('is_indeterminate')
            or is_ref_level
        ):
            ev['lesion_severity_score'] = 0.0
            ev['localization_score'] = 0.0
            continue
        base_w = SEVERITY_WEIGHTS.get(cls_name, 0.05)
        p_abnormal = 1.0 - ev['class_probabilities'].get('Normal', 0.0)
        conf = ev['confidence']

        # Extra weight if bone fragment retropulsed into canal
        pw_bonus = min(0.15, float(vertebrae_metrics[idx].get('delta_posterior_mm', 0.0)) / 30.0)

        # Collapse bonus to prioritize truly fractured/collapsed vertebrae over noisy uncollapsed ones
        rel_coll = float(vertebrae_metrics[idx].get('relative_collapse_ratio', 1.0))
        collapse_bonus = min(0.25, max(0.0, 0.85 - rel_coll) * 0.6)

        # Prototype anomaly bonus: boosts ranking of vertebrae flagged anomalous by Step 1 normal prototype
        p_anom = float(ev.get('concept_probs', {}).get('p_anomaly', 0.0))
        anomaly_bonus = min(0.20, max(0.0, p_anom - 0.40) * 0.4)

        score = base_w * p_abnormal * (0.50 + 0.50 * conf) + pw_bonus + collapse_bonus + anomaly_bonus
        raw_m = ev.get('raw_metrics') or {}
        ha_r = float(raw_m.get('ha_hp_ratio', 1.0))
        hm_r = float(raw_m.get('hm_hp_ratio', 1.0))
        if (
            cls_name != 'B3'
            and rel_coll >= 0.92
            and (0.85 <= ha_r <= 1.35)
            and (0.85 <= hm_r <= 1.35)
            and 'p_anomaly' in ev.get('concept_probs', {})
            and p_anom < 0.35
        ):
            score *= 0.75
        ev['lesion_severity_score'] = round(float(np.clip(score, 0.0, 1.0)), 4)

        if ev.get('is_fov_truncated', False):
            ev['localization_score'] = 0.0
            continue

        collapse_ev = float(np.clip((0.92 - rel_coll) / 0.35, 0.0, 1.0))
        wedge_ev = float(np.clip((0.85 - min(ha_r, hm_r)) / 0.30, 0.0, 1.0))
        dp_val = float(raw_m.get('delta_posterior_mm', 0.0))
        trans_val = float(raw_m.get('translation_mm', 0.0))
        is_regional_bevel_loc = (
            ev.get('ai_mode') == 'regional_2pillar'
            and ha_r >= 0.75
            and hm_r >= 1.25
            and dp_val < 1.5
            and trans_val < 2.5
        )
        asym_ev = 0.0 if is_regional_bevel_loc else (0.50 if max(ha_r, hm_r) > 1.45 else 0.0)
        body_deform_ev = max(collapse_ev, wedge_ev, asym_ev)
        pw_ev = float(np.clip(dp_val / 6.0, 0.0, 1.0)) * (
            1.0 if body_deform_ev >= 0.15 else 0.35
        )
        disloc_ev = (
            float(np.clip((trans_val - 3.5) / 4.0, 0.0, 1.0))
            if cls_name == 'C' and body_deform_ev >= 0.15
            else 0.0
        )
        cprobs = ev.get('concept_probs') or {}
        has_dl_frac = 'dl_p_fracture' in cprobs
        has_anom = 'p_anomaly' in cprobs
        if has_dl_frac and has_anom:
            visual_ev = (
                0.55 * float(cprobs['dl_p_fracture'])
                + 0.45 * float(cprobs['p_anomaly'])
            )
        elif has_anom:
            visual_ev = float(cprobs['p_anomaly'])
        elif has_dl_frac:
            visual_ev = float(cprobs['dl_p_fracture'])
        else:
            visual_ev = 0.50 * p_abnormal

        if cls_name == 'B3' and float(raw_m.get('anterior_disc_angle_deg', 0.0)) >= 25.0:
            body_deform_ev = max(body_deform_ev, 0.65)

        ao_prior = LOCALIZATION_CLASS_PRIOR.get(cls_name, 0.05)
        loc_score = (
            0.35 * visual_ev
            + 0.30 * body_deform_ev
            + 0.15 * pw_ev
            + 0.10 * disloc_ev
            + ao_prior * p_abnormal * (0.50 + 0.50 * conf)
        )
        if (
            cls_name != 'B3'
            and rel_coll >= 0.92
            and 0.85 <= ha_r <= 1.35
            and 0.85 <= hm_r <= 1.35
            and (
                (has_dl_frac and float(cprobs['dl_p_fracture']) < 0.25)
                or (has_anom and float(cprobs['p_anomaly']) < 0.40)
                or (not has_dl_frac and not has_anom)
            )
        ):
            loc_score *= 0.55
        ev['localization_score'] = round(float(np.clip(loc_score, 0.0, 1.0)), 4)

    # Sort by localization evidence, then severity, placing excluded/reference levels last.
    def _rank_sort_key(ev: dict[str, Any]):
        cls = ev.get('predicted_class', '')
        lvl = str(ev.get('level', '')).upper()
        is_excluded = (
            cls in (
                'Ngoài vùng khảo sát (Chạm biên CT)',
                'S1 (Tham chiếu)',
                'C1 (Cổ trên · Tham chiếu)',
                'C2 (Cổ trên · Tham chiếu)',
                'Chưa đặt đủ 6 mốc',
            )
            or lvl in ANATOMICAL_REFERENCE_LEVELS
            or ev.get('is_fov_truncated', False)
            or ev.get('is_indeterminate', False)
            or ev.get('ai_mode') == 'anatomical_reference'
        )
        lvl_idx = LEVELS.index(lvl) if lvl in LEVELS else 999
        p_abn_tie = 1.0 - float(ev.get('class_probabilities', {}).get('Normal', 1.0))
        p_anom_tie = float(ev.get('concept_probs', {}).get('p_anomaly', 0.0))
        return (
            1 if is_excluded else 0,
            -ev.get('localization_score', ev.get('lesion_severity_score', 0.0)),
            -ev.get('lesion_severity_score', 0.0),
            -round(p_abn_tie, 4),
            -round(p_anom_tie, 4),
            lvl_idx,
        )

    ranked = sorted(evaluations, key=_rank_sort_key)

    top1 = ranked[0]
    top2_levels = [v['level'] for v in ranked[:2]]

    patient_summary = dict(
        primary_lesion_level=top1['level'],
        primary_aospine_class=top1['predicted_class'],
        confidence=top1['confidence'],
        severity_score=top1['lesion_severity_score'],
        localization_score=top1.get('localization_score', top1['lesion_severity_score']),
        secondary_subtype=top1.get('secondary_subtype'),
        top2_levels=top2_levels,
        has_surgical_instability=bool(top1['predicted_class'] in ('C', 'B3', 'B2', 'A4')),
        modifiers=top1['modifiers'],
        is_indeterminate=top1['is_indeterminate'],
        clinical_rationale_vi=top1['clinical_rationale_vi'],
    )

    return dict(
        ranked_vertebrae=ranked,
        patient_summary=patient_summary,
    )

