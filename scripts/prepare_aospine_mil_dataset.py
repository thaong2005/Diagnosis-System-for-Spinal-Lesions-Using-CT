"""Prepare AO Spine 3-Branch (Body + Arch + Wide-Axial 140mm) Mixed Strong/Weak MIL Dataset.

Produces:
- data/processed/aospine_rois_8class/*_{body,arch,axial}.npy
- data/processed/aospine_rois_8class/manifest_mil.json
- data/processed/aospine_rois_8class/wide_axial_preview.png
- data/processed/aospine_splits_8class_mil.json

Guarantees:
- Preserves 100% of the 52 strong-supervision patient splits from data/processed/aospine_splits.json.
- Uses ONLY 'Slug' and 'Thư mục nguồn' for the 43 weak-bag cases (never reads AI suggestion columns).
- Verifies Zero Patient Leakage across Strong Train/Val, Rare Challenge, and Weak Train/Val bags.
- Does not modify models/, scripts/prepare_aospine_dataset.py, or legacy aospine_splits.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import SimpleITK as sitk

from spinal_ct.aospine_dataset import (
    DEFAULT_ARCH_PHYSICAL_FOV_MM,
    DEFAULT_PHYSICAL_FOV_MM,
    DEFAULT_WIDE_AXIAL_FOV_MM,
    extract_body_canal_roi_25d,
    extract_posterior_arch_roi_25d,
    extract_wide_axial_roi_25d,
)
from spinal_ct.ct_io import load_ct
from spinal_ct.morphometry import auto_segment_body
from spinal_ct.prototype_bank import extract_roi_prototype_features
from spinal_ct.review import same_geometry
from scripts.evaluate_aospine_baseline import discover_patient_cases, strip_accents
from scripts.prepare_aospine_dataset import LEVELS, map_aospine_to_concepts
from scripts.run_batch_diagnosis import (
    _read_series_patient_identity,
    load_ground_truth_map,
    match_ground_truth_entry,
    parse_levels,
    select_best_series,
)

STRONG_LEVELS = ['T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']
WEAK_BAG_LEVELS = ['T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']
ALLOWED_WEAK_LABELS = ('A0', 'A1', 'A2', 'C')
SEVERITY_ORDER = {'C': 6, 'B3': 5, 'B2': 4, 'A4': 3, 'A3': 2, 'A2': 1, 'A1': 1, 'A0': 0, 'Normal': 0}


def _load_case_ct_and_mask(
    c_dir: Path,
    out_dir_cand: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], str] | None:
    """Locate best matching DICOM series and vertebrae.nii.gz mask, oriented to LPS."""
    cand_dirs = [c_dir]
    if out_dir_cand is not None and out_dir_cand.is_dir():
        cand_dirs.append(out_dir_cand)

    mask_files: list[Path] = []
    for cd in cand_dirs:
        mask_files.extend(list(cd.glob('dinh_vi_cot_song/**/vertebrae.nii.gz')))
    mask_files.sort(
        key=lambda p: (1 if '1.5mm' in str(p).lower() else 0, p.stat().st_mtime, p.stat().st_size),
        reverse=True,
    )

    for mf in mask_files:
        try:
            ser = select_best_series(c_dir, mask_path=mf)
            if not ser:
                continue
            ct_img = load_ct(c_dir, ser['uid'])
            m_img = sitk.ReadImage(str(mf))
            if not same_geometry(ct_img, m_img):
                continue
            ct_lps = sitk.DICOMOrient(ct_img, 'LPS')
            m_lps = sitk.DICOMOrient(m_img, 'LPS')
            ct_arr = sitk.GetArrayFromImage(ct_lps).astype(np.float32)
            m_arr = sitk.GetArrayFromImage(m_lps)
            sp_xyz = tuple(float(v) for v in m_lps.GetSpacing())
            return ct_arr, m_arr, sp_xyz, str(ser['uid'])
        except Exception:
            continue
    return None


def _compute_body_ratios(b_m: np.ndarray) -> tuple[float, float]:
    """Estimate Ha/Hp and Hm/Hp ratios from a 2D sagittal body mask."""
    rows, cols = np.where(b_m)
    if len(rows) == 0 or len(cols) == 0:
        return 1.0, 1.0
    c_min, c_max = int(cols.min()), int(cols.max())
    col_w = max(1, c_max - c_min)
    ant_c = cols <= c_min + int(0.25 * col_w)
    post_c = cols >= c_max - int(0.25 * col_w)
    mid_c = (cols > c_min + int(0.25 * col_w)) & (cols < c_max - int(0.25 * col_w))
    full_h = float(rows.max() - rows.min() + 1)
    h_ant = float(rows[ant_c].max() - rows[ant_c].min() + 1) if ant_c.any() else full_h
    h_post = float(rows[post_c].max() - rows[post_c].min() + 1) if post_c.any() else full_h
    h_mid = float(rows[mid_c].max() - rows[mid_c].min() + 1) if mid_c.any() else full_h
    return float(h_ant / max(h_post, 1.0)), float(h_mid / max(h_post, 1.0))


def _load_weak_case_labels(csv_path: Path) -> list[dict[str, str]]:
    """Read ONLY 'Slug' and 'Thư mục nguồn' from the weak-label CSV (never AI columns)."""
    rows: list[dict[str, str]] = []
    seen_slugs: set[str] = set()
    with open(csv_path, encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh, skipinitialspace=True)
        for raw_row in reader:
            cleaned = {
                k.strip(): (v.strip() if isinstance(v, str) else '')
                for k, v in raw_row.items()
                if k is not None
            }
            raw_slug = cleaned.get('Slug', '')
            label = cleaned.get('Thư mục nguồn', '').upper()
            if not raw_slug:
                continue
            if label not in ALLOWED_WEAK_LABELS:
                raise ValueError(f"Unexpected weak label {label!r} for slug {raw_slug!r}.")
            pid = strip_accents(raw_slug)
            if pid in seen_slugs:
                raise ValueError(f"Duplicate weak patient_id detected: {pid}")
            seen_slugs.add(pid)
            rows.append({'patient_id': pid, 'patient_label': label})
    return rows


def create_weak_bag_stratified_splits(
    weak_bags: list[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stratify weak bags by patient_label across n_splits folds with zero patient leakage."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    by_label: dict[str, list[dict[str, Any]]] = {}
    for bag in weak_bags:
        lbl = str(bag['patient_label']).upper()
        by_label.setdefault(lbl, []).append(bag)

    rng = np.random.RandomState(seed)
    folds_val_ids: list[list[str]] = [[] for _ in range(n_splits)]
    fold_cursor = 0

    for lbl in sorted(by_label.keys()):
        group = sorted(by_label[lbl], key=lambda b: str(b['patient_id']))
        perm = rng.permutation(len(group))
        for idx in perm:
            folds_val_ids[fold_cursor % n_splits].append(str(group[int(idx)]['patient_id']))
            fold_cursor += 1

    bag_by_pid = {str(b['patient_id']): b for b in weak_bags}
    all_weak_pids = set(bag_by_pid.keys())

    fold_splits: list[dict[str, Any]] = []
    seen_val_union: set[str] = set()
    for fid in range(n_splits):
        val_pids = sorted(folds_val_ids[fid])
        val_set = set(val_pids)
        train_pids = sorted(all_weak_pids - val_set)

        if val_set & set(train_pids):
            raise RuntimeError(f"Weak bag patient leakage in fold {fid}!")
        if val_set & seen_val_union:
            raise RuntimeError(f"Duplicate weak bag validation assignment in fold {fid}!")
        seen_val_union |= val_set

        train_counts = dict(sorted(Counter(bag_by_pid[p]['patient_label'] for p in train_pids).items()))
        val_counts = dict(sorted(Counter(bag_by_pid[p]['patient_label'] for p in val_pids).items()))

        fold_splits.append({
            'fold_id': fid,
            'weak_train_bags': train_pids,
            'weak_val_bags': val_pids,
            'weak_train_bag_count': len(train_pids),
            'weak_val_bag_count': len(val_pids),
            'weak_train_class_counts': train_counts,
            'weak_val_class_counts': val_counts,
        })

    if seen_val_union != all_weak_pids:
        raise RuntimeError("Union of weak_val_bags does not equal all weak bags!")
    return fold_splits


def _pick_preview_samples(
    strong_samples: list[dict[str, Any]],
    weak_bags: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Select 4 anonymized preview items: Normal, A0, A2, A4 -> (title, axial_roi_path)."""
    chosen: list[tuple[str, str]] = []

    normal_cands = [s for s in strong_samples if s['aospine_class'] == 'Normal' and s['level'] == 'L1']
    if not normal_cands:
        normal_cands = [s for s in strong_samples if s['aospine_class'] == 'Normal']
    if normal_cands:
        s = normal_cands[0]
        chosen.append((f"Normal — {s['level']}", s['axial_roi_path']))

    for w_lbl in ('A0', 'A2'):
        lbl_bags = [b for b in weak_bags if b['patient_label'] == w_lbl and b['instances']]
        if not lbl_bags:
            continue
        bag = sorted(lbl_bags, key=lambda b: b['patient_id'])[0]
        insts = bag['instances']
        pref = [it for it in insts if it['level'] == ('L1' if w_lbl == 'A0' else 'L2')]
        if not pref:
            pref = [it for it in insts if it['level'] == 'L1']
        it = pref[0] if pref else insts[len(insts) // 2]
        chosen.append((f"{w_lbl} (Weak Bag) — {it['level']}", it['axial_roi_path']))

    a4_cands = [s for s in strong_samples if s['aospine_class'] == 'A4' and s['level'] == 'L1']
    if not a4_cands:
        a4_cands = [s for s in strong_samples if s['aospine_class'] == 'A4']
    if a4_cands:
        s = a4_cands[0]
        chosen.append((f"A4 — {s['level']}", s['axial_roi_path']))

    return chosen


def generate_wide_axial_preview(
    strong_samples: list[dict[str, Any]],
    weak_bags: list[dict[str, Any]],
    output_image_path: Path,
    *,
    axial_fov_mm: float = DEFAULT_WIDE_AXIAL_FOV_MM,
) -> None:
    """Export anonymized 4x5 visual verification grid for Wide-Axial 140mm ROIs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    chosen = _pick_preview_samples(strong_samples, weak_bags)
    if not chosen:
        return

    n_rows = len(chosen)
    col_titles = ['Ch 0: Upper 1/4', 'Ch 1: Mid 1/2', 'Ch 2: Lower 3/4', 'Ch 3: Axial MIP', 'Ch 4: Mask / MIP']
    fig, axes = plt.subplots(n_rows, 5, figsize=(15.0, 3.1 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)

    bar_len_px = 20.0 / (axial_fov_mm / 128.0)

    for r_idx, (title, roi_path_str) in enumerate(chosen):
        roi = np.load(roi_path_str)  # (5, 128, 128)
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.imshow(roi[c_idx], cmap='gray', origin='upper', vmin=0.0, vmax=1.0)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight='bold')
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=10, fontweight='bold')
                ax.plot([8, 8 + bar_len_px], [118, 118], color='yellow', linewidth=2.2)
                ax.text(8, 113, '20 mm', color='yellow', fontsize=7.5, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])

        ax_ov = axes[r_idx, 4]
        ax_ov.imshow(roi[3], cmap='gray', origin='upper', vmin=0.0, vmax=1.0)
        overlay = np.zeros((roi.shape[1], roi.shape[2], 4), dtype=np.float32)
        overlay[roi[4] >= 0.5] = [0.0, 1.0, 0.3, 0.35]
        ax_ov.imshow(overlay, origin='upper')
        if r_idx == 0:
            ax_ov.set_title(col_titles[4], fontsize=10, fontweight='bold')
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])

    fig.suptitle(
        f'Wide-Axial 2.5D ROI Preview (FOV = {axial_fov_mm:.0f} mm, {axial_fov_mm/128.0:.3f} mm/px — Anonymized)',
        fontsize=12,
        fontweight='bold',
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_image_path), bbox_inches='tight')
    plt.close(fig)
    print(f"Wide-Axial preview exported to {output_image_path}")


def _extract_single_level_rois(
    ct_3d_arr: np.ndarray,
    matched_mask_arr: np.ndarray,
    sp_xyz: tuple[float, float, float],
    mid_x: int,
    lvl: str,
    sample_id: str,
    out_dir: Path,
    *,
    fov_mm: float,
    arch_fov_mm: float,
    axial_fov_mm: float,
    target_size: tuple[int, int],
) -> dict[str, Any] | None:
    """Extract and save body/arch/wide-axial ROIs for one vertebra level."""
    if lvl not in LEVELS:
        return None
    lvl_idx = LEVELS.index(lvl) + 1
    v_3d = matched_mask_arr == lvl_idx
    if not v_3d.any() or int(v_3d.sum()) < 30:
        return None

    v_m_slice = matched_mask_arr[:, :, mid_x] == lvl_idx
    if int(v_m_slice.sum()) >= 25:
        mid_x_lvl = mid_x
        v_m = v_m_slice
    else:
        _, _, v_x = np.where(v_3d)
        mid_x_lvl = int(np.median(v_x))
        v_m = matched_mask_arr[:, :, mid_x_lvl] == lvl_idx

    if not v_m.any() or int(v_m.sum()) < 25:
        return None

    spacing_2d = (float(sp_xyz[1]), float(sp_xyz[2]))
    ct_2d_lvl = ct_3d_arr[:, :, mid_x_lvl].astype(np.float32)
    det = auto_segment_body(ct_2d_lvl, np.ones_like(v_m, bool), v_m, spacing_2d, return_details=True)
    b_m = det['body_mask']
    arch_m = det.get('posterior_arch_mask')
    if arch_m is None or not arch_m.any():
        arch_m = np.zeros_like(b_m)

    body_roi = extract_body_canal_roi_25d(
        ct_3d_arr, b_m, sp_xyz, slice_x_index=mid_x_lvl, fov_mm=fov_mm, target_size=target_size
    )
    arch_roi = extract_posterior_arch_roi_25d(
        ct_3d_arr, arch_m, sp_xyz, body_mask=b_m, slice_x_index=mid_x_lvl, fov_mm=arch_fov_mm, target_size=target_size
    )
    axial_roi = extract_wide_axial_roi_25d(
        ct_3d_arr,
        b_m,
        sp_xyz,
        whole_vert_mask_3d=v_3d,
        slice_x_index=mid_x_lvl,
        fov_mm=axial_fov_mm,
        target_size=target_size,
    )

    body_file = out_dir / f"{sample_id}_body.npy"
    arch_file = out_dir / f"{sample_id}_arch.npy"
    axial_file = out_dir / f"{sample_id}_axial.npy"

    np.save(str(body_file), body_roi.astype(np.float32))
    np.save(str(arch_file), arch_roi.astype(np.float32))
    np.save(str(axial_file), axial_roi.astype(np.float32))

    ha_hp, hm_hp = _compute_body_ratios(b_m)
    proto_feats = extract_roi_prototype_features(body_roi, arch_roi).tolist()

    return {
        'ha_hp_ratio': float(round(ha_hp, 3)),
        'hm_hp_ratio': float(round(hm_hp, 3)),
        'prototype_features': proto_feats,
        'body_roi_path': body_file.as_posix(),
        'arch_roi_path': arch_file.as_posix(),
        'axial_roi_path': axial_file.as_posix(),
    }


def _primary_patient_class_from_samples(samples: list[dict[str, Any]]) -> dict[str, str]:
    """Map each strong patient_id to its highest-severity AO Spine class."""
    by_pid: dict[str, list[str]] = {}
    for s in samples:
        by_pid.setdefault(str(s['patient_id']), []).append(str(s['aospine_class']))
    return {
        pid: max(clss, key=lambda c: SEVERITY_ORDER.get(c, 0))
        for pid, clss in by_pid.items()
    }


def prepare_mil_dataset(
    *,
    data_dir: Path = Path('data/raw'),
    output_root: Path = Path('data/output'),
    strong_gt_csv: Path = Path('data/raw/data ngay 27.09.2026.csv'),
    weak_labels_csv: Path = Path('data/raw/new_cases_labeling_sheet.csv'),
    base_splits_path: Path = Path('data/processed/aospine_splits.json'),
    output_rois_dir: Path = Path('data/processed/aospine_rois_8class'),
    output_splits_path: Path = Path('data/processed/aospine_splits_8class_mil.json'),
    fov_mm: float = DEFAULT_PHYSICAL_FOV_MM,
    arch_fov_mm: float = DEFAULT_ARCH_PHYSICAL_FOV_MM,
    axial_fov_mm: float = DEFAULT_WIDE_AXIAL_FOV_MM,
    target_size: tuple[int, int] = (128, 128),
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build 3-branch MIL manifest and 5-fold splits (52 strong + 43 weak bags)."""
    output_rois_dir.mkdir(parents=True, exist_ok=True)

    base_splits = json.loads(base_splits_path.read_text(encoding='utf-8'))
    strong_pids: set[str] = set(base_splits.get('rare_class_challenge_set', []))
    for fold in base_splits['folds']:
        strong_pids |= set(fold['train_patient_ids']) | set(fold['val_patient_ids'])

    if len(strong_pids) != 52:
        raise RuntimeError(f"Expected 52 strong patients in {base_splits_path}, found {len(strong_pids)}.")

    gt_map = load_ground_truth_map(strong_gt_csv)
    weak_rows = _load_weak_case_labels(weak_labels_csv)
    weak_pids = {r['patient_id'] for r in weak_rows}
    if len(weak_rows) != 43:
        raise RuntimeError(f"Expected 43 weak cases in {weak_labels_csv}, found {len(weak_rows)}.")

    overlap = strong_pids & weak_pids
    if overlap:
        raise RuntimeError(f"Patient overlap detected between strong and weak cohorts: {sorted(overlap)}")

    case_dirs = discover_patient_cases(data_dir)
    case_by_slug = {strip_accents(c.name): c for c in case_dirs}
    out_by_slug = (
        {strip_accents(d.name): d for d in output_root.iterdir() if d.is_dir() and not d.name.startswith('aospine_')}
        if output_root.is_dir()
        else {}
    )

    # --- 1. Strong supervision cohort (52 patients, T10-L5) ---
    strong_samples: list[dict[str, Any]] = []
    strong_class_counts: dict[str, int] = {}
    strong_level_counts: dict[str, int] = {}
    matched_strong = 0

    print(
        f"[Strong] Extracting 3-branch ROIs for {len(strong_pids)} patients "
        f"(Body {fov_mm:.0f}mm, Arch {arch_fov_mm:.0f}mm, Axial {axial_fov_mm:.0f}mm)..."
    )
    for pid in sorted(strong_pids):
        c_dir = case_by_slug.get(pid)
        if c_dir is None:
            raise FileNotFoundError(f"Raw folder not found for strong patient: {pid}")
        loaded = _load_case_ct_and_mask(c_dir, out_by_slug.get(pid))
        if loaded is None:
            raise RuntimeError(f"Could not match 3D CT and vertebrae.nii.gz for strong patient: {pid}")
        ct_3d_arr, matched_mask_arr, sp_xyz, series_uid = loaded
        dicom_pid, _ = _read_series_patient_identity(c_dir, series_uid)
        gt_item = match_ground_truth_entry(pid, gt_map, dicom_patient_id=dicom_pid, allow_fuzzy=True)
        if not gt_item:
            raise RuntimeError(f"Missing CSV ground truth match for strong patient: {pid}")

        true_lvl = gt_item.get('true_level', '')
        true_cls = gt_item.get('true_class', '')
        if not true_lvl or not true_cls:
            raise RuntimeError(f"Incomplete CSV ground truth for strong patient: {pid}")
        parsed_true_levels = gt_item.get('true_levels') or parse_levels(true_lvl)

        tl_indices = [LEVELS.index(l) + 1 for l in STRONG_LEVELS if l in LEVELS]
        tl_voxels = np.isin(matched_mask_arr, tl_indices)
        mid_x = int(np.median(np.where(tl_voxels)[2])) if tl_voxels.any() else matched_mask_arr.shape[2] // 2

        matched_strong += 1
        for lvl in STRONG_LEVELS:
            sample_id = f"{pid}_{lvl}"
            is_injured = (lvl in parsed_true_levels) or (lvl == true_lvl)
            assigned_cls = true_cls if is_injured else 'Normal'
            extracted = _extract_single_level_rois(
                ct_3d_arr,
                matched_mask_arr,
                sp_xyz,
                mid_x,
                lvl,
                sample_id,
                output_rois_dir,
                fov_mm=fov_mm,
                arch_fov_mm=arch_fov_mm,
                axial_fov_mm=axial_fov_mm,
                target_size=target_size,
            )
            if extracted is None:
                continue

            concept_info = map_aospine_to_concepts(assigned_cls)
            strong_samples.append({
                'sample_id': sample_id,
                'patient_id': pid,
                'supervision': 'strong',
                'level': lvl,
                'aospine_class': assigned_cls,
                'is_fractured': int(concept_info['is_fractured']),
                'y_concepts': concept_info['y_concepts'],
                'concept_mask': concept_info['concept_mask'],
                'ha_hp_ratio': extracted['ha_hp_ratio'],
                'hm_hp_ratio': extracted['hm_hp_ratio'],
                'prototype_features': extracted['prototype_features'],
                'q_seg': 0.92,
                'fov_mm': float(fov_mm),
                'arch_fov_mm': float(arch_fov_mm),
                'axial_fov_mm': float(axial_fov_mm),
                'pixel_spacing_mm': [round(fov_mm / target_size[0], 4), round(fov_mm / target_size[1], 4)],
                'axial_pixel_spacing_mm': [round(axial_fov_mm / target_size[0], 4), round(axial_fov_mm / target_size[1], 4)],
                'body_roi_path': extracted['body_roi_path'],
                'arch_roi_path': extracted['arch_roi_path'],
                'axial_roi_path': extracted['axial_roi_path'],
            })
            strong_class_counts[assigned_cls] = strong_class_counts.get(assigned_cls, 0) + 1
            strong_level_counts[lvl] = strong_level_counts.get(lvl, 0) + 1

    if matched_strong != 52:
        raise RuntimeError(f"Expected 52 matched strong patients, got {matched_strong}.")

    strong_sid_set = {s['sample_id'] for s in strong_samples}
    for fold in base_splits['folds']:
        missing_tr = sorted(set(fold['train_sample_ids']) - strong_sid_set)
        missing_va = sorted(set(fold['val_sample_ids']) - strong_sid_set)
        if missing_tr or missing_va:
            raise RuntimeError(
                f"Missing base_splits sample_ids in fold {fold['fold_id']}: "
                f"train_missing={missing_tr[:5]}, val_missing={missing_va[:5]}"
            )

    # --- 2. Weak MIL bag cohort (43 patients, T6-L5) ---
    weak_bags: list[dict[str, Any]] = []
    weak_class_counts: dict[str, int] = {}
    weak_level_counts: dict[str, int] = {}
    weak_total_instances = 0

    print(
        f"[Weak MIL] Extracting 3-branch T6-L5 bags for {len(weak_rows)} patients "
        f"(using ONLY 'Thư mục nguồn' patient label)..."
    )
    for row in weak_rows:
        pid = row['patient_id']
        patient_label = row['patient_label']
        c_dir = case_by_slug.get(pid)
        if c_dir is None:
            raise FileNotFoundError(f"Raw folder not found for weak patient: {pid}")
        loaded = _load_case_ct_and_mask(c_dir, out_by_slug.get(pid))
        if loaded is None:
            raise RuntimeError(f"Could not match 3D CT and vertebrae.nii.gz for weak patient: {pid}")
        ct_3d_arr, matched_mask_arr, sp_xyz, _ = loaded

        bag_indices = [LEVELS.index(l) + 1 for l in WEAK_BAG_LEVELS if l in LEVELS]
        bag_voxels = np.isin(matched_mask_arr, bag_indices)
        mid_x = int(np.median(np.where(bag_voxels)[2])) if bag_voxels.any() else matched_mask_arr.shape[2] // 2

        instances: list[dict[str, Any]] = []
        for lvl in WEAK_BAG_LEVELS:
            sample_id = f"{pid}_{lvl}"
            extracted = _extract_single_level_rois(
                ct_3d_arr,
                matched_mask_arr,
                sp_xyz,
                mid_x,
                lvl,
                sample_id,
                output_rois_dir,
                fov_mm=fov_mm,
                arch_fov_mm=arch_fov_mm,
                axial_fov_mm=axial_fov_mm,
                target_size=target_size,
            )
            if extracted is None:
                continue
            instances.append({
                'sample_id': sample_id,
                'patient_id': pid,
                'level': lvl,
                'ha_hp_ratio': extracted['ha_hp_ratio'],
                'hm_hp_ratio': extracted['hm_hp_ratio'],
                'body_roi_path': extracted['body_roi_path'],
                'arch_roi_path': extracted['arch_roi_path'],
                'axial_roi_path': extracted['axial_roi_path'],
            })
            weak_level_counts[lvl] = weak_level_counts.get(lvl, 0) + 1

        if not instances:
            raise RuntimeError(f"No valid T6-L5 instances extracted for weak bag: {pid}")

        weak_bags.append({
            'bag_id': pid,
            'patient_id': pid,
            'supervision': 'weak_bag',
            'patient_label': patient_label,
            'num_instances': len(instances),
            'levels': [it['level'] for it in instances],
            'instances': instances,
        })
        weak_class_counts[patient_label] = weak_class_counts.get(patient_label, 0) + 1
        weak_total_instances += len(instances)

    # --- 3. Stratified 5-Fold Weak Bag Splits merged with exact Strong Splits ---
    weak_fold_splits = create_weak_bag_stratified_splits(
        weak_bags,
        n_splits=int(base_splits['n_splits']),
        seed=seed,
    )
    strong_primary_cls = _primary_patient_class_from_samples(strong_samples)
    weak_label_by_pid = {b['patient_id']: b['patient_label'] for b in weak_bags}
    rare_challenge = list(base_splits.get('rare_class_challenge_set', []))
    rare_set = set(rare_challenge)

    merged_folds: list[dict[str, Any]] = []
    for base_fold, w_fold in zip(base_splits['folds'], weak_fold_splits):
        fid = int(base_fold['fold_id'])
        s_tr = set(base_fold['train_patient_ids'])
        s_va = set(base_fold['val_patient_ids'])
        w_tr = set(w_fold['weak_train_bags'])
        w_va = set(w_fold['weak_val_bags'])

        if s_tr & s_va:
            raise RuntimeError(f"Strong train/val leakage in fold {fid}!")
        if s_tr & rare_set:
            raise RuntimeError(f"Rare challenge leakage into strong train in fold {fid}!")
        if w_tr & w_va:
            raise RuntimeError(f"Weak train/val leakage in fold {fid}!")
        if (s_tr | s_va | rare_set) & (w_tr | w_va):
            raise RuntimeError(f"Strong/weak patient overlap in fold {fid}!")

        s_tr_pat_cls = Counter(strong_primary_cls[p] for p in s_tr if p in strong_primary_cls)
        s_va_pat_cls = Counter(strong_primary_cls[p] for p in s_va if p in strong_primary_cls)
        w_tr_pat_cls = Counter(weak_label_by_pid[p] for p in w_tr)
        w_va_pat_cls = Counter(weak_label_by_pid[p] for p in w_va)

        comb_tr = dict(sorted((s_tr_pat_cls + w_tr_pat_cls).items()))
        comb_va = dict(sorted((s_va_pat_cls + w_va_pat_cls).items()))

        merged_fold = dict(base_fold)
        merged_fold.update({
            'weak_train_bags': w_fold['weak_train_bags'],
            'weak_val_bags': w_fold['weak_val_bags'],
            'weak_train_bag_count': w_fold['weak_train_bag_count'],
            'weak_val_bag_count': w_fold['weak_val_bag_count'],
            'weak_train_class_counts': w_fold['weak_train_class_counts'],
            'weak_val_class_counts': w_fold['weak_val_class_counts'],
            'strong_train_patient_class_counts': dict(sorted(s_tr_pat_cls.items())),
            'strong_val_patient_class_counts': dict(sorted(s_va_pat_cls.items())),
            'combined_train_patient_class_counts': comb_tr,
            'combined_val_patient_class_counts': comb_va,
        })
        merged_folds.append(merged_fold)

    manifest = {
        'schema_version': 1,
        'supervision_types': ['strong', 'weak_bag'],
        'fov_mm': float(fov_mm),
        'arch_fov_mm': float(arch_fov_mm),
        'axial_fov_mm': float(axial_fov_mm),
        'target_size': list(target_size),
        'pixel_spacing_mm': [round(fov_mm / target_size[0], 4), round(fov_mm / target_size[1], 4)],
        'axial_pixel_spacing_mm': [round(axial_fov_mm / target_size[0], 4), round(axial_fov_mm / target_size[1], 4)],
        'strong_levels': STRONG_LEVELS,
        'weak_bag_levels': WEAK_BAG_LEVELS,
        'total_strong_patients': matched_strong,
        'total_strong_samples': len(strong_samples),
        'strong_class_distribution': dict(sorted(strong_class_counts.items())),
        'strong_level_distribution': dict(sorted(strong_level_counts.items())),
        'total_weak_bags': len(weak_bags),
        'total_weak_instances': weak_total_instances,
        'weak_class_distribution': dict(sorted(weak_class_counts.items())),
        'weak_level_distribution': dict(sorted(weak_level_counts.items())),
        'ai_columns_used': False,
        'samples': strong_samples,
        'weak_bags': weak_bags,
    }

    splits_out = {
        'schema_version': 2,
        'n_splits': int(base_splits['n_splits']),
        'random_seed': seed,
        'base_splits_source': base_splits_path.as_posix(),
        'total_patients': int(base_splits['total_patients']),
        'total_samples': int(base_splits['total_samples']),
        'total_weak_bags': len(weak_bags),
        'total_combined_patients': int(base_splits['total_patients']) + len(weak_bags),
        'zero_leakage_verified': True,
        'rare_class_challenge_set': rare_challenge,
        'rare_class_challenge_patients': rare_challenge,
        'weak_class_distribution': dict(sorted(weak_class_counts.items())),
        'folds': merged_folds,
    }

    manifest_file = output_rois_dir / 'manifest_mil.json'
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    output_splits_path.parent.mkdir(parents=True, exist_ok=True)
    output_splits_path.write_text(json.dumps(splits_out, ensure_ascii=False, indent=2), encoding='utf-8')

    preview_path = output_rois_dir / 'wide_axial_preview.png'
    generate_wide_axial_preview(strong_samples, weak_bags, preview_path, axial_fov_mm=axial_fov_mm)

    print(f"Saved manifest: {manifest_file}")
    print(f"Saved splits:   {output_splits_path}")
    print(
        f"Strong: {matched_strong} patients / {len(strong_samples)} samples | "
        f"Classes: {dict(sorted(strong_class_counts.items()))}"
    )
    print(
        f"Weak:   {len(weak_bags)} bags / {weak_total_instances} instances | "
        f"Classes: {dict(sorted(weak_class_counts.items()))}"
    )
    print(f"zero_leakage_verified = {splits_out['zero_leakage_verified']}")
    return manifest, splits_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 3-branch MIL 8-class AO Spine dataset.")
    parser.add_argument('--output-rois', type=Path, default=Path('data/processed/aospine_rois_8class'))
    parser.add_argument('--output-splits', type=Path, default=Path('data/processed/aospine_splits_8class_mil.json'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    prepare_mil_dataset(
        output_rois_dir=args.output_rois,
        output_splits_path=args.output_splits,
        seed=args.seed,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
