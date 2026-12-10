"""Interactive 2D/3D vertebral body measurement and AO Spine review backend (Stage C)."""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
import zipfile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import SimpleITK as sitk

from spinal_ct.area_monte_carlo import estimate_area, validate_sampling
from spinal_ct.blob_analysis import analyze_blob, normalize_region
from spinal_ct.blob_detection import detect_blobs
from spinal_ct.body_region import (
    BodyPlane,
    binary_mask,
    plane_parameters,
    propose_plane,
    sample_parasagittal_slices,
    sample_plane,
)
from spinal_ct.localization import (
    AOSPINE_CLASSIFIABLE_LEVELS,
    AOSPINE_TARGET_LEVELS,
    LEVELS,
    get_region_biomech_config,
)
from spinal_ct.morphometry import (
    BodySession,
    SpineSession,
    mask_digest,
    measure_heights,
    save_session,
)
from spinal_ct.morphometry_render import draw_normalized
from spinal_ct.review import ct_fingerprint
from web.backend.pipeline import (
    _export_web_patient_report,
    _write_json_atomic,
    ensure_localization_scores,
    normalize_aospine_class,
)

_MAX_CACHED_JOBS = 2
_UNSET = object()


@dataclass
class _CachedSpineState:
    job_dir: Path
    ct_img: sitk.Image
    lbl_img: sitk.Image
    fingerprint: str
    spine: SpineSession
    lock: threading.RLock = field(default_factory=threading.RLock)


_SPINE_CACHE_LOCK = threading.Lock()
_SPINE_CACHE: OrderedDict[str, _CachedSpineState] = OrderedDict()


def clear_body_session_cache(job_id: str | None = None) -> None:
    """Evict one or all cached SpineSession entries from memory (used by TTL cleanup & tests)."""
    with _SPINE_CACHE_LOCK:
        if job_id is None:
            _SPINE_CACHE.clear()
        else:
            _SPINE_CACHE.pop(str(job_id), None)


def evict_stale_body_sessions() -> int:
    """Evict cached SpineSession entries whose job volume files were deleted from disk."""
    with _SPINE_CACHE_LOCK:
        stale_keys = [
            key
            for key, entry in _SPINE_CACHE.items()
            if not (entry.job_dir / 'ct_hu.npy').is_file()
        ]
        for key in stale_keys:
            _SPINE_CACHE.pop(key, None)
        return len(stale_keys)


def validate_vertebra_level(level: str) -> str:
    """Validate and return canonical vertebral level string (C1..S1)."""
    clean = str(level or '').strip().upper()
    if clean not in LEVELS:
        raise ValueError(f'Mức đốt sống không hợp lệ: {level!r}.')
    return clean


def _load_job_lps_volumes(job_dir: Path) -> tuple[sitk.Image, sitk.Image, str]:
    """Reconstruct CT + localization label SimpleITK images sharing identical LPS geometry."""
    job_dir = Path(job_dir)
    ct_file = job_dir / 'ct_hu.npy'
    lbl_file = job_dir / 'display_labels.npy'
    meta_file = job_dir / 'ct_meta.json'
    if not ct_file.is_file() or not lbl_file.is_file() or not meta_file.is_file():
        raise FileNotFoundError('Dữ liệu volume 3D LPS của phiên này chưa sẵn sàng.')

    ct_meta = json.loads(meta_file.read_text(encoding='utf-8'))
    ct_arr = np.load(ct_file, allow_pickle=False).astype(np.float32)
    lbl_arr = np.load(lbl_file, allow_pickle=False).astype(np.uint8)
    if ct_arr.shape != lbl_arr.shape:
        raise ValueError('Kích thước ct_hu.npy và display_labels.npy không khớp.')

    ct_img = sitk.GetImageFromArray(ct_arr)
    ct_img.SetOrigin([float(v) for v in ct_meta['origin_lps_mm']])
    ct_img.SetSpacing([float(v) for v in ct_meta['spacing_xyz_mm']])
    ct_img.SetDirection([float(v) for v in ct_meta['direction_lps']])

    lbl_img = sitk.GetImageFromArray(lbl_arr)
    lbl_img.CopyInformation(ct_img)

    fp = ct_fingerprint(ct_img)
    return ct_img, lbl_img, fp


def _session_storage_dir(job_dir: Path) -> Path:
    return Path(job_dir) / 'body_sessions'


def _save_body_session_state(job_dir: Path, sess: BodySession) -> None:
    """Persist per-vertebra plane, mask, landmarks, age group, and review status atomically."""
    base_dir = _session_storage_dir(job_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    mask_path = base_dir / f'{sess.level}_mask.npy'
    tmp_mask = base_dir / f'{sess.level}_mask.tmp.npy'
    np.save(tmp_mask, sess.mask.astype(np.uint8), allow_pickle=False)
    tmp_mask.replace(mask_path)

    doc = {
        'level': sess.level,
        'input_fingerprint': sess.input_fingerprint,
        'source_kind': sess.source_kind,
        'plane': sess.plane.to_dict(),
        'age_group': sess.age_group,
        'landmarks_xy_mm': sess.landmarks,
        'mask_sha256': mask_digest(sess.mask),
        'reviewed': bool(sess.reviewed),
        'auto_provenance': sess.auto_provenance,
        'sampling_config': sess.sampling_config,
        'doctor_confirmed_class': getattr(sess, 'doctor_confirmed_class', None),
        'candidates': sess.candidates,
    }
    _write_json_atomic(base_dir / f'{sess.level}.json', doc)


def _try_restore_body_session(
    job_dir: Path,
    level: str,
    ct_img: sitk.Image,
    lbl_img: sitk.Image,
    fp: str,
) -> BodySession | None:
    """Load previously saved BodySession for a vertebra level if geometry matches."""
    base_dir = _session_storage_dir(job_dir)
    json_file = base_dir / f'{level}.json'
    mask_file = base_dir / f'{level}_mask.npy'
    if not json_file.is_file() or not mask_file.is_file():
        return None
    try:
        doc = json.loads(json_file.read_text(encoding='utf-8'))
        if doc.get('level') != level or doc.get('input_fingerprint') != fp:
            return None
        lbl_id = LEVELS.index(level) + 1
        plane = BodyPlane(**doc['plane'])
        ct_slice, valid_s, hint = sample_plane(ct_img, plane, lbl_img, lbl_id)
        para = sample_parasagittal_slices(ct_img, plane)
        mask = binary_mask(np.load(mask_file, allow_pickle=False))
        if mask_digest(mask) != doc.get('mask_sha256'):
            return None
        mask = mask & valid_s
        sess = BodySession(
            fp,
            level,
            doc.get('source_kind', 'Baseline'),
            plane,
            ct_slice,
            valid_s,
            hint,
            mask=mask,
            age_group=doc.get('age_group', 'adult'),
            parasagittal_slices=para,
            source_ct=ct_img,
        )
        raw_lm = doc.get('landmarks_xy_mm') or []
        if raw_lm:
            sess.set_landmarks(raw_lm, recompute_classification=False)
        sess.auto_provenance = doc.get('auto_provenance')
        sess.doctor_confirmed_class = normalize_aospine_class(doc.get('doctor_confirmed_class'))
        if doc.get('sampling_config'):
            sess.sampling_config = validate_sampling(**doc['sampling_config'])
        if doc.get('candidates'):
            sess.set_candidates(doc['candidates'])
        if doc.get('reviewed') is True:
            try:
                sess.approve()
            except ValueError:
                sess.invalidate()
        return sess
    except Exception:
        return None


def _build_fresh_body_session(
    level: str,
    ct_img: sitk.Image,
    lbl_img: sitk.Image,
    fp: str,
    *,
    offset_mm: float = 0.0,
    yaw_deg: float = 0.0,
    tilt_deg: float = 0.0,
) -> BodySession:
    lbl_id = LEVELS.index(level) + 1
    plane = propose_plane(
        ct_img,
        lbl_img,
        lbl_id,
        offset_mm=offset_mm,
        yaw_deg=yaw_deg,
        tilt_deg=tilt_deg,
    )
    ct_slice, valid_s, hint = sample_plane(ct_img, plane, lbl_img, lbl_id)
    para = sample_parasagittal_slices(ct_img, plane)
    sess = BodySession(
        fp,
        level,
        'Baseline',
        plane,
        ct_slice,
        valid_s,
        hint,
        age_group='adult',
        parasagittal_slices=para,
        source_ct=ct_img,
    )
    if hint.any():
        try:
            sess.auto_populate(approve=False, recompute_classification=False)
        except Exception:
            pass
    return sess


def _init_spine_state(
    job_dir: Path,
    *,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> _CachedSpineState:
    ct_img, lbl_img, fp = _load_job_lps_volumes(job_dir)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.SetComputePerimeter(False)
    stats.Execute(lbl_img)

    diag_file = job_dir / 'diagnosis_result.json'
    patient_id = f'Ca CT #{job_dir.name[:8]}'
    if diag_file.is_file():
        try:
            patient_id = str(json.loads(diag_file.read_text(encoding='utf-8')).get('patient_id') or patient_id)
        except Exception:
            pass

    spine = SpineSession(patient_id=patient_id)
    for lvl in LEVELS:
        lbl_id = LEVELS.index(lvl) + 1
        if not stats.HasLabel(lbl_id) or stats.GetNumberOfPixels(lbl_id) < 30:
            continue
        sess = _try_restore_body_session(job_dir, lvl, ct_img, lbl_img, fp)
        if sess is None:
            try:
                sess = _build_fresh_body_session(lvl, ct_img, lbl_img, fp)
            except Exception:
                continue
        spine.add_session(sess)

    if not spine.sessions:
        raise ValueError('Không tìm thấy đốt sống hợp lệ nào trong mask của phiên này.')

    spine.recompute_aospine_classification(
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    return _CachedSpineState(
        job_dir=job_dir.resolve(),
        ct_img=ct_img,
        lbl_img=lbl_img,
        fingerprint=fp,
        spine=spine,
    )


def _get_spine_state(
    job_dir: Path,
    *,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> _CachedSpineState:
    job_dir = Path(job_dir).resolve()
    key = job_dir.name
    with _SPINE_CACHE_LOCK:
        cached = _SPINE_CACHE.get(key)
        if cached is not None and cached.job_dir == job_dir and (job_dir / 'ct_hu.npy').is_file():
            _SPINE_CACHE.move_to_end(key)
            return cached
        _SPINE_CACHE.pop(key, None)

    # Initialize outside global cache lock so other jobs are never blocked
    new_state = _init_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with _SPINE_CACHE_LOCK:
        existing = _SPINE_CACHE.get(key)
        if existing is not None and existing.job_dir == job_dir:
            _SPINE_CACHE.move_to_end(key)
            return existing
        _SPINE_CACHE[key] = new_state
        while len(_SPINE_CACHE) > _MAX_CACHED_JOBS:
            _SPINE_CACHE.popitem(last=False)
        return new_state


def _require_level_session(state: _CachedSpineState, level: str) -> BodySession:
    lvl = validate_vertebra_level(level)
    sess = state.spine.sessions.get(lvl)
    if sess is None:
        raise KeyError(f'Đốt sống {lvl} không có trong phân đoạn của phiên này.')
    return sess


def _sync_diagnosis_result_file(job_dir: Path, state: _CachedSpineState) -> dict[str, Any]:
    """Update diagnosis_result.json and patient_report.html from current SpineSession."""
    diag_file = job_dir / 'diagnosis_result.json'
    if not diag_file.is_file():
        return {}
    payload = json.loads(diag_file.read_text(encoding='utf-8'))

    ranked = list(state.spine.ranked_vertebrae or [])

    # Preserve per-vertebra doctor overrides cleanly for UI visibility
    for entry in ranked:
        lvl = entry.get('level')
        sess = state.spine.sessions.get(lvl)
        if sess is not None and getattr(sess, 'doctor_confirmed_class', None):
            entry['doctor_confirmed_class'] = sess.doctor_confirmed_class

    summary = dict(state.spine.patient_summary or {})
    if ranked:
        top1 = ranked[0]
        top2 = [v['level'] for v in ranked[:2]]
        payload['top1_level'] = top1.get('level', payload.get('top1_level'))
        payload['top1_class'] = top1.get('predicted_class', payload.get('top1_class'))
        payload['top1_confidence'] = float(top1.get('confidence', payload.get('top1_confidence', 0.0)))
        payload['top2_levels'] = top2
        payload['patient_summary'] = summary
        payload['ranked_vertebrae'] = ranked

    ensure_localization_scores(payload)
    _write_json_atomic(diag_file, payload)
    _export_web_patient_report(payload, job_dir)
    return payload


def _encode_array_b64(arr: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode('ascii')


def _safe_retropulsion_json(sess: BodySession) -> dict[str, Any]:
    sess._ensure_posterior_arch()
    sess._ensure_retropulsion()
    ret = sess.retropulsion or {}
    return {
        'delta_posterior_mm': float(ret.get('delta_posterior_mm', 0.0)),
        'canal_encroachment_ratio': float(ret.get('canal_encroachment_ratio', 0.0)),
        'canal_line_points': [
            [float(p[0]), float(p[1])] for p in (ret.get('canal_line_points') or [])
        ],
        'reference_mode': str(ret.get('reference_mode', 'none')),
        'max_retropulsion_point_xy_mm': (
            [float(ret['max_retropulsion_point_xy_mm'][0]), float(ret['max_retropulsion_point_xy_mm'][1])]
            if ret.get('max_retropulsion_point_xy_mm') is not None
            else None
        ),
        'retropulsed_pixel_count': int(ret.get('retropulsed_pixel_count', 0)),
    }


def _safe_heights_and_features(sess: BodySession) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    heights: dict[str, Any] | None = None
    heights_error: str | None = None
    if len(sess.landmarks) == 6:
        try:
            heights = measure_heights(sess.landmarks, sess.plane)
        except ValueError as exc:
            heights_error = str(exc)

    features: dict[str, Any] | None = None
    if sess.mask is not None and sess.mask.any():
        try:
            features = analyze_blob(
                sess.mask,
                sess.plane.spacing_xy_mm,
                landmarks_xy_mm=sess.landmarks if len(sess.landmarks) == 6 else None,
            )
        except ValueError:
            features = None
    return heights, heights_error, features


def _serialize_session_payload(state: _CachedSpineState, sess: BodySession) -> dict[str, Any]:
    lbl_id = LEVELS.index(sess.level) + 1
    try:
        controls = plane_parameters(state.ct_img, state.lbl_img, lbl_id, sess.plane)
    except ValueError:
        controls = {'offset_mm': 0.0, 'yaw_deg': 0.0, 'tilt_deg': 0.0}

    ct_int16 = np.clip(np.rint(sess.ct), -32768, 32767).astype('<i2')
    heights, heights_error, features = _safe_heights_and_features(sess)
    retropulsion = _safe_retropulsion_json(sess)

    available_levels = []
    for s in sorted(
        state.spine.sessions.values(),
        key=lambda item: LEVELS.index(item.level) if item.level in LEVELS else 999,
    ):
        aosp = s.aospine or {}
        ai_mode = aosp.get('ai_mode') or get_region_biomech_config(s.level)['ai_mode']
        available_levels.append({
            'level': s.level,
            'predicted_class': str(aosp.get('predicted_class') or 'Normal'),
            'reviewed': bool(s.reviewed),
            'has_landmarks': len(s.landmarks) == 6,
            'severity_score': float(aosp.get('lesion_severity_score', 0.0)),
            'localization_score': float(aosp.get('localization_score', aosp.get('lesion_severity_score', 0.0))),
            'is_target_aospine': s.level in AOSPINE_CLASSIFIABLE_LEVELS,
            'ai_mode': ai_mode,
            'doctor_confirmed_class': getattr(s, 'doctor_confirmed_class', None),
        })

    aospine_out = dict(sess.aospine) if sess.aospine else None
    if aospine_out is not None and aospine_out.get('localization_score') is None:
        aospine_out['localization_score'] = float(aospine_out.get('lesion_severity_score') or 0.0)
    sx, sy = float(sess.plane.spacing_xy_mm[0]), float(sess.plane.spacing_xy_mm[1])
    summary_out = dict(state.spine.patient_summary or {})
    if summary_out.get('localization_score') is None:
        summary_out['localization_score'] = float(summary_out.get('severity_score') or 0.0)
    return {
        'job_id': state.job_dir.name,
        'level': sess.level,
        'source_kind': sess.source_kind,
        'shape_hw': [int(sess.ct.shape[0]), int(sess.ct.shape[1])],
        'spacing_xy_mm': [sx, sy],
        'min_sigma_floor_mm': round(max(sx, sy), 4),
        'ct_b64': _encode_array_b64(ct_int16, '<i2'),
        'valid_b64': _encode_array_b64(sess.valid.astype(np.uint8), 'u1'),
        'hint_b64': _encode_array_b64(sess.hint.astype(np.uint8), 'u1'),
        'mask_b64': _encode_array_b64(sess.mask.astype(np.uint8), 'u1'),
        'plane_controls': controls,
        'landmarks': [[float(p[0]), float(p[1])] for p in sess.landmarks],
        'age_group': sess.age_group,
        'reviewed': bool(sess.reviewed),
        'doctor_confirmed_class': getattr(sess, 'doctor_confirmed_class', None),
        'heights': heights,
        'heights_error': heights_error,
        'features': features,
        'retropulsion': retropulsion,
        'aospine': aospine_out,
        'patient_summary': summary_out,
        'sampling_config': dict(sess.sampling_config or {'samples': 100_000, 'seed': 42}),
        'candidates': sess.candidates,
        'available_levels': available_levels,
    }


def get_vertebra_session_payload(
    job_dir: Path,
    level: str,
    *,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Load/initialize SpineSession for job_dir and return BodySession editor payload for level."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        if sess.aospine is None:
            state.spine.recompute_aospine_classification(
                inference_engine=inference_engine,
                prototype_bank=prototype_bank,
            )
        return _serialize_session_payload(state, sess)


def update_vertebra_plane(
    job_dir: Path,
    level: str,
    *,
    offset_mm: float = 0.0,
    yaw_deg: float = 0.0,
    tilt_deg: float = 0.0,
    auto_populate: bool = True,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Resample the sagittal plane for a vertebra, optionally auto-segmenting and recomputing AI."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        lbl_id = LEVELS.index(sess.level) + 1
        new_plane = propose_plane(
            state.ct_img,
            state.lbl_img,
            lbl_id,
            offset_mm=float(offset_mm),
            yaw_deg=float(yaw_deg),
            tilt_deg=float(tilt_deg),
        )
        ct_slice, valid_s, hint = sample_plane(state.ct_img, new_plane, state.lbl_img, lbl_id)
        para = sample_parasagittal_slices(state.ct_img, new_plane)
        updated_sess = BodySession(
            state.fingerprint,
            sess.level,
            sess.source_kind,
            new_plane,
            ct_slice,
            valid_s,
            hint,
            age_group=sess.age_group,
            parasagittal_slices=para,
            source_ct=state.ct_img,
        )
        updated_sess.doctor_confirmed_class = getattr(sess, 'doctor_confirmed_class', None)
        updated_sess.sampling_config = dict(sess.sampling_config or {'samples': 100_000, 'seed': 42})
        if auto_populate and hint.any():
            updated_sess.auto_populate(approve=False, recompute_classification=False)

        state.spine.add_session(updated_sess)
        state.spine.recompute_aospine_classification(
            inference_engine=inference_engine,
            prototype_bank=prototype_bank,
        )
        _save_body_session_state(state.job_dir, updated_sess)
        diag = _sync_diagnosis_result_file(state.job_dir, state)
        payload = _serialize_session_payload(state, updated_sess)
        payload['diagnosis'] = diag
        return payload


def auto_populate_vertebra(
    job_dir: Path,
    level: str,
    *,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Run auto_populate(approve=False) on a vertebra and sync SpineSession + report."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        if not sess.hint.any():
            raise ValueError(f'Không có mask định vị toàn đốt cho {sess.level} trên mặt phẳng này.')
        sess.auto_populate(approve=False, recompute_classification=False)
        state.spine.recompute_aospine_classification(
            inference_engine=inference_engine,
            prototype_bank=prototype_bank,
        )
        _save_body_session_state(state.job_dir, sess)
        diag = _sync_diagnosis_result_file(state.job_dir, state)
        payload = _serialize_session_payload(state, sess)
        payload['diagnosis'] = diag
        return payload


def recompute_vertebra_session(
    job_dir: Path,
    level: str,
    *,
    mask_b64: str | None = None,
    landmarks: list[list[float]] | None = None,
    age_group: str | None = None,
    reviewed: bool | None = None,
    doctor_confirmed_class: Any = _UNSET,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Apply mask/landmark/review/override edits to BodySession and recompute whole SpineSession."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        h, w = sess.ct.shape

        prev_mask = sess.mask.copy()
        prev_landmarks = [list(pt) for pt in sess.landmarks]
        prev_age = sess.age_group
        prev_doc = getattr(sess, 'doctor_confirmed_class', None)
        prev_approved_sig = sess._approved_signature
        prev_auto_prov = sess.auto_provenance
        prev_aospine = dict(sess.aospine) if sess.aospine is not None else None

        mask_arr: np.ndarray | None = None
        if mask_b64 is not None:
            raw = base64.b64decode(mask_b64.encode('ascii'), validate=True)
            if len(raw) != h * w:
                raise ValueError(f'Kích thước mask không khớp ({len(raw)} != {h * w}).')
            mask_arr = (np.frombuffer(raw, dtype=np.uint8).reshape((h, w)) > 0) & sess.valid

        if landmarks is not None:
            if len(landmarks) not in (0, 6):
                raise ValueError('Phải cung cấp 0 hoặc đủ 6 mốc chiều cao [AS, AI, MS, MI, PS, PI].')
            if len(landmarks) == 6:
                measure_heights(landmarks, sess.plane)

        if age_group is not None and age_group not in ('unspecified', 'adult', 'pediatric'):
            raise ValueError(f'Nhóm tuổi không hợp lệ: {age_group!r}.')

        try:
            if mask_arr is not None:
                sess.set_mask(mask_arr, clear_landmarks=False)

            if landmarks is not None:
                sess.set_landmarks(landmarks, recompute_classification=False)

            if age_group is not None and sess.age_group != age_group:
                sess.age_group = age_group
                sess.invalidate()

            if doctor_confirmed_class is not _UNSET:
                sess.doctor_confirmed_class = normalize_aospine_class(doctor_confirmed_class)

            if reviewed is True:
                sess.approve()
            elif reviewed is False:
                sess.invalidate()

            state.spine.recompute_aospine_classification(
                inference_engine=inference_engine,
                prototype_bank=prototype_bank,
            )
        except Exception:
            sess.set_mask(prev_mask, clear_landmarks=False)
            sess.set_landmarks(prev_landmarks, recompute_classification=False)
            sess.age_group = prev_age
            sess.doctor_confirmed_class = prev_doc
            sess.auto_provenance = prev_auto_prov
            sess._approved_signature = prev_approved_sig
            if prev_aospine is not None:
                sess.aospine = prev_aospine
            raise

        _save_body_session_state(state.job_dir, sess)
        diag = _sync_diagnosis_result_file(state.job_dir, state)
        if doctor_confirmed_class is not _UNSET and diag and diag.get('top1_level') == sess.level:
            diag['doctor_confirmed_class'] = sess.doctor_confirmed_class
            diag['confirmed_at'] = (
                datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
                if sess.doctor_confirmed_class
                else None
            )
            _write_json_atomic(state.job_dir / 'diagnosis_result.json', diag)
            _export_web_patient_report(diag, state.job_dir)
        payload = _serialize_session_payload(state, sess)
        payload['diagnosis'] = diag
        return payload


def _render_normalized_png_b64(sess: BodySession) -> str:
    fig = Figure(figsize=(4.2, 4.2), dpi=110, layout='constrained', facecolor='#1e1e2e')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    draw_normalized(ax, sess, dark_theme=True)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#1e1e2e')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def measure_vertebra_mc(
    job_dir: Path,
    level: str,
    *,
    samples: int = 100_000,
    seed: int = 42,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Run Monte Carlo area convergence & canonical 256x256 normalization for a vertebra."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        if not sess.mask.any():
            raise ValueError('Vui lòng vẽ vùng thân đốt trước khi đo diện tích Monte Carlo.')
        config = validate_sampling(int(samples), int(seed))
        lm = sess.landmarks if len(sess.landmarks) == 6 else None
        features = analyze_blob(sess.mask, sess.plane.spacing_xy_mm, landmarks_xy_mm=lm)
        heights, heights_error, _ = _safe_heights_and_features(sess)
        mc = estimate_area(
            sess.mask,
            sess.plane.spacing_xy_mm,
            samples=config['samples'],
            seed=config['seed'],
            features=features,
        )
        norm = normalize_region(
            sess.ct,
            sess.mask,
            sess.plane.spacing_xy_mm,
            features=features,
            landmarks_xy_mm=lm,
        )
        norm_png_b64 = _render_normalized_png_b64(sess)
        sess.sampling_config = config
        _save_body_session_state(state.job_dir, sess)

        return {
            'job_id': state.job_dir.name,
            'level': sess.level,
            'sampling_config': config,
            'features': features,
            'heights': heights,
            'heights_error': heights_error,
            'monte_carlo_area': mc,
            'normalization_transform': norm['transform'],
            'normalized_png_b64': norm_png_b64,
        }


def detect_vertebra_blobs(
    job_dir: Path,
    level: str,
    *,
    min_sigma_mm: float = 2.0,
    max_sigma_mm: float = 12.0,
    threshold: float = 0.03,
    scales: int = 8,
    max_candidates: int = 30,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> dict[str, Any]:
    """Run scale-normalized bright LoG candidate detection inside sampled CT plane FOV."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        detection = detect_blobs(
            sess.ct,
            sess.plane.spacing_xy_mm,
            sess.valid,
            min_sigma_mm=float(min_sigma_mm),
            max_sigma_mm=float(max_sigma_mm),
            scales=int(scales),
            threshold=float(threshold),
            max_candidates=int(max_candidates),
        )
        sess.set_candidates(detection)
        _save_body_session_state(state.job_dir, sess)
        return {
            'job_id': state.job_dir.name,
            'level': sess.level,
            'detection': detection,
        }


def build_vertebra_export_zip(
    job_dir: Path,
    level: str,
    *,
    samples: int | None = None,
    seed: int | None = None,
    inference_engine: Any = None,
    prototype_bank: Any = None,
) -> tuple[bytes, str]:
    """Export per-vertebra measurement package (CSV, JSON, NPY, PNG, HTML) as ZIP bytes."""
    state = _get_spine_state(
        job_dir,
        inference_engine=inference_engine,
        prototype_bank=prototype_bank,
    )
    with state.lock:
        sess = _require_level_session(state, level)
        if not sess.mask.any():
            raise ValueError('Vui lòng vẽ vùng thân đốt trước khi xuất gói kết quả.')
        cfg = sess.sampling_config or {'samples': 100_000, 'seed': 42}
        use_samples = int(samples if samples is not None else cfg['samples'])
        use_seed = int(seed if seed is not None else cfg['seed'])
        validate_sampling(use_samples, use_seed)

        # Ensure aospine result exists if approved
        if sess.reviewed and sess.aospine is None:
            state.spine.recompute_aospine_classification(
                inference_engine=inference_engine,
                prototype_bank=prototype_bank,
            )

        zip_buf = io.BytesIO()
        with tempfile.TemporaryDirectory(prefix='web-body-export-') as tmp_dir:
            export_dir = Path(tmp_dir) / f'body_{sess.level}'
            save_session(sess, export_dir, samples=use_samples, seed=use_seed)

            with zipfile.ZipFile(zip_buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(export_dir.rglob('*')):
                    if file_path.is_file():
                        arc = f'{sess.level}/{file_path.relative_to(export_dir).as_posix()}'
                        zf.write(file_path, arcname=arc)
                patient_html = state.job_dir / 'patient_report.html'
                if patient_html.is_file():
                    zf.write(patient_html, arcname='patient_report.html')

        filename = f'vertebra_{sess.level}_{state.job_dir.name[:8]}.zip'
        return zip_buf.getvalue(), filename
