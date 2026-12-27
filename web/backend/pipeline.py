"""Headless CT ingestion, safe Zip Slip extraction, segmentation, 3D MPR slicing, and 3-Pillar diagnosis pipeline."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')

import base64
from datetime import datetime, timezone
import gzip
import inspect
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import threading
import time
from typing import Any
import zipfile

import numpy as np
import SimpleITK as sitk

from scripts.export_patient_and_comparison_reports import export_patient_report
from scripts.run_batch_diagnosis import (
    run_morphometry_and_classification,
    select_best_series,
)
from spinal_ct.ct_io import list_ct_series, load_ct
from spinal_ct.localization import LEVELS, render_preview, summarize_labels
from spinal_ct.morphometry import detect_broken_spine_mask
from spinal_ct.review import display_image, same_geometry
from web.backend.config import Settings, get_settings
from web.backend.job_store import JobStore

logger = logging.getLogger(__name__)

ALLOWED_AOSPINE_CLASSES = (
    'Normal',
    'A0',
    'A1',
    'A2',
    'A3',
    'A4',
    'B1',
    'B2',
    'B3',
    'C',
)
_CANONICAL_CLASS_MAP = {c.lower(): c for c in ALLOWED_AOSPINE_CLASSES}
_MPR_SLICE_MAGIC = b'MPRS'
_MPR_HEADER_STRUCT = struct.Struct('<4sIIffB3x')


class JobCancelledError(RuntimeError):
    """Raised when a running or queued diagnosis job is cancelled by the user."""


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a subprocess and all its children reliably on Windows and POSIX."""
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        try:
            subprocess.run(
                ['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class JobProcessRegistry:
    """Thread-safe registry tracking active Popen processes and cancellation flags by job_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}

    def register(
        self,
        job_id: str,
        *,
        proc: subprocess.Popen[Any] | None = None,
        cancel_file: Path | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries.setdefault(job_id, {'proc': None, 'cancel_file': None, 'cancelled': False})
            if proc is not None:
                entry['proc'] = proc
            if cancel_file is not None:
                entry['cancel_file'] = cancel_file
            if entry['cancelled']:
                if cancel_file is not None:
                    try:
                        cancel_file.parent.mkdir(parents=True, exist_ok=True)
                        cancel_file.touch()
                    except OSError:
                        pass
                if proc is not None:
                    _terminate_process_tree(proc)

    def clear_process(self, job_id: str) -> None:
        with self._lock:
            entry = self._entries.get(job_id)
            if entry is not None:
                entry['proc'] = None

    def cleanup(self, job_id: str) -> None:
        with self._lock:
            self._entries.pop(job_id, None)

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            entry = self._entries.get(job_id)
            return bool(entry and entry.get('cancelled'))

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            entry = self._entries.setdefault(job_id, {'proc': None, 'cancel_file': None, 'cancelled': False})
            entry['cancelled'] = True
            proc = entry.get('proc')
            cancel_file = entry.get('cancel_file')

        if cancel_file is not None:
            try:
                Path(cancel_file).parent.mkdir(parents=True, exist_ok=True)
                Path(cancel_file).touch()
            except OSError:
                pass
        if proc is not None:
            _terminate_process_tree(proc)
        return proc is not None


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/Path values into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    tmp_path.write_text(
        json.dumps(_to_json_safe(payload), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    tmp_path.replace(path)


def _close_memmap(arr: Any) -> None:
    mm = getattr(arr, '_mmap', None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a ZIP archive into dest_dir, blocking Zip Slip and symlink attacks."""
    zip_path = Path(zip_path)
    if not zip_path.is_file() or not zipfile.is_zipfile(zip_path):
        raise ValueError('Tệp tải lên không phải định dạng ZIP hợp lệ.')

    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace('\\', '/')
            if not raw_name or raw_name in ('.', './'):
                continue
            if raw_name.startswith('/') or re.match(r'^[A-Za-z]:', raw_name):
                raise ValueError(f'Unsafe zip entry path (absolute): {info.filename}')

            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f'Unsafe zip entry (symlink not allowed): {info.filename}')

            pure_path = PurePosixPath(raw_name.rstrip('/'))
            if '..' in pure_path.parts or any(part == '' for part in pure_path.parts):
                raise ValueError(f'Unsafe zip entry path (Zip Slip): {info.filename}')

            target = (dest_root / Path(*pure_path.parts)).resolve()
            if target != dest_root and not target.is_relative_to(dest_root):
                raise ValueError(f'Unsafe zip entry outside destination: {info.filename}')

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, 'r') as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)

    return dest_root


def _load_raw_samples(samples_file: Path) -> list[dict[str, Any]]:
    if not samples_file.is_file():
        return []
    try:
        raw = json.loads(samples_file.read_text(encoding='utf-8'))
    except Exception as exc:
        logger.warning('Failed to parse demo samples file %s: %s', samples_file, exc)
        return []

    if isinstance(raw, dict):
        items = raw.get('samples', [])
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    return [item for item in items if isinstance(item, dict)]


def _resolve_sample_path(raw_path: str | None, repo_root: Path) -> Path | None:
    if not raw_path or not str(raw_path).strip():
        return None
    p = Path(str(raw_path).strip())
    return p if p.is_absolute() else (repo_root / p)


def list_demo_samples(
    samples_file: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Return anonymized demo sample metadata from demo_samples.local.json without exposing patient names or paths."""
    settings = get_settings()
    target_file = Path(samples_file) if samples_file is not None else settings.demo_samples_file
    root = repo_root or settings.repo_root

    samples: list[dict[str, Any]] = []
    for item in _load_raw_samples(target_file):
        sample_id = str(item.get('sample_id') or '').strip()
        if not sample_id:
            continue
        ct_p = _resolve_sample_path(item.get('ct_path'), root)
        mask_p = _resolve_sample_path(item.get('mask_path'), root)
        available = bool(ct_p and ct_p.exists() and mask_p and mask_p.is_file())
        tags = item.get('tags') if isinstance(item.get('tags'), list) else []
        samples.append({
            'sample_id': sample_id,
            'title': str(item.get('title') or f'Ca mẫu {sample_id}'),
            'description': str(item.get('description') or ''),
            'tags': [str(t) for t in tags],
            'available': available,
        })
    return samples


def resolve_demo_sample(
    sample_id: str,
    samples_file: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve full server-side configuration for a single demo sample."""
    settings = get_settings()
    target_file = Path(samples_file) if samples_file is not None else settings.demo_samples_file
    root = repo_root or settings.repo_root

    for item in _load_raw_samples(target_file):
        if str(item.get('sample_id') or '').strip() == sample_id:
            ct_p = _resolve_sample_path(item.get('ct_path'), root)
            mask_p = _resolve_sample_path(item.get('mask_path'), root)
            return {
                'sample_id': sample_id,
                'title': str(item.get('title') or f'Ca mẫu {sample_id}'),
                'description': str(item.get('description') or ''),
                'ct_path': ct_p,
                'mask_path': mask_p,
                'series_uid': item.get('series_uid'),
            }
    return None


def _find_nifti_in_dir(root: Path) -> Path | None:
    candidates = [
        p for p in sorted(root.rglob('*'))
        if p.is_file()
        and not p.name.startswith('._')
        and '__MACOSX' not in p.parts
        and p.name.lower().endswith(('.nii.gz', '.nii'))
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def inspect_extracted_dir(
    extract_dir: Path,
    *,
    dicom_kind: str = 'dicom_zip',
    nifti_kind: str = 'nifti_zip',
) -> dict[str, Any]:
    """Inspect an extracted CT directory and return technical series metadata without patient PII."""
    extract_dir = Path(extract_dir)
    choices = list_ct_series(extract_dir)
    if choices:
        best = select_best_series(extract_dir)
        best_uid = str(best['uid']) if best else None
        enriched = []
        for item in choices:
            enriched.append({
                'uid': str(item['uid']),
                'slices': int(item.get('slices', 0)),
                'axial': bool(item.get('axial', False)),
                'geometry_error': item.get('geometry_error'),
                'rows': int(item.get('rows', 0)),
                'columns': int(item.get('columns', 0)),
                'kernel': str(item.get('kernel', 'Unknown')),
                'thickness': str(item.get('thickness', '?')),
                'recommended': bool(best_uid and str(item['uid']) == best_uid),
            })
        enriched.sort(
            key=lambda s: (
                0 if s['recommended'] else 1,
                0 if (s['axial'] and not s['geometry_error']) else 1,
                -s['slices'],
            )
        )
        return {
            'kind': dicom_kind,
            'series': enriched,
            'recommended_uid': best_uid,
        }

    nii_candidate = _find_nifti_in_dir(extract_dir)
    if nii_candidate is not None:
        return {
            'kind': nifti_kind,
            'series': [],
            'recommended_uid': None,
        }

    raise ValueError('Dữ liệu tải lên không chứa chuỗi DICOM CT hoặc tệp NIfTI hợp lệ.')


def inspect_upload_series(
    input_path: Path,
    extract_dir: Path,
) -> dict[str, Any]:
    """Inspect uploaded archive or NIfTI and return technical CT series metadata without patient PII."""
    input_path = Path(input_path)
    lower_name = input_path.name.lower()

    if lower_name.endswith('.zip'):
        safe_extract_zip(input_path, extract_dir)
        return inspect_extracted_dir(
            extract_dir,
            dicom_kind='dicom_zip',
            nifti_kind='nifti_zip',
        )

    return {
        'kind': 'nifti',
        'series': [],
        'recommended_uid': None,
    }


def _resolve_ct_input(
    input_path: Path,
    work_dir: Path,
    *,
    series_uid: str | None = None,
    mask_hint_path: Path | None = None,
    preextracted_dir: Path | None = None,
) -> tuple[sitk.Image, Path, str | None, int, str]:
    """Load CT image from .nii/.nii.gz/.npy/DICOM dir/.zip and select target axial series."""
    input_path = Path(input_path)
    lower_name = input_path.name.lower()

    if preextracted_dir is not None and preextracted_dir.is_dir():
        extract_dir = preextracted_dir
        choices = list_ct_series(extract_dir)
        if choices:
            if series_uid:
                ct_img = load_ct(extract_dir, series_uid=series_uid)
                return ct_img, extract_dir, series_uid, int(ct_img.GetSize()[2]), 'dicom_zip'
            best = select_best_series(extract_dir, mask_path=mask_hint_path)
            if best is None:
                raise ValueError(
                    'Không tìm thấy chuỗi CT cắt lớp trục (axial) hợp lệ (>= 20 lát cắt) trong tệp ZIP.'
                )
            uid = str(best['uid'])
            ct_img = load_ct(extract_dir, series_uid=uid)
            return ct_img, extract_dir, uid, int(best['slices']), 'dicom_zip'

        nii_candidate = _find_nifti_in_dir(extract_dir)
        if nii_candidate is not None:
            ct_img = load_ct(nii_candidate)
            return ct_img, nii_candidate, None, int(ct_img.GetSize()[2]), 'nifti_zip'

        raise ValueError('Dữ liệu tải lên không chứa chuỗi DICOM CT hoặc tệp NIfTI hợp lệ.')

    if input_path.is_file() and lower_name.endswith('.zip'):
        extract_dir = safe_extract_zip(input_path, work_dir / 'extracted')
        return _resolve_ct_input(
            input_path,
            work_dir,
            series_uid=series_uid,
            mask_hint_path=mask_hint_path,
            preextracted_dir=extract_dir,
        )

    if input_path.is_dir():
        if series_uid is None:
            best = select_best_series(input_path, mask_path=mask_hint_path)
            if best is None:
                raise ValueError('Không tìm thấy chuỗi CT cắt lớp trục (axial) hợp lệ trong thư mục.')
            series_uid = str(best['uid'])
            slices_count = int(best['slices'])
        else:
            ct_tmp = load_ct(input_path, series_uid=series_uid)
            return ct_tmp, input_path, series_uid, int(ct_tmp.GetSize()[2]), 'dicom_dir'
        ct_img = load_ct(input_path, series_uid=series_uid)
        return ct_img, input_path, series_uid, slices_count, 'dicom_dir'

    ct_img = load_ct(input_path)
    source_kind = 'prepared_ct' if lower_name.endswith('.npy') else 'nifti'
    return ct_img, input_path, None, int(ct_img.GetSize()[2]), source_kind


_STAGE_PROGRESS_PCT = {
    'load_ct': 38,
    'fingerprint': 40,
    'backend_version': 42,
    'baseline_prepare': 45,
    'baseline_inference': 52,
    'baseline_postprocess': 62,
    'baseline_preview': 66,
}


def _run_totalsegmentator(
    localize_input: Path,
    seg_output_dir: Path,
    settings: Settings,
    *,
    series_uid: str | None = None,
    fast: bool | None = None,
    job_id: str | None = None,
    job_store: JobStore | None = None,
    process_registry: JobProcessRegistry | None = None,
) -> Path:
    """Invoke tools.localize_vertebrae with Popen, live progress parsing, and cancel support."""
    if not settings.totalseg_bin.is_file():
        raise FileNotFoundError(
            'Không tìm thấy TotalSegmentator executable trên máy chủ.'
        )

    use_fast = settings.totalseg_fast if fast is None else bool(fast)
    cancel_file = seg_output_dir.parent / 'cancel'
    cmd = [
        str(settings.python_bin),
        '-m',
        'tools.localize_vertebrae',
        '--backend',
        str(settings.totalseg_bin),
        '--input',
        str(localize_input),
        '--output',
        str(seg_output_dir),
        '--model-cache',
        str(settings.model_cache_dir),
        '--device',
        settings.totalseg_device,
        '--progress-json',
        '--cancel-file',
        str(cancel_file),
    ]
    if localize_input.is_dir() and series_uid:
        cmd.extend(['--series-uid', series_uid])
    if use_fast:
        cmd.append('--fast')

    proc = subprocess.Popen(
        cmd,
        cwd=str(settings.repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process_registry is not None and job_id:
        process_registry.register(job_id, proc=proc, cancel_file=cancel_file)

    timed_out = threading.Event()
    def _on_timeout() -> None:
        timed_out.set()
        _terminate_process_tree(proc)

    timer = threading.Timer(float(settings.totalseg_timeout_sec), _on_timeout)
    timer.start()
    captured_lines: list[str] = []

    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith('PROGRESS '):
                    try:
                        event = json.loads(line[9:])
                        stage_key = str(event.get('stage') or '')
                        msg = str(event.get('message') or '')
                        if job_store is not None and job_id:
                            pct = _STAGE_PROGRESS_PCT.get(stage_key, 50)
                            if not (process_registry and process_registry.is_cancelled(job_id)):
                                job_store.update_job(
                                    job_id,
                                    status='segmenting',
                                    progress_pct=pct,
                                    message=msg or 'Đang phân đoạn đốt sống 3D...',
                                )
                    except Exception:
                        pass
                else:
                    captured_lines.append(line)
                    if len(captured_lines) > 50:
                        captured_lines.pop(0)

                if process_registry is not None and job_id and process_registry.is_cancelled(job_id):
                    _terminate_process_tree(proc)
                    raise JobCancelledError('Tác vụ đã được hủy bởi người dùng.')

        returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if process_registry is not None and job_id:
            process_registry.clear_process(job_id)

    if process_registry is not None and job_id and process_registry.is_cancelled(job_id):
        raise JobCancelledError('Tác vụ đã được hủy bởi người dùng.')
    if timed_out.is_set():
        raise TimeoutError(
            f'TotalSegmentator vượt quá giới hạn thời gian ({settings.totalseg_timeout_sec}s).'
        )
    if returncode != 0:
        err_msg = ' | '.join(captured_lines[-5:]) if captured_lines else f'exit code {returncode}'
        raise RuntimeError(f'Phân đoạn TotalSegmentator thất bại: {err_msg[:300]}')

    mask_path = seg_output_dir / 'vertebrae.nii.gz'
    if not mask_path.is_file():
        cons = seg_output_dir / 'monte_carlo/consensus.nii.gz'
        if cons.is_file():
            return cons
        raise FileNotFoundError('Không tìm thấy tệp mask vertebrae.nii.gz sau phân đoạn.')
    return mask_path


def _persist_mpr_artifacts(
    job_dir: Path,
    ct_img: sitk.Image,
    mask_img: sitk.Image,
    effective_mask_path: Path,
) -> dict[str, Any]:
    """Persist mmap-ready LPS CT volume, uint8 mask, NIfTI mask, and C1-S1 prediction summary."""
    display_ct = display_image(ct_img)
    mask_u8 = sitk.Cast(mask_img, sitk.sitkUInt8)
    oriented_mask = sitk.DICOMOrient(mask_u8, 'LPS')
    if same_geometry(display_ct, oriented_mask):
        display_mask = oriented_mask
    else:
        display_mask = sitk.Resample(
            mask_u8,
            display_ct,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
        )

    ct_arr = sitk.GetArrayViewFromImage(display_ct)
    ct_int16 = np.clip(np.rint(ct_arr), -32768, 32767).astype(np.int16)
    np.save(job_dir / 'ct_hu.npy', ct_int16, allow_pickle=False)

    mask_arr = sitk.GetArrayViewFromImage(display_mask).astype(np.uint8)
    np.save(job_dir / 'display_labels.npy', mask_arr, allow_pickle=False)

    stored_nifti_mask = job_dir / 'vertebrae.nii.gz'
    if effective_mask_path.resolve() != stored_nifti_mask.resolve():
        try:
            shutil.copy2(effective_mask_path, stored_nifti_mask)
        except OSError:
            sitk.WriteImage(mask_u8, str(stored_nifti_mask))

    size_xyz = [int(v) for v in display_ct.GetSize()]
    spacing_xyz = [float(v) for v in display_ct.GetSpacing()]
    ct_meta = {
        'shape_zyx': [int(ct_int16.shape[0]), int(ct_int16.shape[1]), int(ct_int16.shape[2])],
        'size_xyz': size_xyz,
        'spacing_xyz_mm': spacing_xyz,
        'origin_lps_mm': [float(v) for v in display_ct.GetOrigin()],
        'direction_lps': [float(v) for v in display_ct.GetDirection()],
    }
    _write_json_atomic(job_dir / 'ct_meta.json', ct_meta)

    if same_geometry(ct_img, mask_u8):
        summary_mask = sitk.Cast(mask_u8, sitk.sitkUInt8)
        summary_mask.CopyInformation(ct_img)
        pred_report = summarize_labels(ct_img, summary_mask, mask_path='vertebrae.nii.gz')
    else:
        pred_report = summarize_labels(display_ct, display_mask, mask_path='vertebrae.nii.gz')

    # Compute display voxel index [z, y, x] so UI can jump straight to each vertebra center
    for item in pred_report.get('predictions', []):
        centroid = item.get('centroid_lps_mm')
        if isinstance(centroid, (list, tuple)) and len(centroid) == 3:
            try:
                ix, iy, iz = display_ct.TransformPhysicalPointToIndex(
                    tuple(float(v) for v in centroid)
                )
                ix = max(0, min(size_xyz[0] - 1, int(ix)))
                iy = max(0, min(size_xyz[1] - 1, int(iy)))
                iz = max(0, min(size_xyz[2] - 1, int(iz)))
                item['display_index_zyx'] = [iz, iy, ix]
            except Exception:
                pass

    _write_json_atomic(job_dir / 'prediction.json', pred_report)
    return pred_report


def read_mpr_metadata(job_dir: Path) -> dict[str, Any]:
    """Load 3D MPR metadata and C1-S1 vertebrae summary for a completed job."""
    job_dir = Path(job_dir)
    meta_file = job_dir / 'ct_meta.json'
    if not meta_file.is_file():
        raise FileNotFoundError('Dữ liệu MPR 3D chưa sẵn sàng cho phiên này.')
    ct_meta = json.loads(meta_file.read_text(encoding='utf-8'))

    pred_file = job_dir / 'prediction.json'
    if pred_file.is_file():
        pred = json.loads(pred_file.read_text(encoding='utf-8'))
    else:
        pred = {'predictions': [], 'warnings': [], 'label_map': {str(i): lvl for i, lvl in enumerate(LEVELS, 1)}}

    return {
        'shape_zyx': ct_meta['shape_zyx'],
        'size_xyz': ct_meta['size_xyz'],
        'spacing_xyz_mm': ct_meta['spacing_xyz_mm'],
        'vertebrae': pred.get('predictions', []),
        'warnings': pred.get('warnings', []),
        'label_map': pred.get('label_map', {str(i): lvl for i, lvl in enumerate(LEVELS, 1)}),
        'has_mask': (job_dir / 'display_labels.npy').is_file(),
    }


def read_mpr_slice_gzip(
    job_dir: Path,
    axis: str,
    index: int,
) -> tuple[bytes, dict[str, str]]:
    """Read a single 2D CT + mask slice via mmap and return a gzip-compressed binary payload."""
    axis_norm = str(axis or '').strip().lower()
    if axis_norm not in ('axial', 'sagittal', 'coronal'):
        raise ValueError(f'Invalid MPR axis: {axis!r}. Expected axial, sagittal, or coronal.')

    job_dir = Path(job_dir)
    ct_file = job_dir / 'ct_hu.npy'
    meta_file = job_dir / 'ct_meta.json'
    if not ct_file.is_file() or not meta_file.is_file():
        raise FileNotFoundError('Dữ liệu MPR 3D chưa sẵn sàng cho phiên này.')

    ct_meta = json.loads(meta_file.read_text(encoding='utf-8'))
    dx, dy, dz = [float(v) for v in ct_meta['spacing_xyz_mm']]
    lbl_file = job_dir / 'display_labels.npy'

    ct_mmap = np.load(ct_file, mmap_mode='r', allow_pickle=False)
    lbl_mmap = np.load(lbl_file, mmap_mode='r', allow_pickle=False) if lbl_file.is_file() else None
    try:
        z_dim, y_dim, x_dim = ct_mmap.shape
        if axis_norm == 'axial':
            if not 0 <= index < z_dim:
                raise IndexError(f'Axial slice index {index} out of bounds [0, {z_dim - 1}]')
            ct_2d = np.array(ct_mmap[index, :, :], dtype='<i2', copy=True)
            mask_2d = np.array(lbl_mmap[index, :, :], dtype='u1', copy=True) if lbl_mmap is not None else None
            sx, sy = dx, dy
        elif axis_norm == 'sagittal':
            if not 0 <= index < x_dim:
                raise IndexError(f'Sagittal slice index {index} out of bounds [0, {x_dim - 1}]')
            # Flip vertically so superior (z=Z-1) renders at canvas top (row 0)
            ct_2d = np.array(ct_mmap[::-1, :, index], dtype='<i2', copy=True)
            mask_2d = np.array(lbl_mmap[::-1, :, index], dtype='u1', copy=True) if lbl_mmap is not None else None
            sx, sy = dy, dz
        else:
            if not 0 <= index < y_dim:
                raise IndexError(f'Coronal slice index {index} out of bounds [0, {y_dim - 1}]')
            ct_2d = np.array(ct_mmap[::-1, index, :], dtype='<i2', copy=True)
            mask_2d = np.array(lbl_mmap[::-1, index, :], dtype='u1', copy=True) if lbl_mmap is not None else None
            sx, sy = dx, dz
    finally:
        _close_memmap(ct_mmap)
        if lbl_mmap is not None:
            _close_memmap(lbl_mmap)

    height, width = int(ct_2d.shape[0]), int(ct_2d.shape[1])
    has_mask = 1 if mask_2d is not None else 0
    header = _MPR_HEADER_STRUCT.pack(_MPR_SLICE_MAGIC, width, height, sx, sy, has_mask)
    raw_bytes = header + np.ascontiguousarray(ct_2d, dtype='<i2').tobytes()
    if mask_2d is not None:
        raw_bytes += np.ascontiguousarray(mask_2d, dtype='u1').tobytes()

    gz_bytes = gzip.compress(raw_bytes, compresslevel=5)
    headers = {
        'Content-Encoding': 'gzip',
        'Cache-Control': 'private, max-age=300',
        'X-Slice-Width': str(width),
        'X-Slice-Height': str(height),
        'X-Pixel-Spacing-X-Mm': f'{sx:.6f}',
        'X-Pixel-Spacing-Y-Mm': f'{sy:.6f}',
        'X-Has-Mask': str(has_mask),
    }
    return gz_bytes, headers


def ensure_localization_scores(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure ranked_vertebrae and patient_summary expose localization_score (with legacy fallback)."""
    if not isinstance(payload, dict):
        return payload

    ranked = payload.get('ranked_vertebrae')
    if isinstance(ranked, list):
        for entry in ranked:
            if isinstance(entry, dict) and entry.get('localization_score') is None:
                entry['localization_score'] = float(entry.get('lesion_severity_score') or 0.0)

    summary = payload.get('patient_summary')
    if isinstance(summary, dict) and summary.get('localization_score') is None:
        top1_loc = (
            ranked[0].get('localization_score')
            if isinstance(ranked, list) and ranked and isinstance(ranked[0], dict)
            else None
        )
        if top1_loc is not None:
            summary['localization_score'] = float(top1_loc)
        else:
            summary['localization_score'] = float(summary.get('severity_score') or 0.0)

    return payload


def _export_web_patient_report(payload: dict[str, Any], job_dir: Path) -> tuple[Path, Path]:
    """Export patient report and inline mpr_preview.png as base64 data URI for standalone HTML viewing."""
    md_path, html_path = export_patient_report(payload, job_dir)
    mpr_path = job_dir / 'mpr_preview.png'
    if html_path.is_file() and mpr_path.is_file():
        b64_data = base64.b64encode(mpr_path.read_bytes()).decode('ascii')
        data_uri = f'data:image/png;base64,{b64_data}'
        html_text = html_path.read_text(encoding='utf-8')
        updated_html = html_text.replace('src="mpr_preview.png"', f'src="{data_uri}"')
        if updated_html != html_text:
            html_path.write_text(updated_html, encoding='utf-8')
    return md_path, html_path


def run_diagnosis_job(
    *,
    job_id: str,
    input_path: Path,
    job_store: JobStore,
    settings: Settings,
    inference_engine: Any = None,
    prototype_bank: Any = None,
    sequence_context_engine: Any = None,
    enable_sequence_context: bool = True,
    mask_path: Path | None = None,
    series_uid: str | None = None,
    case_label: str | None = None,
    patient_name: str | None = None,
    source_category: str = 'Web Upload',
    cleanup_input_file: bool = False,
    fast: bool | None = None,
    preextracted_dir: Path | None = None,
    process_registry: JobProcessRegistry | None = None,
) -> dict[str, Any] | None:
    """Execute full headless CT -> Segmentation -> 3D MPR Cache -> 3-Pillar AI Fusion -> Report pipeline."""
    job_dir = settings.storage_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    work_dir = job_dir / '_work'
    work_dir.mkdir(parents=True, exist_ok=True)
    anonymized_id = case_label or f'Ca CT #{job_id[:8]}'
    use_fast = settings.totalseg_fast if fast is None else bool(fast)

    def _check_cancelled() -> None:
        current = job_store.get_job(job_id)
        if (process_registry and process_registry.is_cancelled(job_id)) or (
            current is not None and current.get('status') == 'cancelled'
        ):
            raise JobCancelledError('Tác vụ đã được hủy bởi người dùng.')

    def _cleanup_scratch() -> None:
        shutil.rmtree(work_dir, ignore_errors=True)
        if preextracted_dir is not None and preextracted_dir.is_dir():
            shutil.rmtree(preextracted_dir, ignore_errors=True)
        if cleanup_input_file:
            input_parent = Path(input_path).parent
            if input_parent.name == '_input' and input_parent.parent == job_dir:
                shutil.rmtree(input_parent, ignore_errors=True)

    try:
        _check_cancelled()
        job_store.update_job(
            job_id,
            status='reading_ct',
            progress_pct=15,
            message='Đang đọc dữ liệu CT và kiểm tra hình học 3D...',
        )
        ct_img, localize_input, resolved_uid, slices_count, input_kind = _resolve_ct_input(
            input_path,
            work_dir,
            series_uid=series_uid,
            mask_hint_path=mask_path,
            preextracted_dir=preextracted_dir,
        )
        _check_cancelled()

        seg_kwargs: dict[str, Any] = {}
        mask_refined_15mm = False
        mask_refine_reasons: list[str] = []
        mask_refine_fallback_reason: str | None = None

        if mask_path is not None and Path(mask_path).is_file():
            effective_mask_path = Path(mask_path)
            seg_mode = 'precomputed'
            job_store.update_job(
                job_id,
                status='segmenting',
                progress_pct=55,
                message='Đang nạp mask định vị cột sống có sẵn và dựng dữ liệu MPR 3D...',
            )
        else:
            seg_mode = 'fast_3mm' if use_fast else 'detailed_1.5mm'
            mode_text = 'nhanh 3 mm' if use_fast else 'chi tiết 1.5 mm'
            job_store.update_job(
                job_id,
                status='segmenting',
                progress_pct=35,
                message=f'Đang phân đoạn đốt sống 3D bằng TotalSegmentator ({mode_text})...',
            )
            seg_out_dir = work_dir / 'localization'
            seg_kwargs = {
                'series_uid': resolved_uid,
                'fast': use_fast,
            }
            if process_registry is not None:
                target_fn = getattr(_run_totalsegmentator, 'side_effect', None)
                sig = inspect.signature(target_fn if callable(target_fn) else _run_totalsegmentator)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if accepts_var_kw or 'process_registry' in sig.parameters:
                    seg_kwargs.update({
                        'job_id': job_id,
                        'job_store': job_store,
                        'process_registry': process_registry,
                    })
            effective_mask_path = _run_totalsegmentator(
                localize_input,
                seg_out_dir,
                settings,
                **seg_kwargs,
            )
            _check_cancelled()
            job_store.update_job(
                job_id,
                status='segmenting',
                progress_pct=68,
                message='Phân đoạn hoàn tất, đang dựng dữ liệu MPR 3D...',
            )

        mask_img = sitk.ReadImage(str(effective_mask_path))
        pred_report = _persist_mpr_artifacts(job_dir, ct_img, mask_img, effective_mask_path)

        mpr_path = job_dir / 'mpr_preview.png'
        if same_geometry(ct_img, mask_img):
            mask_img.CopyInformation(ct_img)
            render_preview(ct_img, mask_img, mpr_path)

        _check_cancelled()
        job_store.update_job(
            job_id,
            status='classifying',
            progress_pct=82,
            message='Đang đo hình thái 3D và suy luận 3 Trụ cột AI AO Spine...',
        )
        diag_res = run_morphometry_and_classification(
            effective_mask_path,
            ct_img,
            patient_id=anonymized_id,
            inference_engine=inference_engine,
            prototype_bank=prototype_bank,
            sequence_context_engine=sequence_context_engine,
            enable_sequence_context=enable_sequence_context,
        )

        if seg_mode == 'fast_3mm':
            broken_reasons = detect_broken_spine_mask(diag_res)
            if broken_reasons:
                mask_refine_reasons = list(broken_reasons)
                _check_cancelled()
                job_store.update_job(
                    job_id,
                    status='segmenting',
                    progress_pct=86,
                    message='Phát hiện mask 3 mm bị vỡ hình học, đang tự động tinh chỉnh độ phân giải cao 1.5 mm...',
                )
                refine_kwargs = dict(seg_kwargs)
                refine_kwargs['fast'] = False
                refine_kwargs.pop('job_store', None)
                try:
                    refined_mask_path = _run_totalsegmentator(
                        localize_input,
                        work_dir / 'localization_15mm',
                        settings,
                        **refine_kwargs,
                    )
                    _check_cancelled()
                    refined_mask_img = sitk.ReadImage(str(refined_mask_path))
                    if not same_geometry(ct_img, refined_mask_img):
                        raise RuntimeError('Mask 1.5 mm mới không khớp hình học CT đã chọn.')
                    refined_diag = run_morphometry_and_classification(
                        refined_mask_path,
                        ct_img,
                        patient_id=anonymized_id,
                        inference_engine=inference_engine,
                        prototype_bank=prototype_bank,
                        sequence_context_engine=sequence_context_engine,
                        enable_sequence_context=enable_sequence_context,
                    )
                    if refined_diag.get('ranked_vertebrae'):
                        effective_mask_path = refined_mask_path
                        mask_img = refined_mask_img
                        diag_res = refined_diag
                        seg_mode = 'fast_3mm_refined_1.5mm'
                        mask_refined_15mm = True
                        pred_report = _persist_mpr_artifacts(job_dir, ct_img, mask_img, effective_mask_path)
                        if same_geometry(ct_img, mask_img):
                            mask_img.CopyInformation(ct_img)
                            render_preview(ct_img, mask_img, mpr_path)
                    else:
                        mask_refine_fallback_reason = (
                            'EmptyRefinedDiagnosis: Không phân tích được đốt sống nào trên mask 1.5 mm.'
                        )
                        logger.warning(
                            'Job %s 1.5mm refine produced empty ranked_vertebrae; keeping fast_3mm results.',
                            job_id,
                        )
                except JobCancelledError:
                    raise
                except Exception as refine_exc:
                    mask_refine_fallback_reason = f'{type(refine_exc).__name__}: {str(refine_exc)[:250]}'
                    logger.warning(
                        'Job %s auto-refine 1.5mm failed (%s); falling back to fast_3mm results.',
                        job_id,
                        mask_refine_fallback_reason,
                    )

        ranked = diag_res.get('ranked_vertebrae') or []
        if not ranked:
            raise ValueError('Không trích xuất được đốt sống hợp lệ trong ảnh CT.')

        top1 = ranked[0]
        top2_levels = [str(v['level']) for v in ranked[:2]]
        summary = diag_res.get('patient_summary') or {}

        display_series = (
            f'{input_kind}'
            if not resolved_uid
            else f'axial_{slices_count}sl'
        )
        diag_payload: dict[str, Any] = {
            'job_id': job_id,
            'patient_id': anonymized_id,
            'patient_name': (
                patient_name.strip()[:120]
                if patient_name and patient_name.strip()
                else None
            ),
            'slug': job_id,
            'category': source_category,
            'series_uid': display_series,
            'slices': int(slices_count),
            'mask_path': 'vertebrae.nii.gz',
            'has_data': True,
            'has_3pillar_fusion': True,
            'evaluation_mode': 'web_hybrid_demo',
            'segmentation_mode': seg_mode,
            'mask_refined_15mm': mask_refined_15mm,
            'mask_refine_reasons': mask_refine_reasons,
            'mask_refine_fallback_reason': mask_refine_fallback_reason,
            'top1_level': top1['level'],
            'top1_class': top1['predicted_class'],
            'top1_confidence': top1['confidence'],
            'top2_levels': top2_levels,
            'patient_summary': summary,
            'ranked_vertebrae': ranked,
            'all_vertebrae': pred_report.get('predictions', []),
            'localization_warnings': pred_report.get('warnings', []),
            'doctor_confirmed_class': None,
            'doctor_note': '',
            'confirmed_at': None,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }

        ensure_localization_scores(diag_payload)
        diag_file = job_dir / 'diagnosis_result.json'
        _write_json_atomic(diag_file, diag_payload)
        _export_web_patient_report(diag_payload, job_dir)

        _check_cancelled()
        _cleanup_scratch()
        job_store.update_job(
            job_id,
            status='completed',
            progress_pct=100,
            message='Hoàn tất chẩn đoán và xuất báo cáo.',
            result_path=str(diag_file),
            error=None,
        )
        return diag_payload

    except JobCancelledError as exc:
        logger.info('Job %s cancelled: %s', job_id, exc)
        job_store.update_job(
            job_id,
            status='cancelled',
            message='Đã hủy theo yêu cầu người dùng.',
            error=str(exc),
        )
        return None
    except Exception as exc:
        logger.exception('Job %s failed: %s', job_id, exc)
        job_store.update_job(
            job_id,
            status='failed',
            message='Xử lý chẩn đoán thất bại.',
            error=str(exc),
        )
        raise
    finally:
        if process_registry is not None:
            process_registry.cleanup(job_id)
        _cleanup_scratch()


def normalize_aospine_class(raw_class: str | None) -> str | None:
    """Validate and normalize an AO Spine class string, or return None to clear override."""
    if raw_class is None:
        return None
    cleaned = str(raw_class).strip()
    if not cleaned:
        return None
    canonical = _CANONICAL_CLASS_MAP.get(cleaned.lower())
    if canonical is None:
        raise ValueError(
            f'Invalid AO Spine class: {raw_class!r}. Allowed: {ALLOWED_AOSPINE_CLASSES}'
        )
    return canonical


def confirm_job_diagnosis(
    job_dir: Path,
    *,
    doctor_confirmed_class: str | None,
    doctor_note: str | None = None,
) -> dict[str, Any]:
    """Persist doctor_confirmed_class into diagnosis_result.json and regenerate patient_report.html."""
    diag_file = Path(job_dir) / 'diagnosis_result.json'
    if not diag_file.is_file():
        raise FileNotFoundError('Diagnosis result not found for this job.')

    normalized = normalize_aospine_class(doctor_confirmed_class)
    payload = json.loads(diag_file.read_text(encoding='utf-8'))
    payload['doctor_confirmed_class'] = normalized
    payload['doctor_note'] = (doctor_note or '').strip()
    payload['confirmed_at'] = (
        datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        if normalized is not None
        else None
    )

    ensure_localization_scores(payload)
    _write_json_atomic(diag_file, payload)
    _export_web_patient_report(payload, Path(job_dir))
    return payload
