"""FastAPI application for the Spinal CT Web Hybrid Demo backend."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import shutil
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spinal_ct.morphometry import (
    get_aospine_inference_engine,
    get_aospine_prototype_bank,
)
from web.backend.body_editor import (
    _UNSET as _BODY_UNSET,
    auto_populate_vertebra,
    build_vertebra_export_zip,
    detect_vertebra_blobs,
    evict_stale_body_sessions,
    get_vertebra_session_payload,
    measure_vertebra_mc,
    recompute_vertebra_session,
    update_vertebra_plane,
    validate_vertebra_level,
)
from web.backend.config import Settings, get_settings
from web.backend.job_store import JobStore
from web.backend.pipeline import (
    JobProcessRegistry,
    confirm_job_diagnosis,
    ensure_localization_scores,
    inspect_extracted_dir,
    inspect_upload_series,
    list_demo_samples,
    read_mpr_metadata,
    read_mpr_slice_gzip,
    resolve_demo_sample,
    run_diagnosis_job,
)

_SAFE_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_ALLOWED_JOB_FILES = {
    'mpr_preview.png': 'image/png',
    'patient_report.html': 'text/html; charset=utf-8',
}
_CHUNK_COPY_SIZE = 4 * 1024 * 1024


class UploadInitRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    mode: Literal['file', 'folder'] = 'file'
    total_size: int | None = Field(default=None, ge=1)
    total_chunks: int | None = Field(default=None, ge=1, le=10000)
    total_files: int | None = Field(default=None, ge=1, le=20000)


class UploadInspectRequest(BaseModel):
    sha256: str | None = Field(default=None, max_length=128)


class UploadCompleteRequest(BaseModel):
    case_label: str | None = Field(default=None, max_length=80)
    patient_name: str | None = Field(default=None, max_length=120)
    sha256: str | None = Field(default=None, max_length=128)
    fast: bool | None = None
    series_uid: str | None = Field(default=None, max_length=160)


class ConfirmDiagnosisRequest(BaseModel):
    doctor_confirmed_class: str | None = Field(default=None, max_length=32)
    doctor_note: str | None = Field(default=None, max_length=500)


class BodyPlaneRequest(BaseModel):
    offset_mm: float = Field(default=0.0, ge=-80.0, le=80.0)
    yaw_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    tilt_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    auto_populate: bool = True


class BodyRecomputeRequest(BaseModel):
    mask_b64: str | None = None
    landmarks: list[list[float]] | None = None
    age_group: str | None = None
    reviewed: bool | None = None
    doctor_confirmed_class: str | None = None


class BodyMcRequest(BaseModel):
    samples: int = Field(default=100_000, ge=100, le=10_000_000)
    seed: int = Field(default=42, ge=0)


class BodyBlobsRequest(BaseModel):
    min_sigma_mm: float = Field(default=2.0, gt=0.0, le=50.0)
    max_sigma_mm: float = Field(default=12.0, gt=0.0, le=100.0)
    threshold: float = Field(default=0.03, gt=0.0, le=1.0)
    scales: int = Field(default=8, ge=2, le=32)
    max_candidates: int = Field(default=30, ge=1, le=100)


def _validate_safe_id(value: str, field_name: str = 'id') -> str:
    if not _SAFE_ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f'Invalid {field_name}.')
    return value


def _validate_upload_filename(filename: str) -> str:
    raw = str(filename or '').strip()
    if (
        not raw
        or '\x00' in raw
        or '/' in raw
        or '\\' in raw
        or '..' in raw
        or ':' in raw
    ):
        raise HTTPException(status_code=400, detail='Invalid upload filename.')

    lower = raw.lower()
    if not (lower.endswith('.zip') or lower.endswith('.nii.gz') or lower.endswith('.nii')):
        raise HTTPException(
            status_code=400,
            detail='Unsupported file type. Expected .zip, .nii.gz, or .nii.',
        )
    return raw


def _validate_folder_name(name: str) -> str:
    raw = str(name or '').strip()
    if (
        not raw
        or '\x00' in raw
        or '/' in raw
        or '\\' in raw
        or '..' in raw
        or ':' in raw
    ):
        raise HTTPException(status_code=400, detail='Invalid folder name.')
    return raw[:255]


_OS_JUNK_NAMES = frozenset({'.ds_store', 'thumbs.db', 'desktop.ini'})


def _validate_relative_upload_path(rel_path: str) -> Path | None:
    raw = str(rel_path or '').strip().replace('\\', '/')
    while raw.startswith('./'):
        raw = raw[2:]
    if not raw or '\x00' in raw or raw.startswith('/') or re.match(r'^[A-Za-z]:', raw):
        raise HTTPException(status_code=400, detail='Unsafe relative upload path.')
    parts = raw.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise HTTPException(status_code=400, detail='Unsafe relative upload path.')
    if '__MACOSX' in parts or parts[-1].startswith('._') or parts[-1].lower() in _OS_JUNK_NAMES:
        return None
    return Path(*parts)


def _resolve_upload_session(storage_dir: Path, upload_id: str) -> tuple[Path, dict[str, Any]]:
    _validate_safe_id(upload_id, 'upload_id')
    uploads_root = (storage_dir / '_uploads').resolve()
    upload_dir = (uploads_root / upload_id).resolve()
    meta_file = upload_dir / 'meta.json'
    if not upload_dir.is_relative_to(uploads_root) or not meta_file.is_file():
        raise HTTPException(status_code=404, detail='Upload session not found.')
    return upload_dir, json.loads(meta_file.read_text(encoding='utf-8'))


def _require_job(store: JobStore, job_id: str) -> dict[str, Any]:
    _validate_safe_id(job_id, 'job_id')
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail='Job not found.')
    return job


def _public_job_view(
    job: dict[str, Any],
    storage_dir: Path | None = None,
) -> dict[str, Any]:
    job_id = job['job_id']
    completed = job['status'] == 'completed'
    files: dict[str, str] | None = None
    mpr_ready = False
    if storage_dir is not None:
        job_dir = storage_dir / job_id
        mpr_ready = (job_dir / 'ct_hu.npy').is_file() and (job_dir / 'ct_meta.json').is_file()
    if completed:
        files = {}
        if storage_dir is None or (storage_dir / job_id / 'mpr_preview.png').is_file():
            files['mpr_preview'] = f'/api/jobs/{job_id}/files/mpr_preview.png'
        if storage_dir is None or (storage_dir / job_id / 'patient_report.html').is_file():
            files['patient_report'] = f'/api/jobs/{job_id}/files/patient_report.html'
    case_label = str(job.get('case_label') or '').strip() or f'Ca CT #{job_id[:8]}'
    return {
        'job_id': job_id,
        'case_label': case_label,
        'patient_name': job.get('patient_name') or None,
        'status': job['status'],
        'progress_pct': job['progress_pct'],
        'message': job['message'],
        'created_at': job['created_at'],
        'result_ready': completed,
        'mpr_ready': mpr_ready,
        'error': job['error'],
        'files': files,
    }


def _assemble_chunks_to_file(
    upload_dir: Path,
    meta: dict[str, Any],
    dest_path: Path,
    expected_sha256: str | None = None,
) -> str:
    expected_chunks = meta.get('total_chunks')
    if expected_chunks is not None:
        chunk_paths = [upload_dir / f'chunk_{idx:06d}.part' for idx in range(int(expected_chunks))]
        missing = [idx for idx, p in enumerate(chunk_paths) if not p.is_file()]
        if missing:
            raise HTTPException(status_code=400, detail=f'Missing chunks: {missing}')
    else:
        existing = sorted(upload_dir.glob('chunk_*.part'))
        if not existing:
            raise HTTPException(status_code=400, detail='No chunks uploaded.')
        chunk_paths = [upload_dir / f'chunk_{idx:06d}.part' for idx in range(len(existing))]
        if any(not p.is_file() for p in chunk_paths):
            raise HTTPException(status_code=400, detail='Chunk sequence has gaps.')

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with dest_path.open('wb') as dst:
        for part_path in chunk_paths:
            with part_path.open('rb') as src:
                while True:
                    buf = src.read(_CHUNK_COPY_SIZE)
                    if not buf:
                        break
                    digest.update(buf)
                    dst.write(buf)

    actual_sha256 = digest.hexdigest().lower()
    if expected_sha256 and actual_sha256 != expected_sha256.strip().lower():
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail='Uploaded file SHA-256 mismatch.')

    for part_path in chunk_paths:
        part_path.unlink(missing_ok=True)
    return actual_sha256


def _cleanup_expired(store: JobStore, st: Settings) -> int:
    removed = store.cleanup_expired_jobs(st.job_ttl_hours, st.storage_dir)
    if removed > 0:
        evict_stale_body_sessions()
    return removed


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_settings = getattr(application.state, 'settings', settings)
        active_settings.storage_dir.mkdir(parents=True, exist_ok=True)
        store = JobStore(active_settings.storage_dir / 'jobs.db')
        _cleanup_expired(store, active_settings)

        application.state.settings = active_settings
        application.state.job_store = store
        application.state.process_registry = JobProcessRegistry()
        application.state.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix='ct-diagnosis',
        )
        application.state.inference_engine = get_aospine_inference_engine()
        application.state.prototype_bank = get_aospine_prototype_bank()
        try:
            yield
        finally:
            application.state.executor.shutdown(wait=True, cancel_futures=False)

    application = FastAPI(
        title='Spinal CT Hybrid Demo API',
        version='1.0.0',
        lifespan=lifespan,
    )
    application.state.settings = settings

    allow_wildcard = '*' in settings.cors_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=['*'] if allow_wildcard else settings.cors_origins,
        allow_credentials=not allow_wildcard,
        allow_methods=['*'],
        allow_headers=['*'],
        expose_headers=[
            'X-Slice-Width',
            'X-Slice-Height',
            'X-Pixel-Spacing-X-Mm',
            'X-Pixel-Spacing-Y-Mm',
            'X-Has-Mask',
            'Content-Disposition',
        ],
    )

    def _get_settings(request: Request) -> Settings:
        return getattr(request.app.state, 'settings', settings)

    def _get_store(request: Request) -> JobStore:
        store = getattr(request.app.state, 'job_store', None)
        if store is None:
            st = _get_settings(request)
            store = JobStore(st.storage_dir / 'jobs.db')
            request.app.state.job_store = store
        return store

    def _get_registry(request: Request) -> JobProcessRegistry:
        reg = getattr(request.app.state, 'process_registry', None)
        if reg is None:
            reg = JobProcessRegistry()
            request.app.state.process_registry = reg
        return reg

    def _get_executor(request: Request) -> ThreadPoolExecutor:
        ex = getattr(request.app.state, 'executor', None)
        if ex is None:
            ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ct-diagnosis')
            request.app.state.executor = ex
        return ex

    def require_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> None:
        st = _get_settings(request)
        if not st.demo_api_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, st.demo_api_key):
            raise HTTPException(status_code=401, detail='Invalid or missing X-API-Key.')

    @application.get('/api/health')
    def health_check(request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        engine = getattr(request.app.state, 'inference_engine', None)
        if engine is None:
            engine_mode = 'none'
        elif getattr(engine, 'is_ensemble', False) is True:
            engine_mode = 'ensemble_5fold'
        else:
            engine_mode = 'single_best'
        return {
            'status': 'ok',
            'totalseg_available': st.totalseg_bin.is_file(),
            'model_loaded': engine is not None,
            'inference_engine_mode': engine_mode,
            'prototype_bank_loaded': getattr(request.app.state, 'prototype_bank', None) is not None,
            'api_key_required': bool(st.demo_api_key),
            'job_ttl_hours': st.job_ttl_hours,
        }

    protected = APIRouter(dependencies=[Depends(require_api_key)])

    @protected.post('/api/uploads/init')
    def init_upload(body: UploadInitRequest, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        _cleanup_expired(_get_store(request), st)
        if body.mode == 'folder':
            safe_name = _validate_folder_name(body.filename)
        else:
            safe_name = _validate_upload_filename(body.filename)
        upload_id = uuid4().hex
        upload_dir = st.storage_dir / '_uploads' / upload_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        if body.mode == 'folder':
            (upload_dir / 'extracted').mkdir(parents=True, exist_ok=True)
        meta = {
            'upload_id': upload_id,
            'filename': safe_name,
            'mode': body.mode,
            'total_size': body.total_size,
            'total_chunks': body.total_chunks,
            'total_files': body.total_files,
            'created_at': datetime.now(timezone.utc).isoformat(),
        }
        (upload_dir / 'meta.json').write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        return {
            'upload_id': upload_id,
            'filename': safe_name,
            'mode': body.mode,
            'total_chunks': body.total_chunks,
            'total_files': body.total_files,
        }

    @protected.post('/api/uploads/{upload_id}/files')
    async def upload_folder_files(
        upload_id: str,
        request: Request,
    ) -> dict[str, Any]:
        st = _get_settings(request)
        upload_dir, meta = _resolve_upload_session(st.storage_dir, upload_id)
        if meta.get('mode') != 'folder':
            raise HTTPException(status_code=400, detail='Upload session is not in folder mode.')

        extract_root = (upload_dir / 'extracted').resolve()
        extract_root.mkdir(parents=True, exist_ok=True)

        form = await request.form(max_files=5000, max_fields=10000)
        file_items: list[Any] = []
        written_count = 0
        total_bytes = 0
        try:
            raw_files = form.getlist('files') if hasattr(form, 'getlist') else []
            file_items = [item for item in raw_files if hasattr(item, 'read')]
            if not file_items:
                for val in form.values():
                    if hasattr(val, 'read'):
                        file_items.append(val)
            if not file_items:
                raise HTTPException(status_code=400, detail='No files provided in multipart upload.')

            raw_paths = [str(p) for p in form.getlist('paths')] if hasattr(form, 'getlist') else []
            for idx, item in enumerate(file_items):
                rel_raw = raw_paths[idx] if idx < len(raw_paths) else (getattr(item, 'filename', '') or '')
                rel_path = _validate_relative_upload_path(rel_raw)
                if rel_path is None:
                    continue
                target = (extract_root / rel_path).resolve()
                if target == extract_root or not target.is_relative_to(extract_root):
                    raise HTTPException(status_code=400, detail='Unsafe relative upload path.')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('wb') as dst:
                    while True:
                        buf = await item.read(_CHUNK_COPY_SIZE)
                        if not buf:
                            break
                        dst.write(buf)
                        total_bytes += len(buf)
                written_count += 1
        finally:
            for item in file_items:
                if hasattr(item, 'close'):
                    await item.close()
            await form.close()

        return {
            'upload_id': upload_id,
            'files_written': written_count,
            'bytes_written': total_bytes,
        }

    @protected.put('/api/uploads/{upload_id}/chunk/{chunk_index}')
    async def upload_chunk(
        upload_id: str,
        chunk_index: int,
        request: Request,
    ) -> dict[str, Any]:
        st = _get_settings(request)
        upload_dir, meta = _resolve_upload_session(st.storage_dir, upload_id)
        total_chunks = meta.get('total_chunks')
        if chunk_index < 0 or (total_chunks is not None and chunk_index >= int(total_chunks)):
            raise HTTPException(status_code=400, detail='Invalid chunk_index.')

        content_type = request.headers.get('content-type', '').lower()
        if 'multipart/form-data' in content_type:
            form = await request.form()
            file_item = None
            try:
                file_item = form.get('file') or form.get('chunk')
                if file_item is None:
                    for val in form.values():
                        if hasattr(val, 'read'):
                            file_item = val
                            break
                if file_item is None or not hasattr(file_item, 'read'):
                    raise HTTPException(status_code=400, detail='Missing file field in multipart chunk.')
                data = await file_item.read()
            finally:
                if file_item is not None and hasattr(file_item, 'close'):
                    await file_item.close()
                await form.close()
        else:
            data = await request.body()

        if not data:
            raise HTTPException(status_code=400, detail='Chunk body must not be empty.')

        part_path = upload_dir / f'chunk_{chunk_index:06d}.part'
        tmp_part = upload_dir / f'chunk_{chunk_index:06d}.tmp'
        tmp_part.write_bytes(data)
        tmp_part.replace(part_path)

        return {
            'upload_id': upload_id,
            'chunk_index': chunk_index,
            'bytes_written': len(data),
        }

    @protected.post('/api/uploads/{upload_id}/inspect-series')
    def inspect_upload(
        upload_id: str,
        request: Request,
        body: UploadInspectRequest | None = None,
    ) -> dict[str, Any]:
        st = _get_settings(request)
        upload_dir, meta = _resolve_upload_session(st.storage_dir, upload_id)
        inspect_file = upload_dir / 'inspect.json'
        if inspect_file.is_file():
            cached = json.loads(inspect_file.read_text(encoding='utf-8'))
            if body and body.sha256 and cached.get('sha256', '').lower() != body.sha256.strip().lower():
                raise HTTPException(status_code=400, detail='Uploaded file SHA-256 mismatch.')
            return {
                'upload_id': upload_id,
                'kind': cached.get('kind', 'nifti'),
                'series': cached.get('series', []),
                'recommended_uid': cached.get('recommended_uid'),
            }

        if meta.get('mode') == 'folder':
            extract_dir = upload_dir / 'extracted'
            if not extract_dir.is_dir() or not any(p.is_file() for p in extract_dir.rglob('*')):
                raise HTTPException(status_code=400, detail='No files uploaded in folder session.')
            try:
                info = inspect_extracted_dir(
                    extract_dir,
                    dicom_kind='dicom_folder',
                    nifti_kind='nifti_folder',
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            cached_payload = {
                'upload_id': upload_id,
                'kind': info['kind'],
                'series': info['series'],
                'recommended_uid': info['recommended_uid'],
                'sha256': '',
            }
            inspect_file.write_text(
                json.dumps(cached_payload, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )
            return {
                'upload_id': upload_id,
                'kind': info['kind'],
                'series': info['series'],
                'recommended_uid': info['recommended_uid'],
            }

        safe_name = _validate_upload_filename(meta['filename'])
        assembled_path = upload_dir / '_assembled' / safe_name
        actual_sha256 = _assemble_chunks_to_file(
            upload_dir,
            meta,
            assembled_path,
            expected_sha256=(body.sha256 if body else None),
        )
        extract_dir = upload_dir / 'extracted'
        try:
            info = inspect_upload_series(assembled_path, extract_dir)
        except ValueError as exc:
            shutil.rmtree(upload_dir / '_assembled', ignore_errors=True)
            shutil.rmtree(extract_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if safe_name.lower().endswith('.zip'):
            shutil.rmtree(upload_dir / '_assembled', ignore_errors=True)

        cached_payload = {
            'upload_id': upload_id,
            'kind': info['kind'],
            'series': info['series'],
            'recommended_uid': info['recommended_uid'],
            'sha256': actual_sha256,
        }
        inspect_file.write_text(
            json.dumps(cached_payload, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        return {
            'upload_id': upload_id,
            'kind': info['kind'],
            'series': info['series'],
            'recommended_uid': info['recommended_uid'],
        }

    @protected.post('/api/uploads/{upload_id}/complete')
    def complete_upload(
        upload_id: str,
        request: Request,
        body: UploadCompleteRequest | None = None,
    ) -> dict[str, Any]:
        st = _get_settings(request)
        store = _get_store(request)
        executor = _get_executor(request)
        registry = _get_registry(request)
        upload_dir, meta = _resolve_upload_session(st.storage_dir, upload_id)
        is_folder_mode = meta.get('mode') == 'folder'

        job_id = uuid4().hex
        job_dir = st.storage_dir / job_id
        input_dir = job_dir / '_input'
        input_dir.mkdir(parents=True, exist_ok=True)
        preextracted_dir: Path | None = None

        inspect_file = upload_dir / 'inspect.json'
        try:
            if is_folder_mode:
                _validate_folder_name(meta['filename'])
                extracted_src = upload_dir / 'extracted'
                if not extracted_src.is_dir() or not any(p.is_file() for p in extracted_src.rglob('*')):
                    raise HTTPException(status_code=400, detail='No files uploaded in folder session.')
                preextracted_dir = job_dir / '_extracted'
                shutil.move(str(extracted_src), str(preextracted_dir))
                assembled_path = preextracted_dir
            else:
                safe_name = _validate_upload_filename(meta['filename'])
                assembled_path = input_dir / safe_name
                if inspect_file.is_file():
                    cached = json.loads(inspect_file.read_text(encoding='utf-8'))
                    if body and body.sha256 and cached.get('sha256', '').lower() != body.sha256.strip().lower():
                        raise HTTPException(status_code=400, detail='Uploaded file SHA-256 mismatch.')
                    extracted_src = upload_dir / 'extracted'
                    assembled_src = upload_dir / '_assembled' / safe_name
                    if extracted_src.is_dir():
                        preextracted_dir = job_dir / '_extracted'
                        shutil.move(str(extracted_src), str(preextracted_dir))
                    elif assembled_src.is_file():
                        shutil.move(str(assembled_src), str(assembled_path))
                    else:
                        raise HTTPException(status_code=400, detail='Upload session data is missing.')
                else:
                    _assemble_chunks_to_file(
                        upload_dir,
                        meta,
                        assembled_path,
                        expected_sha256=(body.sha256 if body else None),
                    )
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        shutil.rmtree(upload_dir, ignore_errors=True)
        safe_label = (
            body.case_label.strip()
            if body and body.case_label and body.case_label.strip()
            else f'Ca CT #{job_id[:8]}'
        )
        safe_patient_name = (
            body.patient_name.strip()[:120]
            if body and body.patient_name and body.patient_name.strip()
            else ''
        )
        job = store.create_job(
            job_id,
            status='queued',
            progress_pct=0,
            message='Đã ghép tệp hoàn chỉnh, đang chờ xử lý...',
            case_label=safe_label,
            patient_name=safe_patient_name,
        )
        series_uid = (
            body.series_uid.strip()
            if body and body.series_uid and body.series_uid.strip()
            else None
        )
        executor.submit(
            run_diagnosis_job,
            job_id=job_id,
            input_path=assembled_path,
            job_store=store,
            settings=st,
            inference_engine=getattr(request.app.state, 'inference_engine', None),
            prototype_bank=getattr(request.app.state, 'prototype_bank', None),
            series_uid=series_uid,
            case_label=safe_label,
            patient_name=safe_patient_name or None,
            source_category='Web Upload',
            cleanup_input_file=True,
            fast=(body.fast if body else None),
            preextracted_dir=preextracted_dir,
            process_registry=registry,
        )
        return _public_job_view(job, st.storage_dir)

    @protected.get('/api/samples')
    def get_samples(request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        return {
            'samples': list_demo_samples(st.demo_samples_file, repo_root=st.repo_root),
        }

    @protected.post('/api/samples/{sample_id}/run')
    def run_sample(sample_id: str, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        store = _get_store(request)
        _cleanup_expired(store, st)
        executor = _get_executor(request)
        registry = _get_registry(request)
        _validate_safe_id(sample_id, 'sample_id')

        sample = resolve_demo_sample(
            sample_id,
            st.demo_samples_file,
            repo_root=st.repo_root,
        )
        if sample is None:
            raise HTTPException(status_code=404, detail='Demo sample not found.')

        ct_path = sample.get('ct_path')
        mask_path = sample.get('mask_path')
        if not ct_path or not ct_path.exists() or not mask_path or not mask_path.is_file():
            raise HTTPException(status_code=404, detail='Demo sample assets are unavailable on server.')

        job_id = uuid4().hex
        job = store.create_job(
            job_id,
            status='queued',
            progress_pct=0,
            message='Đã xếp hàng chạy ca mẫu ẩn danh...',
            case_label=sample['title'],
        )
        executor.submit(
            run_diagnosis_job,
            job_id=job_id,
            input_path=ct_path,
            job_store=store,
            settings=st,
            inference_engine=getattr(request.app.state, 'inference_engine', None),
            prototype_bank=getattr(request.app.state, 'prototype_bank', None),
            mask_path=mask_path,
            series_uid=sample.get('series_uid'),
            case_label=sample['title'],
            source_category='Demo Sample',
            cleanup_input_file=False,
            process_registry=registry,
        )
        return _public_job_view(job, st.storage_dir)

    @protected.get('/api/jobs')
    def list_jobs(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        st = _get_settings(request)
        store = _get_store(request)
        _cleanup_expired(store, st)
        jobs = store.list_jobs(limit=limit)
        return {'jobs': [_public_job_view(job, st.storage_dir) for job in jobs]}

    @protected.get('/api/jobs/{job_id}')
    def get_job_status(job_id: str, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        return _public_job_view(job, st.storage_dir)

    @protected.post('/api/jobs/{job_id}/cancel')
    def cancel_job(job_id: str, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        store = _get_store(request)
        registry = _get_registry(request)
        job = _require_job(store, job_id)
        if job['status'] in ('completed', 'failed', 'cancelled'):
            return _public_job_view(job, st.storage_dir)
        registry.cancel(job_id)
        updated = store.update_job(
            job_id,
            status='cancelled',
            message='Người dùng đã hủy tác vụ.',
        )
        return _public_job_view(updated, st.storage_dir)

    @protected.get('/api/jobs/{job_id}/result')
    def get_job_result(job_id: str, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        if job['status'] == 'failed':
            raise HTTPException(status_code=400, detail=job['error'] or 'Diagnosis job failed.')
        if job['status'] == 'cancelled':
            raise HTTPException(status_code=409, detail='Job was cancelled.')
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='Job is not completed yet.')

        diag_path = Path(job['result_path']) if job.get('result_path') else (st.storage_dir / job_id / 'diagnosis_result.json')
        if not diag_path.is_file():
            raise HTTPException(status_code=404, detail='Diagnosis result file not found.')
        return ensure_localization_scores(json.loads(diag_path.read_text(encoding='utf-8')))

    @protected.get('/api/jobs/{job_id}/mpr/metadata')
    def get_mpr_metadata(job_id: str, request: Request) -> dict[str, Any]:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='MPR 3D data requires a completed job.')
        try:
            return read_mpr_metadata(st.storage_dir / job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @protected.get('/api/jobs/{job_id}/mpr/slice')
    def get_mpr_slice(
        job_id: str,
        request: Request,
        axis: str = Query(...),
        index: int = Query(..., ge=0),
    ) -> Response:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='MPR 3D data requires a completed job.')
        try:
            gz_bytes, headers = read_mpr_slice_gzip(st.storage_dir / job_id, axis, index)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=gz_bytes,
            media_type='application/octet-stream',
            headers=headers,
        )

    @protected.get('/api/jobs/{job_id}/files/{filename}')
    def get_job_file(job_id: str, filename: str, request: Request) -> FileResponse:
        if '..' in filename or '/' in filename or '\\' in filename:
            raise HTTPException(status_code=400, detail='Invalid filename.')
        media_type = _ALLOWED_JOB_FILES.get(filename)
        if media_type is None:
            raise HTTPException(status_code=403, detail='Requested file is not accessible.')

        st = _get_settings(request)
        _require_job(_get_store(request), job_id)

        job_dir = (st.storage_dir / job_id).resolve()
        file_path = (job_dir / filename).resolve()
        if not file_path.is_relative_to(job_dir) or not file_path.is_file():
            raise HTTPException(status_code=404, detail='File not found.')
        return FileResponse(path=str(file_path), media_type=media_type)

    @protected.post('/api/jobs/{job_id}/confirm')
    def confirm_diagnosis(
        job_id: str,
        body: ConfirmDiagnosisRequest,
        request: Request,
    ) -> dict[str, Any]:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='Cannot confirm an incomplete job.')

        job_dir = st.storage_dir / job_id
        try:
            updated = confirm_job_diagnosis(
                job_dir,
                doctor_confirmed_class=body.doctor_confirmed_class,
                doctor_note=body.doctor_note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            'status': 'confirmed',
            'job_id': job_id,
            'doctor_confirmed_class': updated.get('doctor_confirmed_class'),
            'doctor_note': updated.get('doctor_note'),
            'confirmed_at': updated.get('confirmed_at'),
            'diagnosis': updated,
        }

    def _prepare_body_context(
        request: Request,
        job_id: str,
        level: str,
    ) -> tuple[Path, str, Any, Any]:
        st = _get_settings(request)
        job = _require_job(_get_store(request), job_id)
        try:
            clean_level = validate_vertebra_level(level)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='Body measurement editor requires a completed job.')
        return (
            st.storage_dir / job_id,
            clean_level,
            getattr(request.app.state, 'inference_engine', None),
            getattr(request.app.state, 'prototype_bank', None),
        )

    def _call_body_op(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @protected.get('/api/jobs/{job_id}/vertebrae/{level}/session')
    def get_body_session(job_id: str, level: str, request: Request) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        return _call_body_op(
            get_vertebra_session_payload,
            job_dir,
            clean_level,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.post('/api/jobs/{job_id}/vertebrae/{level}/plane')
    def update_body_plane(
        job_id: str,
        level: str,
        body: BodyPlaneRequest,
        request: Request,
    ) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        return _call_body_op(
            update_vertebra_plane,
            job_dir,
            clean_level,
            offset_mm=body.offset_mm,
            yaw_deg=body.yaw_deg,
            tilt_deg=body.tilt_deg,
            auto_populate=body.auto_populate,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.post('/api/jobs/{job_id}/vertebrae/{level}/auto-populate')
    def auto_populate_body_session(job_id: str, level: str, request: Request) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        return _call_body_op(
            auto_populate_vertebra,
            job_dir,
            clean_level,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.post('/api/jobs/{job_id}/vertebrae/{level}/recompute')
    def recompute_body_session(
        job_id: str,
        level: str,
        body: BodyRecomputeRequest,
        request: Request,
    ) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        doc_cls = (
            body.doctor_confirmed_class
            if 'doctor_confirmed_class' in body.model_fields_set
            else _BODY_UNSET
        )
        return _call_body_op(
            recompute_vertebra_session,
            job_dir,
            clean_level,
            mask_b64=body.mask_b64,
            landmarks=body.landmarks,
            age_group=body.age_group,
            reviewed=body.reviewed,
            doctor_confirmed_class=doc_cls,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.post('/api/jobs/{job_id}/vertebrae/{level}/measure-mc')
    def measure_body_mc(
        job_id: str,
        level: str,
        body: BodyMcRequest,
        request: Request,
    ) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        return _call_body_op(
            measure_vertebra_mc,
            job_dir,
            clean_level,
            samples=body.samples,
            seed=body.seed,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.post('/api/jobs/{job_id}/vertebrae/{level}/blobs')
    def detect_body_blobs(
        job_id: str,
        level: str,
        body: BodyBlobsRequest,
        request: Request,
    ) -> dict[str, Any]:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        return _call_body_op(
            detect_vertebra_blobs,
            job_dir,
            clean_level,
            min_sigma_mm=body.min_sigma_mm,
            max_sigma_mm=body.max_sigma_mm,
            threshold=body.threshold,
            scales=body.scales,
            max_candidates=body.max_candidates,
            inference_engine=eng,
            prototype_bank=bank,
        )

    @protected.get('/api/jobs/{job_id}/vertebrae/{level}/export-zip')
    def export_body_zip(
        job_id: str,
        level: str,
        request: Request,
        samples: int | None = Query(default=None, ge=100, le=10_000_000),
        seed: int | None = Query(default=None, ge=0),
    ) -> Response:
        job_dir, clean_level, eng, bank = _prepare_body_context(request, job_id, level)
        zip_bytes, filename = _call_body_op(
            build_vertebra_export_zip,
            job_dir,
            clean_level,
            samples=samples,
            seed=seed,
            inference_engine=eng,
            prototype_bank=bank,
        )
        return Response(
            content=zip_bytes,
            media_type='application/zip',
            headers={'Content-Disposition': f'attachment; filename="{filename}"'},
        )

    application.include_router(protected)

    dist_dir = settings.resolved_frontend_dist_dir.resolve()
    index_file = dist_dir / 'index.html'
    if dist_dir.is_dir() and index_file.is_file():
        assets_dir = dist_dir / 'assets'
        if assets_dir.is_dir():
            application.mount(
                '/assets',
                StaticFiles(directory=str(assets_dir)),
                name='frontend-assets',
            )

        @application.get('/', include_in_schema=False)
        def serve_spa_root() -> FileResponse:
            return FileResponse(path=str(index_file), media_type='text/html; charset=utf-8')

        @application.get('/{full_path:path}', include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> FileResponse:
            normalized = full_path.lstrip('/')
            if (
                normalized == 'api'
                or normalized.startswith('api/')
                or normalized in ('docs', 'redoc', 'openapi.json')
                or normalized.startswith('docs/')
                or normalized.startswith('redoc/')
            ):
                raise HTTPException(status_code=404, detail='Not found.')

            if '..' in normalized or '\\' in normalized or '\x00' in normalized:
                raise HTTPException(status_code=400, detail='Invalid path.')

            if normalized:
                candidate = (dist_dir / normalized).resolve()
                if not candidate.is_relative_to(dist_dir):
                    raise HTTPException(status_code=400, detail='Invalid path.')
                if candidate.is_file():
                    return FileResponse(path=str(candidate))

            return FileResponse(path=str(index_file), media_type='text/html; charset=utf-8')

    return application


app = create_app()
