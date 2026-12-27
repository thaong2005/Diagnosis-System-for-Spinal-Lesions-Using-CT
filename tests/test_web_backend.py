"""Unit tests for the FastAPI Web Hybrid Demo backend (web/backend/)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import SimpleITK as sitk

from spinal_ct.localization import LEVELS
from web.backend.config import Settings
from web.backend.job_store import JobStore
from web.backend.main import create_app
from web.backend.pipeline import safe_extract_zip


def _make_synthetic_ct_and_mask(tmp_dir: Path) -> tuple[Path, Path]:
    """Create a minimal 3D CT .nii.gz and matching L1 vertebrae mask .nii.gz."""
    vol = np.full((32, 32, 32), -500.0, dtype=np.float32)
    vol[8:24, 10:22, 10:22] = 350.0
    ct_img = sitk.GetImageFromArray(vol)
    ct_img.SetSpacing((1.0, 1.0, 2.0))
    ct_img.SetOrigin((0.0, 0.0, 0.0))
    ct_path = tmp_dir / 'synthetic_ct.nii.gz'
    sitk.WriteImage(ct_img, str(ct_path))

    lbl = np.zeros((32, 32, 32), dtype=np.uint8)
    lbl[10:22, 11:21, 11:21] = LEVELS.index('L1') + 1
    mask_img = sitk.GetImageFromArray(lbl)
    mask_img.CopyInformation(ct_img)
    mask_path = tmp_dir / 'vertebrae.nii.gz'
    sitk.WriteImage(mask_img, str(mask_path))
    return ct_path, mask_path


def _fake_diagnosis_result(level: str = 'L1', pred_class: str = 'A1') -> dict:
    """Return a realistic 3-pillar ranked_vertebrae + patient_summary payload."""
    entry = {
        'level': level,
        'rank': 1,
        'predicted_class': pred_class,
        'secondary_subtype': None,
        'confidence': 0.88,
        'lesion_severity_score': 0.42,
        'localization_score': 0.48,
        'is_indeterminate': False,
        'modifiers': [],
        'clinical_rationale_vi': f'{level} - Xẹp lún bờ trước nhẹ, tường sau nguyên vẹn ({pred_class}).',
        'raw_metrics': {
            'delta_posterior_mm': 0.4,
            'isp_ratio': 1.02,
            'translation_mm': 0.3,
            'relative_collapse_ratio': 0.74,
            'ha_hp_ratio': 0.73,
            'hm_hp_ratio': 0.82,
        },
        'concept_probs': {
            'p_fracture': 0.91,
            'p_pw': 0.12,
            'p_post_tb': 0.08,
            'p_trans': 0.05,
        },
        'fusion_diagnostics': {
            'prototype_result': {'p_anomaly': 0.72, 'predicted_class': pred_class},
            'raw_p_dl': {'p_fracture': 0.85, 'p_pw': 0.10, 'p_post_tb': 0.05, 'p_trans': 0.02},
            'triggered_guards': ['Intact Wall Guard'],
        },
    }
    return {
        'ranked_vertebrae': [entry],
        'patient_summary': {
            'primary_lesion_level': level,
            'primary_aospine_class': pred_class,
            'confidence': 0.88,
            'severity_score': 0.42,
            'localization_score': 0.48,
            'secondary_subtype': None,
            'top2_levels': [level],
            'has_surgical_instability': pred_class in ('C', 'B3', 'B2', 'A4'),
            'modifiers': [],
            'is_indeterminate': False,
            'clinical_rationale_vi': entry['clinical_rationale_vi'],
        },
    }


def _build_dicom_zip_bytes(num_axial_slices: int = 22) -> bytes:
    """Build an in-memory ZIP containing a valid axial CT series and a smaller sagittal series."""
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        axial_uid = generate_uid()
        sag_uid = generate_uid()

        for uid, n_slices, orient, prefix in [
            (axial_uid, num_axial_slices, [1, 0, 0, 0, 1, 0], 'ax'),
            (sag_uid, 6, [0, 1, 0, 0, 0, 1], 'sag'),
        ]:
            for idx in range(n_slices):
                meta = FileMetaDataset()
                meta.MediaStorageSOPClassUID = CTImageStorage
                meta.MediaStorageSOPInstanceUID = generate_uid()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                p = root / f'{prefix}_{idx:03d}.dcm'
                ds = FileDataset(str(p), {}, file_meta=meta, preamble=b'\0' * 128)
                ds.SOPClassUID = meta.MediaStorageSOPClassUID
                ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
                ds.SeriesInstanceUID = uid
                ds.StudyInstanceUID = axial_uid
                ds.Modality = 'CT'
                ds.PatientName = 'Anonymous^Test'
                ds.ConvolutionKernel = 'BONEPLUS' if prefix == 'ax' else 'STANDARD'
                ds.Rows, ds.Columns = 8, 8
                ds.ImageOrientationPatient = orient
                ds.ImagePositionPatient = (
                    [0.0, 0.0, float(idx * 2.0)] if prefix == 'ax' else [float(idx * 2.0), 0.0, 0.0]
                )
                ds.PixelSpacing = [1.0, 1.0]
                ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
                ds.SamplesPerPixel = 1
                ds.PhotometricInterpretation = 'MONOCHROME2'
                ds.BitsAllocated = ds.BitsStored = 16
                ds.HighBit = 15
                ds.PixelRepresentation = 0
                ds.PixelData = np.full((8, 8), 1000, dtype=np.uint16).tobytes()
                ds.save_as(p, enforce_file_format=True)

        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for dcm in sorted(root.glob('*.dcm')):
                zf.write(dcm, arcname=f'study/{dcm.name}')
    return buf.getvalue()


class WebBackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.storage_dir = self.root / 'storage/jobs'
        self.samples_file = self.root / 'demo_samples.local.json'

    def _make_settings(
        self,
        *,
        demo_api_key: str | None = None,
        totalseg_bin: Path | None = None,
    ) -> Settings:
        return Settings(
            repo_root=self.root,
            totalseg_bin=totalseg_bin or (self.root / 'missing_totalseg.exe'),
            python_bin=Path('python.exe'),
            storage_dir=self.storage_dir,
            model_cache_dir=self.root / 'cache',
            demo_samples_file=self.samples_file,
            cors_origins=['http://localhost:5173'],
            demo_api_key=demo_api_key,
            job_ttl_hours=2.0,
        )

    def _wait_job_terminal(
        self,
        client: TestClient,
        job_id: str,
        headers: dict | None = None,
        timeout: float = 10.0,
    ) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp = client.get(f'/api/jobs/{job_id}', headers=headers or {})
            self.assertEqual(resp.status_code, 200, resp.text)
            data = resp.json()
            if data['status'] in ('completed', 'failed', 'cancelled'):
                return data
            time.sleep(0.05)
        self.fail(f'Job {job_id} did not finish within timeout')

    def test_health_endpoint_and_lifespan_preloads_models(self):
        fake_engine = MagicMock(name='engine')
        fake_bank = MagicMock(name='bank')
        settings = self._make_settings()
        app = create_app(settings)

        with patch('web.backend.main.get_aospine_inference_engine', return_value=fake_engine) as p_eng, \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=fake_bank) as p_bank:
            with TestClient(app) as client:
                resp = client.get('/api/health')
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body['status'], 'ok')
                self.assertTrue(body['model_loaded'])
                self.assertEqual(body['inference_engine_mode'], 'single_best')
                self.assertTrue(body['prototype_bank_loaded'])
                self.assertFalse(body['api_key_required'])
                self.assertEqual(body['job_ttl_hours'], 2.0)
                p_eng.assert_called_once()
                p_bank.assert_called_once()

                fake_engine.is_ensemble = True
                ens_body = client.get('/api/health').json()
                self.assertTrue(ens_body['model_loaded'])
                self.assertEqual(ens_body['inference_engine_mode'], 'ensemble_5fold')

                app.state.inference_engine = None
                none_body = client.get('/api/health').json()
                self.assertFalse(none_body['model_loaded'])
                self.assertEqual(none_body['inference_engine_mode'], 'none')

    def test_api_key_protection_blocks_unauthorized_and_allows_valid_key(self):
        settings = self._make_settings(demo_api_key='secret-demo-token')
        app = create_app(settings)

        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                # Health remains accessible without key
                health = client.get('/api/health')
                self.assertEqual(health.status_code, 200)
                self.assertTrue(health.json()['api_key_required'])

                # Protected endpoints reject missing or wrong key
                for method, url, kwargs in [
                    ('GET', '/api/samples', {}),
                    ('POST', '/api/uploads/init', {'json': {'filename': 'scan.nii.gz', 'total_chunks': 1}}),
                    ('GET', '/api/jobs/abc123', {}),
                    ('POST', '/api/jobs/abc123/confirm', {'json': {'doctor_confirmed_class': 'A1'}}),
                ]:
                    r_missing = client.request(method, url, **kwargs)
                    self.assertEqual(r_missing.status_code, 401, f'{method} {url} should require API key')
                    r_wrong = client.request(method, url, headers={'X-API-Key': 'wrong'}, **kwargs)
                    self.assertEqual(r_wrong.status_code, 401)

                # Valid key succeeds
                ok = client.get('/api/samples', headers={'X-API-Key': 'secret-demo-token'})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json(), {'samples': []})

    def test_sqlite_job_store_lifecycle_and_ttl_cleanup(self):
        db_path = self.storage_dir / 'jobs.db'
        store = JobStore(db_path)

        created = store.create_job('job-001')
        self.assertEqual(created['status'], 'queued')
        self.assertEqual(created['progress_pct'], 0)

        for status, pct, msg in [
            ('reading_ct', 15, 'Đọc CT'),
            ('segmenting', 50, 'Phân đoạn'),
            ('classifying', 80, 'Phân loại'),
            ('completed', 100, 'Hoàn tất'),
        ]:
            updated = store.update_job(
                'job-001',
                status=status,
                progress_pct=pct,
                message=msg,
                result_path=str(self.storage_dir / 'job-001/diagnosis_result.json') if status == 'completed' else None,
            )
            self.assertEqual(updated['status'], status)
            self.assertEqual(updated['progress_pct'], pct)

        failed = store.create_job('job-002')
        self.assertEqual(failed['status'], 'queued')
        store.update_job('job-002', status='failed', error='Sample failure')
        self.assertEqual(store.get_job('job-002')['error'], 'Sample failure')

        with self.assertRaises(ValueError):
            store.update_job('job-001', status='invalid_status')
        with self.assertRaises(KeyError):
            store.update_job('unknown-job', status='failed')

        # Test TTL cleanup removes expired job row and directory while preserving fresh jobs
        expired_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
        store.create_job('job-expired', created_at=expired_ts)
        expired_dir = self.storage_dir / 'job-expired'
        expired_dir.mkdir(parents=True, exist_ok=True)
        (expired_dir / 'dummy.txt').write_text('old', encoding='utf-8')

        fresh_dir = self.storage_dir / 'job-001'
        fresh_dir.mkdir(parents=True, exist_ok=True)

        removed = store.cleanup_expired_jobs(ttl_hours=2.0, storage_dir=self.storage_dir)
        self.assertEqual(removed, 1)
        self.assertIsNone(store.get_job('job-expired'))
        self.assertFalse(expired_dir.exists())
        self.assertIsNotNone(store.get_job('job-001'))
        self.assertTrue(fresh_dir.exists())

        # Proactive TTL cleanup on POST /api/uploads/init removes newly-expired jobs
        store.create_job('job-expired-2', created_at=expired_ts)
        app = create_app(self._make_settings())
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                # Re-insert expired job after lifespan startup cleanup, then trigger /uploads/init
                app.state.job_store.create_job('job-expired-3', created_at=expired_ts)
                init = client.post('/api/uploads/init', json={'filename': 'scan.nii.gz', 'total_chunks': 1})
                self.assertEqual(init.status_code, 200)
                self.assertIsNone(app.state.job_store.get_job('job-expired-3'))

    def test_chunked_upload_merges_three_parts_and_runs_diagnosis_and_confirm(self):
        ct_path, mask_path = _make_synthetic_ct_and_mask(self.root)
        raw_bytes = ct_path.read_bytes()
        expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        cut1 = len(raw_bytes) // 3
        cut2 = (2 * len(raw_bytes)) // 3
        chunks = [raw_bytes[:cut1], raw_bytes[cut1:cut2], raw_bytes[cut2:]]
        self.assertEqual(b''.join(chunks), raw_bytes)

        settings = self._make_settings()
        app = create_app(settings)

        def fake_seg(_localize_input, seg_out_dir, _settings, series_uid=None, fast=None):
            fake_seg.seen_fast = fast
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            out_mask.write_bytes(mask_path.read_bytes())
            return out_mask
        fake_seg.seen_fast = None

        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None), \
             patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg), \
             patch('web.backend.pipeline.run_morphometry_and_classification', return_value=_fake_diagnosis_result('L1', 'A1')):
            with TestClient(app) as client:
                init_resp = client.post(
                    '/api/uploads/init',
                    json={'filename': 'study.nii.gz', 'total_size': len(raw_bytes), 'total_chunks': 3},
                )
                self.assertEqual(init_resp.status_code, 200, init_resp.text)
                upload_id = init_resp.json()['upload_id']

                # Upload chunks 0 & 1 as raw binary, chunk 2 as multipart form-data
                r0 = client.put(f'/api/uploads/{upload_id}/chunk/0', content=chunks[0])
                r1 = client.put(f'/api/uploads/{upload_id}/chunk/1', content=chunks[1])
                r2 = client.put(
                    f'/api/uploads/{upload_id}/chunk/2',
                    files={'file': ('chunk2.bin', chunks[2], 'application/octet-stream')},
                )
                self.assertEqual(r0.status_code, 200)
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r2.status_code, 200)

                comp = client.post(
                    f'/api/uploads/{upload_id}/complete',
                    json={'case_label': 'Ca Upload 01', 'sha256': expected_sha256, 'fast': False},
                )
                self.assertEqual(comp.status_code, 200, comp.text)
                job_id = comp.json()['job_id']

                job_state = self._wait_job_terminal(client, job_id)
                self.assertEqual(job_state['status'], 'completed', job_state)
                self.assertEqual(job_state['progress_pct'], 100)
                self.assertTrue(job_state['result_ready'])
                self.assertFalse(fake_seg.seen_fast)
                self.assertIn('mpr_preview', job_state['files'])
                self.assertIn('patient_report', job_state['files'])

                # Fetch JSON diagnosis result
                res_resp = client.get(f'/api/jobs/{job_id}/result')
                self.assertEqual(res_resp.status_code, 200)
                res_json = res_resp.json()
                self.assertEqual(res_json['top1_level'], 'L1')
                self.assertEqual(res_json['top1_class'], 'A1')
                self.assertEqual(res_json['segmentation_mode'], 'detailed_1.5mm')
                self.assertIsNone(res_json['doctor_confirmed_class'])

                # Fetch MPR preview PNG & standalone base64-inlined HTML report
                png_resp = client.get(f'/api/jobs/{job_id}/files/mpr_preview.png')
                self.assertEqual(png_resp.status_code, 200)
                self.assertTrue(png_resp.content.startswith(b'\x89PNG'))

                html_resp = client.get(f'/api/jobs/{job_id}/files/patient_report.html')
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn('src="data:image/png;base64,', html_resp.text)
                self.assertNotIn('src="mpr_preview.png"', html_resp.text)
                self.assertIn('Ca Upload 01', html_resp.text)

                # Disallow non-whitelisted files & path traversal
                self.assertEqual(client.get(f'/api/jobs/{job_id}/files/diagnosis_result.json').status_code, 403)
                self.assertEqual(client.get(f'/api/jobs/{job_id}/files/..%5Cjobs.db').status_code, 400)
                self.assertIn(
                    client.get(f'/api/jobs/{job_id}/files/..%2Fjobs.db').status_code,
                    (400, 404),
                )

                # Confirm / override diagnosis class via /confirm endpoint
                bad_confirm = client.post(
                    f'/api/jobs/{job_id}/confirm',
                    json={'doctor_confirmed_class': 'Z99'},
                )
                self.assertEqual(bad_confirm.status_code, 422)

                confirm_resp = client.post(
                    f'/api/jobs/{job_id}/confirm',
                    json={'doctor_confirmed_class': 'a3', 'doctor_note': 'Vỡ tường sau nhẹ trên sagittal'},
                )
                self.assertEqual(confirm_resp.status_code, 200, confirm_resp.text)
                self.assertEqual(confirm_resp.json()['doctor_confirmed_class'], 'A3')

                updated_json = json.loads((self.storage_dir / job_id / 'diagnosis_result.json').read_text(encoding='utf-8'))
                self.assertEqual(updated_json['doctor_confirmed_class'], 'A3')
                self.assertEqual(updated_json['doctor_note'], 'Vỡ tường sau nhẹ trên sagittal')

                updated_html = client.get(f'/api/jobs/{job_id}/files/patient_report.html').text
                self.assertIn('Bác sĩ xác nhận', updated_html)
                self.assertIn('A3', updated_html)
                self.assertIn('Vỡ tường sau nhẹ trên sagittal', updated_html)
                self.assertIn('src="data:image/png;base64,', updated_html)
                self.assertNotIn('src="mpr_preview.png"', updated_html)

                # If mpr_preview.png is absent on disk, _public_job_view must omit its URL
                (self.storage_dir / job_id / 'mpr_preview.png').unlink()
                refreshed_state = client.get(f'/api/jobs/{job_id}').json()
                self.assertNotIn('mpr_preview', refreshed_state['files'])
                self.assertIn('patient_report', refreshed_state['files'])

    def test_path_traversal_and_zip_slip_blocked(self):
        # 1. Direct safe_extract_zip blocks traversal and symlink/absolute entries
        malicious_zip = self.root / 'zip_slip.zip'
        outside_marker = self.root / 'pwned.txt'
        with zipfile.ZipFile(malicious_zip, 'w') as zf:
            zf.writestr('../../pwned.txt', 'malicious')

        dest = self.root / 'extract_target'
        with self.assertRaisesRegex(ValueError, 'Unsafe zip entry'):
            safe_extract_zip(malicious_zip, dest)
        self.assertFalse(outside_marker.exists())

        abs_zip = self.root / 'abs_path.zip'
        with zipfile.ZipFile(abs_zip, 'w') as zf:
            zf.writestr('/tmp/evil.txt', 'malicious')
        with self.assertRaisesRegex(ValueError, 'Unsafe zip entry'):
            safe_extract_zip(abs_zip, dest)

        # 2. HTTP endpoints reject path traversal filenames and fail Zip Slip jobs safely
        settings = self._make_settings()
        app = create_app(settings)
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                for bad_name in ['../evil.zip', 'dir/scan.nii.gz', '..\\evil.nii.gz', 'payload.exe']:
                    r = client.post('/api/uploads/init', json={'filename': bad_name, 'total_chunks': 1})
                    self.assertEqual(r.status_code, 400, f'Expected 400 for {bad_name}')

                zip_bytes = malicious_zip.read_bytes()
                init = client.post('/api/uploads/init', json={'filename': 'bad.zip', 'total_chunks': 1})
                uid = init.json()['upload_id']
                self.assertEqual(client.put(f'/api/uploads/{uid}/chunk/0', content=zip_bytes).status_code, 200)
                comp = client.post(f'/api/uploads/{uid}/complete')
                self.assertEqual(comp.status_code, 200)
                job_id = comp.json()['job_id']

                job_state = self._wait_job_terminal(client, job_id)
                self.assertEqual(job_state['status'], 'failed')
                self.assertIn('Unsafe zip entry', job_state['error'])
                self.assertFalse(outside_marker.exists())

    def test_zip_dicom_upload_selects_best_axial_series(self):
        _, mask_path = _make_synthetic_ct_and_mask(self.root)
        zip_bytes = _build_dicom_zip_bytes(num_axial_slices=22)
        half = len(zip_bytes) // 2
        settings = self._make_settings()
        app = create_app(settings)

        def fake_seg(localize_input, seg_out_dir, _settings, series_uid=None, fast=None):
            self.assertTrue(Path(localize_input).is_dir())
            self.assertIsNotNone(series_uid)
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            ct_loaded = sitk.ReadImage(str(mask_path))
            # Write mask matching the extracted DICOM volume size (8, 8, 22)
            lbl = np.zeros((22, 8, 8), dtype=np.uint8)
            lbl[5:15, 2:6, 2:6] = LEVELS.index('L1') + 1
            m = sitk.GetImageFromArray(lbl)
            m.SetSpacing((1.0, 1.0, 2.0))
            m.SetOrigin((0.0, 0.0, 0.0))
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            sitk.WriteImage(m, str(out_mask))
            return out_mask

        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None), \
             patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg), \
             patch('web.backend.pipeline.run_morphometry_and_classification', return_value=_fake_diagnosis_result('L1', 'A4')):
            with TestClient(app) as client:
                init = client.post('/api/uploads/init', json={'filename': 'dicom_study.zip', 'total_chunks': 2})
                uid = init.json()['upload_id']
                client.put(f'/api/uploads/{uid}/chunk/0', content=zip_bytes[:half])
                client.put(f'/api/uploads/{uid}/chunk/1', content=zip_bytes[half:])
                comp = client.post(f'/api/uploads/{uid}/complete')
                self.assertEqual(comp.status_code, 200)
                job_id = comp.json()['job_id']

                job_state = self._wait_job_terminal(client, job_id)
                self.assertEqual(job_state['status'], 'completed', job_state)
                res = client.get(f'/api/jobs/{job_id}/result').json()
                self.assertEqual(res['slices'], 22)
                self.assertEqual(res['top1_class'], 'A4')

    def test_demo_samples_anonymized_listing_and_instant_run(self):
        ct_path, mask_path = _make_synthetic_ct_and_mask(self.root)
        self.samples_file.write_text(
            json.dumps([
                {
                    'sample_id': 'demo-case-01',
                    'title': 'Ca mẫu ẩn danh 01',
                    'description': 'Mô tả lâm sàng ẩn danh',
                    'ct_path': str(ct_path),
                    'mask_path': str(mask_path),
                    'series_uid': '1.2.3.4.secret',
                    'tags': ['T10-L5', 'Fast Demo'],
                }
            ]),
            encoding='utf-8',
        )

        settings = self._make_settings()
        app = create_app(settings)

        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None), \
             patch('web.backend.pipeline._run_totalsegmentator') as mock_seg, \
             patch('web.backend.pipeline.run_morphometry_and_classification', return_value=_fake_diagnosis_result('T12', 'B2')):
            with TestClient(app) as client:
                samples_resp = client.get('/api/samples')
                self.assertEqual(samples_resp.status_code, 200)
                items = samples_resp.json()['samples']
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0]['sample_id'], 'demo-case-01')
                self.assertTrue(items[0]['available'])
                self.assertNotIn('ct_path', items[0])
                self.assertNotIn('mask_path', items[0])
                self.assertNotIn('series_uid', items[0])

                run_resp = client.post('/api/samples/demo-case-01/run')
                self.assertEqual(run_resp.status_code, 200, run_resp.text)
                job_id = run_resp.json()['job_id']

                job_state = self._wait_job_terminal(client, job_id)
                self.assertEqual(job_state['status'], 'completed', job_state)
                mock_seg.assert_not_called()

                res = client.get(f'/api/jobs/{job_id}/result').json()
                self.assertEqual(res['top1_level'], 'T12')
                self.assertEqual(res['top1_class'], 'B2')
                self.assertTrue((self.storage_dir / job_id / 'mpr_preview.png').is_file())
                self.assertTrue((self.storage_dir / job_id / 'patient_report.html').is_file())

    def test_serves_built_spa_without_swallowing_api_routes(self):
        dist_dir = self.root / 'web/frontend/dist'
        assets_dir = dist_dir / 'assets'
        assets_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / 'index.html').write_text('<!doctype html><html><body>SPA_ROOT</body></html>', encoding='utf-8')
        (assets_dir / 'app.js').write_text('console.log("ok");', encoding='utf-8')
        (self.root / 'secret.txt').write_text('TOP_SECRET', encoding='utf-8')

        app = create_app(self._make_settings())
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                root_resp = client.get('/')
                self.assertEqual(root_resp.status_code, 200)
                self.assertIn('SPA_ROOT', root_resp.text)

                asset_resp = client.get('/assets/app.js')
                self.assertEqual(asset_resp.status_code, 200)
                self.assertIn('console.log("ok")', asset_resp.text)

                spa_route = client.get('/results/view/123')
                self.assertEqual(spa_route.status_code, 200)
                self.assertIn('SPA_ROOT', spa_route.text)

                # API & OpenAPI routes must NOT be swallowed by SPA fallback
                health = client.get('/api/health')
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()['status'], 'ok')

                missing_job = client.get('/api/jobs/nonexistent_job')
                self.assertEqual(missing_job.status_code, 404)
                self.assertEqual(missing_job.json()['detail'], 'Job not found.')

                unknown_api = client.get('/api/unknown_endpoint')
                self.assertEqual(unknown_api.status_code, 404)
                self.assertEqual(unknown_api.json()['detail'], 'Not found.')

                self.assertEqual(client.get('/openapi.json').status_code, 200)

                # Block traversal attempts
                for bad in ('/..%5Csecret.txt', '/..%2Fsecret.txt'):
                    r = client.get(bad)
                    self.assertIn(r.status_code, (400, 404))
                    self.assertNotIn('TOP_SECRET', r.text)

    def test_inspect_series_multi_axial_selection_and_mpr_binary_slices(self):
        # Build a ZIP with two valid axial series (24 slices vs 20 slices) + 1 small sagittal series
        buf = io.BytesIO()
        uid_24 = generate_uid()
        uid_20 = generate_uid()
        uid_sag = generate_uid()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for uid, n_slices, orient, prefix in [
                (uid_24, 24, [1, 0, 0, 0, 1, 0], 'ax24'),
                (uid_20, 20, [1, 0, 0, 0, 1, 0], 'ax20'),
                (uid_sag, 6, [0, 1, 0, 0, 0, 1], 'sag'),
            ]:
                for idx in range(n_slices):
                    meta = FileMetaDataset()
                    meta.MediaStorageSOPClassUID = CTImageStorage
                    meta.MediaStorageSOPInstanceUID = generate_uid()
                    meta.TransferSyntaxUID = ExplicitVRLittleEndian
                    p = root / f'{prefix}_{idx:03d}.dcm'
                    ds = FileDataset(str(p), {}, file_meta=meta, preamble=b'\0' * 128)
                    ds.SOPClassUID = meta.MediaStorageSOPClassUID
                    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
                    ds.SeriesInstanceUID = uid
                    ds.StudyInstanceUID = uid_24
                    ds.Modality = 'CT'
                    ds.PatientName = 'Sensitive^Patient^Name'
                    ds.ConvolutionKernel = 'BONEPLUS'
                    ds.Rows, ds.Columns = 16, 16
                    ds.ImageOrientationPatient = orient
                    ds.ImagePositionPatient = (
                        [0.0, 0.0, float(idx * 2.0)] if prefix != 'sag' else [float(idx * 2.0), 0.0, 0.0]
                    )
                    ds.PixelSpacing = [1.25, 1.25]
                    ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
                    ds.SamplesPerPixel = 1
                    ds.PhotometricInterpretation = 'MONOCHROME2'
                    ds.BitsAllocated = ds.BitsStored = 16
                    ds.HighBit = 15
                    ds.PixelRepresentation = 0
                    # Give superior half higher HU to verify sagittal flip orientation
                    pixel_val = 1400 if idx >= n_slices // 2 else 900
                    ds.PixelData = np.full((16, 16), pixel_val, dtype=np.uint16).tobytes()
                    ds.save_as(p, enforce_file_format=True)

            with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                for dcm in sorted(root.glob('*.dcm')):
                    zf.write(dcm, arcname=f'study/{dcm.name}')
        zip_bytes = buf.getvalue()

        settings = self._make_settings()
        app = create_app(settings)
        seen_series = []

        def fake_seg(localize_input, seg_out_dir, _settings, series_uid=None, fast=None, **_kwargs):
            seen_series.append(series_uid)
            from spinal_ct.ct_io import load_ct
            ct = load_ct(localize_input, series_uid=series_uid)
            arr = np.zeros(tuple(reversed(ct.GetSize())), dtype=np.uint8)
            arr[4:16, 4:12, 4:12] = LEVELS.index('L1') + 1
            m = sitk.GetImageFromArray(arr)
            m.CopyInformation(ct)
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            sitk.WriteImage(m, str(out_mask))
            return out_mask

        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None), \
             patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg), \
             patch('web.backend.pipeline.run_morphometry_and_classification', return_value=_fake_diagnosis_result('L1', 'A3')):
            with TestClient(app) as client:
                init = client.post(
                    '/api/uploads/init',
                    json={'filename': 'Nguyen_Van_A_CT_Spine.zip', 'total_chunks': 1},
                )
                upload_id = init.json()['upload_id']
                client.put(f'/api/uploads/{upload_id}/chunk/0', content=zip_bytes)

                insp = client.post(f'/api/uploads/{upload_id}/inspect-series')
                self.assertEqual(insp.status_code, 200, insp.text)
                insp_json = insp.json()
                self.assertEqual(insp_json['kind'], 'dicom_zip')
                self.assertEqual(insp_json['recommended_uid'], uid_24)
                self.assertGreaterEqual(len(insp_json['series']), 3)

                # Choose the 20-slice series explicitly (overriding recommended 24-slice)
                comp = client.post(
                    f'/api/uploads/{upload_id}/complete',
                    json={'series_uid': uid_20, 'fast': True},
                )
                self.assertEqual(comp.status_code, 200, comp.text)
                job_id = comp.json()['job_id']

                job_state = self._wait_job_terminal(client, job_id)
                self.assertEqual(job_state['status'], 'completed', job_state)
                self.assertTrue(job_state['mpr_ready'])
                self.assertEqual(seen_series, [uid_20])

                # Check privacy on /api/jobs: raw filename / PatientName MUST NOT appear!
                jobs_resp = client.get('/api/jobs')
                self.assertEqual(jobs_resp.status_code, 200)
                jobs_text = jobs_resp.text
                self.assertNotIn('Nguyen_Van_A', jobs_text)
                self.assertNotIn('Sensitive', jobs_text)
                jobs_list = jobs_resp.json()['jobs']
                self.assertEqual(jobs_list[0]['job_id'], job_id)
                self.assertTrue(jobs_list[0]['case_label'].startswith('Ca CT #'))

                # Check MPR 3D metadata & cleanup of _input/_work
                job_dir = self.storage_dir / job_id
                self.assertTrue((job_dir / 'ct_hu.npy').is_file())
                self.assertTrue((job_dir / 'display_labels.npy').is_file())
                self.assertTrue((job_dir / 'ct_meta.json').is_file())
                self.assertTrue((job_dir / 'prediction.json').is_file())
                self.assertFalse((job_dir / '_input').exists())
                self.assertFalse((job_dir / '_work').exists())

                meta_resp = client.get(f'/api/jobs/{job_id}/mpr/metadata')
                self.assertEqual(meta_resp.status_code, 200, meta_resp.text)
                meta = meta_resp.json()
                self.assertEqual(meta['shape_zyx'], [20, 16, 16])
                self.assertTrue(meta['has_mask'])
                self.assertEqual(meta['vertebrae'][0]['level'], 'L1')
                self.assertEqual(len(meta['vertebrae'][0]['display_index_zyx']), 3)

                # Binary slice validation (axial + flipped sagittal + invalid index)
                ax_resp = client.get(f'/api/jobs/{job_id}/mpr/slice?axis=axial&index=10')
                self.assertEqual(ax_resp.status_code, 200)
                self.assertEqual(ax_resp.headers['X-Slice-Width'], '16')
                self.assertEqual(ax_resp.headers['X-Slice-Height'], '16')
                magic, w, h, sx, sy, has_mask = struct.unpack('<4sIIffB3x', ax_resp.content[:24])
                self.assertEqual(magic, b'MPRS')
                self.assertEqual((w, h, has_mask), (16, 16, 1))
                self.assertAlmostEqual(sx, 1.25, places=3)
                ct_arr = np.frombuffer(ax_resp.content[24:24 + w * h * 2], dtype='<i2').reshape((h, w))
                mask_arr = np.frombuffer(ax_resp.content[24 + w * h * 2:], dtype='u1').reshape((h, w))
                self.assertEqual(int(mask_arr[8, 8]), LEVELS.index('L1') + 1)
                self.assertGreater(int(ct_arr[8, 8]), 300)

                sag_resp = client.get(f'/api/jobs/{job_id}/mpr/slice?axis=sagittal&index=8')
                self.assertEqual(sag_resp.status_code, 200)
                magic_s, ws, hs, sxs, sys_, hms = struct.unpack('<4sIIffB3x', sag_resp.content[:24])
                self.assertEqual((magic_s, ws, hs, hms), (b'MPRS', 16, 20, 1))
                self.assertAlmostEqual(sys_, 2.0, places=3)
                sag_ct = np.frombuffer(sag_resp.content[24:24 + ws * hs * 2], dtype='<i2').reshape((hs, ws))
                # Row 0 (superior, z=19 -> pixel 1400-1024=+376) > Row 19 (inferior, z=0 -> pixel 900-1024=-124)
                self.assertGreater(int(sag_ct[0, 8]), int(sag_ct[19, 8]))

                self.assertEqual(client.get(f'/api/jobs/{job_id}/mpr/slice?axis=axial&index=999').status_code, 400)
                self.assertEqual(client.get(f'/api/jobs/{job_id}/mpr/slice?axis=oblique&index=0').status_code, 400)

    def test_cancel_queued_and_running_job(self):
        ct_path, _ = _make_synthetic_ct_and_mask(self.root)
        payload_bytes = ct_path.read_bytes()
        gate = threading.Event()
        entered = threading.Event()

        def slow_seg(*_args, **kwargs):
            entered.set()
            registry = kwargs.get('process_registry')
            job_id = kwargs.get('job_id')
            for _ in range(100):
                if registry and job_id and registry.is_cancelled(job_id):
                    from web.backend.pipeline import JobCancelledError
                    raise JobCancelledError('Cancelled in test')
                if gate.is_set():
                    break
                time.sleep(0.02)
            raise RuntimeError('Unexpected continuation after cancel')

        app = create_app(self._make_settings())
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None), \
             patch('web.backend.pipeline._run_totalsegmentator', side_effect=slow_seg):
            with TestClient(app) as client:
                init = client.post('/api/uploads/init', json={'filename': 'scan.nii.gz', 'total_chunks': 1})
                uid = init.json()['upload_id']
                client.put(f'/api/uploads/{uid}/chunk/0', content=payload_bytes)
                comp = client.post(f'/api/uploads/{uid}/complete', json={'case_label': 'Ca Hủy Test'})
                job_id = comp.json()['job_id']

                self.assertTrue(entered.wait(timeout=5.0), 'Worker did not enter segmentation step')
                cancel_resp = client.post(f'/api/jobs/{job_id}/cancel')
                self.assertEqual(cancel_resp.status_code, 200, cancel_resp.text)
                self.assertEqual(cancel_resp.json()['status'], 'cancelled')

                terminal = self._wait_job_terminal(client, job_id)
                self.assertEqual(terminal['status'], 'cancelled')
                self.assertEqual(client.get(f'/api/jobs/{job_id}/result').status_code, 409)
                self.assertEqual(client.get(f'/api/jobs/{job_id}/vertebrae/L1/session').status_code, 409)
                gate.set()

    def test_stage_c_body_editor_lifecycle_and_export_zip(self):
        from web.backend.body_editor import clear_body_session_cache

        # Construct a 48x48x48 multi-level CT + mask (T12, L1, L2) for realistic plane & morphometry ops
        vol = np.full((48, 48, 48), -50.0, dtype=np.float32)
        lbl = np.zeros((48, 48, 48), dtype=np.uint8)
        for lvl_name, z0, z1 in [('L2', 6, 15), ('L1', 19, 28), ('T12', 32, 41)]:
            vol[z0:z1, 14:28, 16:32] = 360.0
            vol[z0 + 1:z1 - 1, 16:26, 18:30] = 220.0
            # Posterior arch hint region
            vol[z0 + 2:z1 - 2, 31:38, 21:27] = 340.0
            lbl[z0:z1, 14:28, 16:32] = LEVELS.index(lvl_name) + 1
            lbl[z0 + 2:z1 - 2, 28:38, 20:28] = LEVELS.index(lvl_name) + 1

        ct_img = sitk.GetImageFromArray(vol)
        ct_img.SetSpacing((1.0, 1.0, 1.5))
        ct_img.SetOrigin((0.0, 0.0, 0.0))
        ct_path = self.root / 'spine_ct.nii.gz'
        sitk.WriteImage(ct_img, str(ct_path))

        mask_img = sitk.GetImageFromArray(lbl)
        mask_img.CopyInformation(ct_img)
        mask_path = self.root / 'spine_mask.nii.gz'
        sitk.WriteImage(mask_img, str(mask_path))

        self.samples_file.write_text(
            json.dumps([
                {
                    'sample_id': 'stage-c-spine',
                    'title': 'Ca mẫu đa tầng C',
                    'description': 'Test Giai đoạn C',
                    'ct_path': str(ct_path),
                    'mask_path': str(mask_path),
                    'tags': ['T12-L2'],
                }
            ]),
            encoding='utf-8',
        )

        clear_body_session_cache()
        self.addCleanup(clear_body_session_cache)

        app = create_app(self._make_settings())
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                run_r = client.post('/api/samples/stage-c-spine/run')
                self.assertEqual(run_r.status_code, 200, run_r.text)
                job_id = run_r.json()['job_id']
                state = self._wait_job_terminal(client, job_id, timeout=30.0)
                self.assertEqual(state['status'], 'completed', state)

                # Invalid vertebra level -> 400
                self.assertEqual(client.get(f'/api/jobs/{job_id}/vertebrae/Z9/session').status_code, 400)

                # 1. GET session for L1
                sess_r = client.get(f'/api/jobs/{job_id}/vertebrae/L1/session')
                self.assertEqual(sess_r.status_code, 200, sess_r.text)
                sess = sess_r.json()
                self.assertEqual(sess['level'], 'L1')
                h, w = sess['shape_hw']
                self.assertEqual(len(base64.b64decode(sess['ct_b64'])), h * w * 2)
                self.assertEqual(len(base64.b64decode(sess['mask_b64'])), h * w)
                self.assertGreaterEqual(sess['min_sigma_floor_mm'], max(sess['spacing_xy_mm']) - 1e-4)
                avail_names = [item['level'] for item in sess['available_levels']]
                self.assertEqual(avail_names, ['T12', 'L1', 'L2'])

                # 2. Adjust sagittal plane + auto-populate
                plane_r = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/plane',
                    json={'offset_mm': 0.5, 'yaw_deg': 1.5, 'tilt_deg': -1.0, 'auto_populate': True},
                )
                self.assertEqual(plane_r.status_code, 200, plane_r.text)
                plane_data = plane_r.json()
                self.assertAlmostEqual(plane_data['plane_controls']['offset_mm'], 0.5, places=1)
                self.assertAlmostEqual(plane_data['plane_controls']['yaw_deg'], 1.5, places=1)

                # 3. Auto-populate endpoint
                auto_r = client.post(f'/api/jobs/{job_id}/vertebrae/L1/auto-populate')
                self.assertEqual(auto_r.status_code, 200, auto_r.text)
                auto_data = auto_r.json()

                # 4. Recompute mask/landmarks/age_group/reviewed/doctor_confirmed_class + sync SpineSession
                h2, w2 = auto_data['shape_hw']
                valid_arr = np.frombuffer(base64.b64decode(auto_data['valid_b64']), dtype=np.uint8).reshape((h2, w2))
                # Ensure valid non-empty rectangular mask + well-ordered 6 landmarks [AS, AI, MS, MI, PS, PI]
                mask_edit = np.zeros((h2, w2), dtype=np.uint8)
                cy0, cy1 = max(2, h2 // 2 - 4), min(h2 - 2, h2 // 2 + 4)
                cx0, cx1 = max(2, w2 // 2 - 5), min(w2 - 2, w2 // 2 + 3)
                mask_edit[cy0:cy1, cx0:cx1] = 1
                mask_edit = mask_edit & (valid_arr > 0)
                sx_mm, sy_mm = auto_data['spacing_xy_mm']
                y_sup = float((cy1 - 1) * sy_mm)
                y_inf = float(cy0 * sy_mm)
                x_ant = float(cx0 * sx_mm)
                x_mid = float(((cx0 + cx1) / 2.0) * sx_mm)
                x_post = float((cx1 - 1) * sx_mm)
                ordered_lm = [
                    [x_ant, y_sup],
                    [x_ant, y_inf],
                    [x_mid, y_sup],
                    [x_mid, y_inf],
                    [x_post, y_sup],
                    [x_post, y_inf],
                ]

                rec_r = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/recompute',
                    json={
                        'mask_b64': base64.b64encode(mask_edit.tobytes()).decode('ascii'),
                        'landmarks': ordered_lm,
                        'age_group': 'pediatric',
                        'reviewed': True,
                        'doctor_confirmed_class': 'A3',
                    },
                )
                self.assertEqual(rec_r.status_code, 200, rec_r.text)
                rec = rec_r.json()
                self.assertTrue(rec['reviewed'])
                self.assertEqual(rec['age_group'], 'pediatric')
                self.assertEqual(rec['doctor_confirmed_class'], 'A3')
                self.assertIsNotNone(rec['heights'])
                self.assertIn('diagnosis', rec)
                self.assertTrue(
                    any(v['level'] == 'L1' and v.get('doctor_confirmed_class') == 'A3'
                        for v in rec['diagnosis']['ranked_vertebrae'])
                )

                # Verify disk persistence survives in-memory LRU eviction
                clear_body_session_cache(job_id)
                reloaded_r = client.get(f'/api/jobs/{job_id}/vertebrae/L1/session')
                self.assertEqual(reloaded_r.status_code, 200)
                reloaded = reloaded_r.json()
                self.assertTrue(reloaded['reviewed'])
                self.assertEqual(reloaded['doctor_confirmed_class'], 'A3')
                self.assertEqual(reloaded['age_group'], 'pediatric')

                # 5. Monte Carlo area + normalized 256x256 PNG
                mc_r = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/measure-mc',
                    json={'samples': 500, 'seed': 7},
                )
                self.assertEqual(mc_r.status_code, 200, mc_r.text)
                mc = mc_r.json()
                self.assertIn('elbow', mc['monte_carlo_area'])
                self.assertGreater(len(mc['monte_carlo_area']['convergence']), 1)
                self.assertTrue(base64.b64decode(mc['normalized_png_b64']).startswith(b'\x89PNG'))

                # 6. LoG blob detection & min_sigma floor guard
                floor = reloaded['min_sigma_floor_mm']
                bad_blob = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/blobs',
                    json={'min_sigma_mm': max(0.05, floor * 0.5), 'max_sigma_mm': 8.0, 'threshold': 0.03},
                )
                self.assertEqual(bad_blob.status_code, 422)

                ok_blob = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/blobs',
                    json={'min_sigma_mm': max(floor, 1.5), 'max_sigma_mm': 8.0, 'threshold': 0.02},
                )
                self.assertEqual(ok_blob.status_code, 200, ok_blob.text)
                self.assertEqual(ok_blob.json()['detection']['method'], 'scale_normalized_bright_LoG')

                # 7. Export ZIP package
                zip_r = client.get(f'/api/jobs/{job_id}/vertebrae/L1/export-zip?samples=500&seed=7')
                self.assertEqual(zip_r.status_code, 200)
                self.assertEqual(zip_r.headers['content-type'], 'application/zip')
                with zipfile.ZipFile(io.BytesIO(zip_r.content), 'r') as zf:
                    names = set(zf.namelist())
                    self.assertIn('L1/features.csv', names)
                    self.assertIn('L1/measurements.json', names)
                    self.assertIn('L1/region.json', names)
                    self.assertIn('L1/body_mask.npy', names)
                    self.assertIn('L1/preview.png', names)
                    self.assertIn('L1/report.html', names)
                    self.assertIn('patient_report.html', names)

                # 8. Rollback protection on invalid recompute (bad landmark order AS below AI -> 422)
                bad_lm = [ordered_lm[1], ordered_lm[0], *ordered_lm[2:]]
                bad_rec = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/recompute',
                    json={'landmarks': bad_lm, 'age_group': 'unspecified'},
                )
                self.assertEqual(bad_rec.status_code, 422)

                # Cached SpineSession must remain completely intact after rollback
                after_err_r = client.get(f'/api/jobs/{job_id}/vertebrae/L1/session')
                self.assertEqual(after_err_r.status_code, 200)
                after_err = after_err_r.json()
                self.assertEqual(after_err['age_group'], 'pediatric')
                self.assertEqual(after_err['doctor_confirmed_class'], 'A3')
                self.assertTrue(after_err['reviewed'])
                for got_pt, exp_pt in zip(after_err['landmarks'], ordered_lm):
                    self.assertAlmostEqual(got_pt[0], exp_pt[0], places=4)
                    self.assertAlmostEqual(got_pt[1], exp_pt[1], places=4)

                # Subsequent valid recompute must succeed cleanly
                ok_next = client.post(
                    f'/api/jobs/{job_id}/vertebrae/L1/recompute',
                    json={'doctor_confirmed_class': 'A1', 'reviewed': True},
                )
                self.assertEqual(ok_next.status_code, 200, ok_next.text)
                self.assertEqual(ok_next.json()['doctor_confirmed_class'], 'A1')

                # 9. Verify evict_stale_body_sessions() frees _SPINE_CACHE upon TTL expiration
                import sqlite3
                from web.backend import body_editor
                self.assertIn(job_id, body_editor._SPINE_CACHE)
                expired_ts = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
                conn = sqlite3.connect(str(self.storage_dir / 'jobs.db'))
                try:
                    conn.execute('UPDATE jobs SET created_at = ? WHERE job_id = ?', (expired_ts, job_id))
                    conn.commit()
                finally:
                    conn.close()

                jobs_after_ttl = client.get('/api/jobs')
                self.assertEqual(jobs_after_ttl.status_code, 200)
                self.assertEqual(jobs_after_ttl.json()['jobs'], [])
                self.assertFalse((self.storage_dir / job_id).exists())
                self.assertNotIn(job_id, body_editor._SPINE_CACHE)

    def test_whole_spine_c4_t5_s1_body_editor_and_sync_top1(self):
        """Verify Web backend processes C4, T5, L1, S1 with regional ai_mode and syncs T5/C4 as top1_level."""
        from web.backend.body_editor import clear_body_session_cache

        # 64 (Z) x 48 (Y) x 48 (X) synthetic spine with C4, T5, L1, S1
        vol = np.full((64, 48, 48), -50.0, dtype=np.float32)
        lbl = np.zeros((64, 48, 48), dtype=np.uint8)
        for lvl_name, z0, z1 in [('S1', 4, 12), ('L1', 18, 28), ('T5', 34, 43), ('C4', 49, 57)]:
            vol[z0:z1, 14:28, 16:32] = 360.0
            vol[z0 + 1:z1 - 1, 16:26, 18:30] = 220.0
            vol[z0 + 2:z1 - 2, 31:38, 21:27] = 340.0
            lbl[z0:z1, 14:28, 16:32] = LEVELS.index(lvl_name) + 1
            lbl[z0 + 2:z1 - 2, 28:38, 20:28] = LEVELS.index(lvl_name) + 1

        ct_img = sitk.GetImageFromArray(vol)
        ct_img.SetSpacing((1.0, 1.0, 1.5))
        ct_img.SetOrigin((0.0, 0.0, 0.0))
        ct_path = self.root / 'whole_spine_ct.nii.gz'
        sitk.WriteImage(ct_img, str(ct_path))

        mask_img = sitk.GetImageFromArray(lbl)
        mask_img.CopyInformation(ct_img)
        mask_path = self.root / 'whole_spine_mask.nii.gz'
        sitk.WriteImage(mask_img, str(mask_path))

        self.samples_file.write_text(
            json.dumps([
                {
                    'sample_id': 'whole-spine-sample',
                    'title': 'Ca mẫu toàn cột sống C4-T5-L1-S1',
                    'description': 'Test Whole Spine',
                    'ct_path': str(ct_path),
                    'mask_path': str(mask_path),
                    'tags': ['C4-S1'],
                }
            ]),
            encoding='utf-8',
        )

        clear_body_session_cache()
        self.addCleanup(clear_body_session_cache)

        app = create_app(self._make_settings())
        with patch('web.backend.main.get_aospine_inference_engine', return_value=None), \
             patch('web.backend.main.get_aospine_prototype_bank', return_value=None):
            with TestClient(app) as client:
                run_r = client.post('/api/samples/whole-spine-sample/run')
                self.assertEqual(run_r.status_code, 200, run_r.text)
                job_id = run_r.json()['job_id']
                state = self._wait_job_terminal(client, job_id, timeout=30.0)
                self.assertEqual(state['status'], 'completed', state)

                diag = client.get(f'/api/jobs/{job_id}/result').json()
                ranked_levels = {v['level']: v for v in diag['ranked_vertebrae']}
                self.assertEqual(set(ranked_levels.keys()), {'C4', 'T5', 'L1', 'S1'})
                self.assertEqual(ranked_levels['C4']['ai_mode'], 'regional_2pillar')
                self.assertEqual(ranked_levels['T5']['ai_mode'], 'regional_2pillar')
                self.assertEqual(ranked_levels['L1']['ai_mode'], 'full_3pillar')
                self.assertEqual(ranked_levels['S1']['ai_mode'], 'anatomical_reference')

                sess_t5 = client.get(f'/api/jobs/{job_id}/vertebrae/T5/session')
                self.assertEqual(sess_t5.status_code, 200, sess_t5.text)
                avail = {a['level']: a for a in sess_t5.json()['available_levels']}
                self.assertTrue(avail['C4']['is_target_aospine'])
                self.assertEqual(avail['C4']['ai_mode'], 'regional_2pillar')
                self.assertTrue(avail['T5']['is_target_aospine'])
                self.assertTrue(avail['L1']['is_target_aospine'])
                self.assertEqual(avail['L1']['ai_mode'], 'full_3pillar')
                self.assertFalse(avail['S1']['is_target_aospine'])
                self.assertEqual(avail['S1']['ai_mode'], 'anatomical_reference')

                # Wedge anterior/middle landmarks within T5's actual plane bounds -> T5 (A1) beats normal L1 as top1_level
                orig_lm = sess_t5.json()['landmarks']
                wedged_lm = [
                    [orig_lm[0][0], orig_lm[1][1] + 0.45 * (orig_lm[0][1] - orig_lm[1][1])],
                    orig_lm[1],
                    [orig_lm[2][0], orig_lm[3][1] + 0.65 * (orig_lm[2][1] - orig_lm[3][1])],
                    orig_lm[3],
                    orig_lm[4],
                    orig_lm[5],
                ]
                rec_r = client.post(
                    f'/api/jobs/{job_id}/vertebrae/T5/recompute',
                    json={'landmarks': wedged_lm, 'reviewed': True},
                )
                self.assertEqual(rec_r.status_code, 200, rec_r.text)

                synced_diag = client.get(f'/api/jobs/{job_id}/result').json()
                self.assertEqual(synced_diag['top1_level'], 'T5')

    def test_job_result_exposes_localization_score_and_legacy_fallback(self):
        """GET /api/jobs/{job_id}/result returns localization_score and falls back cleanly for legacy payloads."""
        settings = self._make_settings()
        app = create_app(settings)
        with (
            patch('web.backend.main.get_aospine_inference_engine', return_value=None),
            patch('web.backend.main.get_aospine_prototype_bank', return_value=None),
            TestClient(app) as client,
        ):
            # 1. Modern payload with explicit distinct localization_score (0.48) vs severity_score (0.42)
            job_new = settings.storage_dir / 'job_loc_new'
            job_new.mkdir(parents=True, exist_ok=True)
            diag_new = _fake_diagnosis_result()
            diag_new.update({'job_id': 'job_loc_new', 'top1_level': 'L1', 'top1_class': 'A1', 'top1_confidence': 0.88})
            (job_new / 'diagnosis_result.json').write_text(json.dumps(diag_new), encoding='utf-8')
            app.state.job_store.create_job('job_loc_new')
            app.state.job_store.update_job(
                'job_loc_new', status='completed', progress_pct=100,
                result_path=str(job_new / 'diagnosis_result.json'),
            )

            res_new = client.get('/api/jobs/job_loc_new/result')
            self.assertEqual(res_new.status_code, 200)
            body_new = res_new.json()
            self.assertAlmostEqual(body_new['patient_summary']['localization_score'], 0.48)
            self.assertAlmostEqual(body_new['patient_summary']['severity_score'], 0.42)
            self.assertAlmostEqual(body_new['ranked_vertebrae'][0]['localization_score'], 0.48)

            # 2. Legacy payload missing localization_score -> fallback to lesion_severity_score / severity_score
            job_old = settings.storage_dir / 'job_loc_old'
            job_old.mkdir(parents=True, exist_ok=True)
            diag_old = _fake_diagnosis_result()
            diag_old['ranked_vertebrae'][0].pop('localization_score', None)
            diag_old['patient_summary'].pop('localization_score', None)
            diag_old.update({'job_id': 'job_loc_old', 'top1_level': 'L1', 'top1_class': 'A1', 'top1_confidence': 0.88})
            (job_old / 'diagnosis_result.json').write_text(json.dumps(diag_old), encoding='utf-8')
            app.state.job_store.create_job('job_loc_old')
            app.state.job_store.update_job(
                'job_loc_old', status='completed', progress_pct=100,
                result_path=str(job_old / 'diagnosis_result.json'),
            )

            res_old = client.get('/api/jobs/job_loc_old/result')
            self.assertEqual(res_old.status_code, 200)
            body_old = res_old.json()
            self.assertAlmostEqual(body_old['patient_summary']['localization_score'], 0.42)
            self.assertAlmostEqual(body_old['ranked_vertebrae'][0]['localization_score'], 0.42)

    def test_web_auto_refine_15mm_success_on_broken_fast_mask(self):
        """Stage 3B: fast=True job with broken 3mm mask auto-refines at 1.5mm and updates result."""
        ct_path, mask_path = _make_synthetic_ct_and_mask(self.root)
        raw_bytes = ct_path.read_bytes()
        expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        settings = self._make_settings()
        app = create_app(settings)

        seen_fast_flags: list[bool | None] = []

        def fake_seg(_localize_input, seg_out_dir, _settings, series_uid=None, fast=None):
            seen_fast_flags.append(fast)
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            out_mask.write_bytes(mask_path.read_bytes())
            return out_mask

        broken_diag = _fake_diagnosis_result('T12', 'A4')
        broken_diag['ranked_vertebrae'][0]['raw_metrics']['relative_collapse_ratio'] = 0.20
        broken_diag['ranked_vertebrae'][0]['fusion_diagnostics'] = {'q_seg': 0.25}

        refined_diag = _fake_diagnosis_result('T12', 'A3')
        refined_diag['ranked_vertebrae'][0]['raw_metrics']['relative_collapse_ratio'] = 0.72
        refined_diag['ranked_vertebrae'][0]['fusion_diagnostics'] = {'q_seg': 0.92}

        with (
            patch('web.backend.main.get_aospine_inference_engine', return_value=None),
            patch('web.backend.main.get_aospine_prototype_bank', return_value=None),
            patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg),
            patch('web.backend.pipeline.run_morphometry_and_classification', side_effect=[broken_diag, refined_diag]),
            TestClient(app) as client,
        ):
            init_resp = client.post(
                '/api/uploads/init',
                json={'filename': 'study_broken.nii.gz', 'total_size': len(raw_bytes), 'total_chunks': 1},
            )
            self.assertEqual(init_resp.status_code, 200, init_resp.text)
            upload_id = init_resp.json()['upload_id']
            put_resp = client.put(f'/api/uploads/{upload_id}/chunk/0', content=raw_bytes)
            self.assertEqual(put_resp.status_code, 200)

            comp = client.post(
                f'/api/uploads/{upload_id}/complete',
                json={'case_label': 'Ca Auto Refine OK', 'sha256': expected_sha256, 'fast': True},
            )
            self.assertEqual(comp.status_code, 200, comp.text)
            job_id = comp.json()['job_id']

            job_state = self._wait_job_terminal(client, job_id)
            self.assertEqual(job_state['status'], 'completed', job_state)
            self.assertEqual(seen_fast_flags, [True, False])

            res_json = client.get(f'/api/jobs/{job_id}/result').json()
            self.assertEqual(res_json['segmentation_mode'], 'fast_3mm_refined_1.5mm')
            self.assertTrue(res_json['mask_refined_15mm'])
            self.assertGreaterEqual(len(res_json['mask_refine_reasons']), 1)
            self.assertIsNone(res_json['mask_refine_fallback_reason'])
            self.assertEqual(res_json['top1_level'], 'T12')
            self.assertEqual(res_json['top1_class'], 'A3')

    def test_web_auto_refine_15mm_graceful_fallback_on_error(self):
        """Stage 3B: failed 1.5mm auto-refine falls back cleanly to fast_3mm results without failing job."""
        ct_path, mask_path = _make_synthetic_ct_and_mask(self.root)
        raw_bytes = ct_path.read_bytes()
        expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        settings = self._make_settings()
        app = create_app(settings)

        seen_fast_flags: list[bool | None] = []

        def fake_seg_with_timeout(_localize_input, seg_out_dir, _settings, series_uid=None, fast=None):
            seen_fast_flags.append(fast)
            if fast is False:
                raise TimeoutError('1.5mm timed out')
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            out_mask.write_bytes(mask_path.read_bytes())
            return out_mask

        broken_diag = _fake_diagnosis_result('T12', 'A4')
        broken_diag['ranked_vertebrae'][0]['raw_metrics']['relative_collapse_ratio'] = 0.20
        broken_diag['ranked_vertebrae'][0]['fusion_diagnostics'] = {'q_seg': 0.25}

        with (
            patch('web.backend.main.get_aospine_inference_engine', return_value=None),
            patch('web.backend.main.get_aospine_prototype_bank', return_value=None),
            patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg_with_timeout),
            patch('web.backend.pipeline.run_morphometry_and_classification', return_value=broken_diag),
            TestClient(app) as client,
        ):
            init_resp = client.post(
                '/api/uploads/init',
                json={'filename': 'study_fallback.nii.gz', 'total_size': len(raw_bytes), 'total_chunks': 1},
            )
            self.assertEqual(init_resp.status_code, 200, init_resp.text)
            upload_id = init_resp.json()['upload_id']
            put_resp = client.put(f'/api/uploads/{upload_id}/chunk/0', content=raw_bytes)
            self.assertEqual(put_resp.status_code, 200)

            comp = client.post(
                f'/api/uploads/{upload_id}/complete',
                json={'case_label': 'Ca Auto Refine Fallback', 'sha256': expected_sha256, 'fast': True},
            )
            self.assertEqual(comp.status_code, 200, comp.text)
            job_id = comp.json()['job_id']

            job_state = self._wait_job_terminal(client, job_id)
            self.assertEqual(job_state['status'], 'completed', job_state)
            self.assertEqual(seen_fast_flags, [True, False])

            res_json = client.get(f'/api/jobs/{job_id}/result').json()
            self.assertEqual(res_json['segmentation_mode'], 'fast_3mm')
            self.assertFalse(res_json['mask_refined_15mm'])
            self.assertGreaterEqual(len(res_json['mask_refine_reasons']), 1)
            self.assertIn('TimeoutError', res_json['mask_refine_fallback_reason'] or '')
            self.assertEqual(res_json['top1_level'], 'T12')
            self.assertEqual(res_json['top1_class'], 'A4')

    def test_folder_upload_batch_inspect_series_and_patient_name_toggle(self):
        zip_bytes = _build_dicom_zip_bytes(num_axial_slices=20)
        dicom_files: list[tuple[str, bytes]] = []
        with zipfile.ZipFile(io.BytesIO(zip_bytes), 'r') as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    dicom_files.append((info.filename, zf.read(info.filename)))
        self.assertGreaterEqual(len(dicom_files), 22)

        def fake_seg(localize_input, seg_out_dir, _settings, series_uid=None, fast=None, **_kwargs):
            from spinal_ct.ct_io import load_ct
            ct = load_ct(localize_input, series_uid=series_uid)
            arr = np.zeros(tuple(reversed(ct.GetSize())), dtype=np.uint8)
            arr[4:16, 2:6, 2:6] = LEVELS.index('L1') + 1
            m = sitk.GetImageFromArray(arr)
            m.CopyInformation(ct)
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            out_mask = seg_out_dir / 'vertebrae.nii.gz'
            sitk.WriteImage(m, str(out_mask))
            return out_mask

        app = create_app(self._make_settings())
        with (
            patch('web.backend.main.get_aospine_inference_engine', return_value=None),
            patch('web.backend.main.get_aospine_prototype_bank', return_value=None),
            patch('web.backend.pipeline._run_totalsegmentator', side_effect=fake_seg),
            patch('web.backend.pipeline.run_morphometry_and_classification', return_value=_fake_diagnosis_result('L1', 'A3')),
            TestClient(app) as client,
        ):
            # 1) Anonymized folder upload (patient_name omitted -> must stay None, not leak folder name)
            init_anon = client.post(
                '/api/uploads/init',
                json={'filename': 'Nguyen_Van_B', 'mode': 'folder', 'total_files': len(dicom_files)},
            )
            self.assertEqual(init_anon.status_code, 200, init_anon.text)
            uid_anon = init_anon.json()['upload_id']

            mid = len(dicom_files) // 2
            for batch in (dicom_files[:mid], dicom_files[mid:]):
                files_payload = [
                    ('files', (Path(rel).name, data, 'application/octet-stream'))
                    for rel, data in batch
                ]
                data_payload = {'paths': [f'Nguyen_Van_B/{rel}' for rel, _ in batch]}
                up = client.post(f'/api/uploads/{uid_anon}/files', files=files_payload, data=data_payload)
                self.assertEqual(up.status_code, 200, up.text)
                self.assertEqual(up.json()['files_written'], len(batch))

            insp = client.post(f'/api/uploads/{uid_anon}/inspect-series')
            self.assertEqual(insp.status_code, 200, insp.text)
            insp_json = insp.json()
            self.assertEqual(insp_json['kind'], 'dicom_folder')
            self.assertIsNotNone(insp_json['recommended_uid'])

            comp_anon = client.post(
                f'/api/uploads/{uid_anon}/complete',
                json={'series_uid': insp_json['recommended_uid'], 'fast': True},
            )
            self.assertEqual(comp_anon.status_code, 200, comp_anon.text)
            job_anon_id = comp_anon.json()['job_id']
            self.assertIsNone(comp_anon.json()['patient_name'])
            self._wait_job_terminal(client, job_anon_id)
            res_anon = client.get(f'/api/jobs/{job_anon_id}/result').json()
            self.assertIsNone(res_anon['patient_name'])
            self.assertNotIn('Nguyen_Van_B', client.get('/api/jobs').text)

            # 2) Folder upload with explicit patient_name (when anonymize toggle is off)
            init_named = client.post(
                '/api/uploads/init',
                json={'filename': 'Tran_Thi_C', 'mode': 'folder', 'total_files': len(dicom_files)},
            )
            uid_named = init_named.json()['upload_id']
            up_all = client.post(
                f'/api/uploads/{uid_named}/files',
                files=[('files', (Path(rel).name, data, 'application/octet-stream')) for rel, data in dicom_files],
                data={'paths': [f'Tran_Thi_C/{rel}' for rel, _ in dicom_files]},
            )
            self.assertEqual(up_all.status_code, 200, up_all.text)
            comp_named = client.post(
                f'/api/uploads/{uid_named}/complete',
                json={'patient_name': 'Tran_Thi_C', 'fast': True},
            )
            self.assertEqual(comp_named.status_code, 200, comp_named.text)
            job_named_id = comp_named.json()['job_id']
            self.assertEqual(comp_named.json()['patient_name'], 'Tran_Thi_C')
            self._wait_job_terminal(client, job_named_id)
            res_named = client.get(f'/api/jobs/{job_named_id}/result').json()
            self.assertEqual(res_named['patient_name'], 'Tran_Thi_C')

    def test_folder_upload_blocks_path_traversal_and_empty_folder(self):
        app = create_app(self._make_settings())
        with (
            patch('web.backend.main.get_aospine_inference_engine', return_value=None),
            patch('web.backend.main.get_aospine_prototype_bank', return_value=None),
            TestClient(app) as client,
        ):
            init = client.post('/api/uploads/init', json={'filename': 'safe_folder', 'mode': 'folder'})
            self.assertEqual(init.status_code, 200, init.text)
            uid = init.json()['upload_id']

            for bad_path in ('../evil.dcm', '/abs/evil.dcm', 'C:\\evil.dcm'):
                r = client.post(
                    f'/api/uploads/{uid}/files',
                    files=[('files', ('evil.dcm', b'123', 'application/octet-stream'))],
                    data={'paths': [bad_path]},
                )
                self.assertEqual(r.status_code, 400, f'Expected 400 for {bad_path}')
                self.assertIn('Unsafe relative upload path', r.json()['detail'])

            # Empty folder cannot be inspected or completed
            self.assertEqual(client.post(f'/api/uploads/{uid}/inspect-series').status_code, 400)
            self.assertEqual(client.post(f'/api/uploads/{uid}/complete').status_code, 400)


if __name__ == '__main__':
    unittest.main()
