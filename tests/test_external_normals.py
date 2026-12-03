"""Unit tests for External Normal Vertebra Ingestion and Anti-Noise Pipeline (Step 2.4)."""
import unittest
import tempfile
import json
import shutil
from pathlib import Path
import numpy as np

from spinal_ct.prototype_bank import (
    AOSpinePrototypeBank,
    extract_roi_prototype_features,
    SPINE_LEVELS,
)
from scripts.prepare_external_normals import (
    compute_mid_sagittal_heights,
)


class TestExternalNormals(unittest.TestCase):
    """Test anti-noise filtering and multi-scanner prototype bank distribution pooling."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.tmp_path = Path(self.temp_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_compute_mid_sagittal_heights(self):
        """Test geometric height ratio computation on synthetic 2D mask."""
        # Create a rectangular vertebra mask: 30 rows (Z) x 40 cols (Y)
        mask = np.zeros((60, 60), dtype=bool)
        mask[15:45, 10:50] = True
        ha_hp, hm_hp, h_tot, h_post = compute_mid_sagittal_heights(mask, sz_mm=1.0)
        self.assertAlmostEqual(ha_hp, 1.0, delta=0.05)
        self.assertAlmostEqual(hm_hp, 1.0, delta=0.05)
        self.assertAlmostEqual(h_post, 30.0, delta=1.0)

        # Create a wedged vertebra mask (anterior compressed to 15 rows)
        wedged = np.zeros((60, 60), dtype=bool)
        # Left (ant) is 15 rows, right (post) is 30 rows
        for col in range(10, 50):
            # linear interpolation from 15 to 30 height
            frac = (col - 10) / 40.0
            h = int(15 + frac * 15)
            wedged[30 - h // 2: 30 + h // 2, col] = True

        w_ha_hp, w_hm_hp, _, _ = compute_mid_sagittal_heights(wedged, sz_mm=1.0)
        self.assertLess(w_ha_hp, 0.70)

    def test_ingest_external_normals_weighted_pooling(self):
        """Test weighted pooled mean and variance calculation across scanners."""
        bank = AOSpinePrototypeBank()

        # Build initial bank from synthetic train records
        train_samples = []
        for i in range(10):
            train_samples.append({
                'sample_id': f"local_norm_{i}",
                'patient_id': f"pid_{i}",
                'level': 'T12',
                'aospine_class': 'Normal',
                'prototype_features': np.random.normal(loc=0.1, scale=0.05, size=16).tolist(),
            })
        for i in range(5):
            train_samples.append({
                'sample_id': f"local_frac_{i}",
                'patient_id': f"pid_f_{i}",
                'level': 'L1',
                'aospine_class': 'A3',
                'prototype_features': np.random.normal(loc=0.5, scale=0.1, size=16).tolist(),
            })

        train_sids = [s['sample_id'] for s in train_samples]
        train_pids = [s['patient_id'] for s in train_samples]
        bank.build_from_fold(
            samples=train_samples,
            train_sample_ids=train_sids,
            train_patient_ids=train_pids,
            fold_id=0,
        )

        initial_t12_mean = bank.normal_prototypes_by_level['T12']['mean'].copy()
        initial_t12_std = bank.normal_prototypes_by_level['T12']['std'].copy()
        self.assertEqual(bank.external_ingested_count, 0)

        # Prepare external manifest with synthetic clean normals
        ext_dir = self.tmp_path / "external_rois"
        ext_dir.mkdir()
        ext_samples = []
        for i in range(20):
            ext_samples.append({
                'sample_id': f"ext_s{i:04d}_T12",
                'patient_id': f"totalseg_s{i:04d}",
                'level': 'T12',
                'aospine_class': 'Normal',
                'prototype_features': np.random.normal(loc=0.3, scale=0.08, size=16).tolist(),
            })
        for i in range(15):
            ext_samples.append({
                'sample_id': f"ext_s{i:04d}_L1",
                'patient_id': f"totalseg_s{i:04d}",
                'level': 'L1',
                'aospine_class': 'Normal',
                'prototype_features': np.random.normal(loc=0.25, scale=0.08, size=16).tolist(),
            })

        manifest = {
            'total_clean_normals': len(ext_samples),
            'samples': ext_samples,
        }
        (ext_dir / "manifest.json").write_text(json.dumps(manifest), encoding='utf-8')

        # Ingest external normals with weight w = 0.4
        ingested = bank.ingest_external_normals(ext_dir, external_weight=0.4)
        self.assertEqual(ingested, len(ext_samples))
        self.assertEqual(bank.external_ingested_count, len(ext_samples))

        # Check updated mean & std
        updated_t12_mean = bank.normal_prototypes_by_level['T12']['mean']
        updated_t12_std = bank.normal_prototypes_by_level['T12']['std']

        # Mean shifted towards external distribution
        self.assertFalse(np.allclose(initial_t12_mean, updated_t12_mean))
        # Variance floor strictly respected (>= 0.25)
        self.assertTrue(np.all(updated_t12_std >= 0.25))
        # No NaNs or infinities
        self.assertFalse(np.isnan(updated_t12_mean).any())
        self.assertFalse(np.isnan(updated_t12_std).any())

        # Test Save & Load roundtrip
        save_file = self.tmp_path / "bank.json"
        bank.save(save_file)

        loaded_bank = AOSpinePrototypeBank().load(save_file)
        self.assertEqual(loaded_bank.external_ingested_count, len(ext_samples))
        np.testing.assert_allclose(loaded_bank.normal_prototypes_by_level['T12']['mean'], updated_t12_mean)
        np.testing.assert_allclose(loaded_bank.normal_prototypes_by_level['T12']['std'], updated_t12_std)

    def test_ingest_verse_normals_alias(self):
        """Test ingest_verse_normals backward compatibility alias."""
        bank = AOSpinePrototypeBank()
        # Empty dir returns 0
        empty_dir = self.tmp_path / "empty"
        empty_dir.mkdir()
        # Should raise RuntimeError if called before bank is built
        with self.assertRaises(RuntimeError):
            bank.ingest_verse_normals(empty_dir)

    def test_ingest_external_normals_no_global_leakage_into_empty_local_levels(self):
        """Verify C3-T9 (old_cnt=0) never mixes T10-L5 global prototype and predict() exposes level_matched."""
        rng = np.random.default_rng(77)
        samples = []
        levels_local = ('T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5')
        for idx, lvl in enumerate(levels_local):
            for k in range(4):
                feat = rng.normal(0.0, 0.1, 16).astype(np.float32)
                samples.append({
                    'sample_id': f'LOCAL_{lvl}_{k}',
                    'patient_id': f'PID_LOCAL_{lvl}_{k}',
                    'level': lvl,
                    'aospine_class': 'Normal',
                    'prototype_features': feat.tolist(),
                })
        samples.append({
            'sample_id': 'LOCAL_L1_A3',
            'patient_id': 'PID_LOCAL_L1_A3',
            'level': 'L1',
            'aospine_class': 'A3',
            'prototype_features': np.full(16, 3.0, dtype=np.float32).tolist(),
        })

        bank = AOSpinePrototypeBank()
        bank.build_from_fold(
            samples=samples,
            train_sample_ids=[s['sample_id'] for s in samples],
            train_patient_ids=[s['patient_id'] for s in samples],
            fold_id=0,
        )
        old_global_cnt = bank.global_normal_prototype['count']

        ext_dir = self.tmp_path / "ext_c3_l5"
        ext_dir.mkdir()
        c5_feats = [
            (np.full(16, 5.0, dtype=np.float32) + rng.normal(0.0, 0.05, 16).astype(np.float32))
            for _ in range(3)
        ]
        t12_feats = [np.full(16, 0.5, dtype=np.float32) for _ in range(2)]
        ext_samples = [
            {
                'sample_id': f'ext_c5_{i}',
                'patient_id': f'totalseg_c5_{i}',
                'level': 'C5',
                'aospine_class': 'Normal',
                'prototype_features': f.tolist(),
            }
            for i, f in enumerate(c5_feats)
        ] + [
            {
                'sample_id': f'ext_t12_{i}',
                'patient_id': f'totalseg_t12_{i}',
                'level': 'T12',
                'aospine_class': 'Normal',
                'prototype_features': f.tolist(),
            }
            for i, f in enumerate(t12_feats)
        ]
        (ext_dir / "manifest.json").write_text(
            json.dumps({'total_clean_normals': len(ext_samples), 'samples': ext_samples}),
            encoding='utf-8',
        )

        ingested = bank.ingest_external_normals(ext_dir, external_weight=0.3)
        self.assertEqual(ingested, len(ext_samples))

        # C5 had 0 local samples -> must match standardized external mean directly (~9.3), NOT mixed 70% with global (~0.0)
        expected_c5_raw = np.mean(np.stack(c5_feats, axis=0), axis=0)
        expected_c5_z = np.mean((np.stack(c5_feats, axis=0) - bank.feature_mean) / bank.feature_std, axis=0)
        np.testing.assert_allclose(bank.normal_prototypes_by_level['C5']['mean'], expected_c5_z, atol=1e-4)
        self.assertEqual(bank.normal_prototypes_by_level['C5']['count'], 3)
        self.assertTrue(np.all(bank.normal_prototypes_by_level['C5']['std'] >= 0.25))

        # Global normal prototype must ONLY pool T10-L5 (+2 from T12, +0 from C5)
        self.assertEqual(bank.global_normal_prototype['count'], old_global_cnt + 2)

        # predict() returns level_matched=True for C5 and level_matched=False for missing C6
        pred_c5 = bank.predict(expected_c5_raw, level='C5')
        self.assertTrue(pred_c5['level_matched'])
        self.assertEqual(pred_c5['reference_level'], 'C5')
        self.assertLess(pred_c5['p_anomaly'], 0.30)
        pred_c6 = bank.predict(expected_c5_raw, level='C6')
        self.assertFalse(pred_c6['level_matched'])
        self.assertEqual(pred_c6['reference_level'], 'global')


if __name__ == '__main__':
    unittest.main()
