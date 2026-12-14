"""Integration tests for Direction C (Stage 3): Three-Pillar AI Fusion in Production.

Tests the end-to-end integration of:
1. Production AOSpinePrototypeBank singleton and graceful fallback.
2. BodySession 3-Pillar fusion (Rules + Prototype Bank + CNN) with signature caching.
3. SpineSession multi-vertebra sequence triage and ranking.
4. Export verification (features.csv with p_anomaly, prototype_class, triggered_guards,
   and report.html with 3-pillar breakdown).
5. Execution latency benchmark on CPU.
"""
from __future__ import annotations

import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from spinal_ct.body_region import BodyPlane
from spinal_ct.morphometry import (
    BodySession,
    SpineSession,
    get_aospine_prototype_bank,
    get_aospine_inference_engine,
    save_session,
)


def make_dummy_production_session(
    level: str = 'L1',
    fracture_type: str = 'normal',
    spacing_xy: tuple[float, float] = (1.0, 1.0),
) -> BodySession:
    """Create a 2D BodySession with realistic parasagittal slices for 2.5D feature extraction."""
    shape = (80, 80)
    plane = BodyPlane(
        origin_lps_mm=(0.0, 0.0, 0.0),
        u_lps=(0.0, 1.0, 0.0),
        v_lps=(0.0, 0.0, 1.0),
        spacing_xy_mm=spacing_xy,
        size_xy=shape,
    )
    ct = np.full(shape, 100.0, dtype=np.float32)
    valid = np.ones(shape, dtype=bool)
    hint = np.zeros(shape, dtype=bool)

    # Vertebral body region: col 15..45, row 20..60
    hint[20:60, 15:45] = True
    ct[20:60, 15:45] = 400.0

    # Spinal canal (CSF / soft tissue): col 46..58
    ct[20:60, 46:58] = 30.0

    # Posterior arch / spinous process: col 60..75, row 35..45
    hint[35:45, 60:75] = True
    ct[35:45, 60:75] = 350.0

    mask = np.zeros(shape, dtype=bool)
    mask[20:60, 15:45] = True

    if fracture_type == 'burst':
        # Retropulsion into canal + anterior collapse
        ct[30:50, 46:54] = 380.0
        mask[30:50, 46:54] = False
        landmarks = [
            [15.0, 36.0], [15.0, 24.0],  # Ha = 12 mm
            [30.0, 36.0], [30.0, 24.0],  # Hm = 12 mm
            [45.0, 36.0], [45.0, 24.0],  # Hp = 12 mm
        ]
    elif fracture_type == 'wedge':
        # Pure anterior wedge
        landmarks = [
            [15.0, 38.0],  # AS collapsed
            [15.0, 22.0],  # AI
            [30.0, 48.0],  # MS
            [30.0, 22.0],  # MI
            [45.0, 58.0],  # PS
            [45.0, 22.0],  # PI
        ]
    else:  # Normal vertebra
        landmarks = [
            [15.0, 58.0],  # AS
            [15.0, 22.0],  # AI
            [30.0, 58.0],  # MS
            [30.0, 22.0],  # MI
            [45.0, 58.0],  # PS
            [45.0, 22.0],  # PI
        ]

    # Dummy parasagittal slices (-4mm, 0mm, +4mm)
    parasagittal_slices = [
        np.array(ct, copy=True),
        np.array(ct, copy=True),
        np.array(ct, copy=True),
    ]

    session = BodySession(
        input_fingerprint='test_3pillar_fp',
        level=level,
        source_kind='Baseline',
        plane=plane,
        ct=ct,
        valid=valid,
        hint=hint,
        mask=mask,
        landmarks=landmarks,
        age_group='adult',
        parasagittal_slices=parasagittal_slices,
    )

    if fracture_type == 'burst':
        session.retropulsion = {
            'delta_posterior_mm': 3.8,
            'canal_encroachment_ratio': 0.25,
            'canal_line_points': [[45.0, 10.0], [45.0, 70.0]],
            'is_retropulsed': True,
            'retropulsed_bone_mask': np.zeros(shape, bool),
        }

    return session


class TestProductionThreePillarIntegration(unittest.TestCase):
    """Test Three-Pillar AI Fusion in Production Core."""

    def test_prototype_bank_singleton_and_graceful_fallback(self):
        """Test singleton loading and fallback when prototype file is absent."""
        bank = get_aospine_prototype_bank()
        self.assertIsNotNone(bank, "Production prototype bank should load from models/aospine_prototype_bank.json")
        self.assertGreater(len(bank.normal_prototypes_by_level), 0, "Bank should have normal prototypes")
        self.assertIn('L1', bank.normal_prototypes_by_level)
        self.assertIn('T12', bank.normal_prototypes_by_level)

        # Test fallback with non-existent file
        import spinal_ct.morphometry as morph
        morph._PROTOTYPE_BANK = None
        bank_fallback = morph.get_aospine_prototype_bank(bank_path=Path(tempfile.gettempdir()) / 'nonexistent_bank.json')
        self.assertIsNone(bank_fallback, "Should gracefully return None if bank file not found")
        # Reset
        morph._PROTOTYPE_BANK = None
        bank_restored = morph.get_aospine_prototype_bank()
        self.assertIsNotNone(bank_restored)

    def test_body_session_3pillar_fusion_caching(self):
        """Test BodySession recompute produces 3-pillar diagnostics and caches correctly."""
        session = make_dummy_production_session('L1', fracture_type='normal')
        res = session.recompute_aospine_classification()

        self.assertIn('predicted_class', res)
        self.assertIn('fusion_diagnostics', res)
        diag = res['fusion_diagnostics']

        # Prototype bank check
        self.assertIn('prototype_result', diag)
        proto_res = diag['prototype_result']
        if proto_res:
            self.assertIn('p_anomaly', proto_res)
            self.assertIn('predicted_class', proto_res)
            self.assertGreaterEqual(proto_res['p_anomaly'], 0.0)
            self.assertLessEqual(proto_res['p_anomaly'], 1.0)

        # Biomechanical guards check
        self.assertIn('triggered_guards', diag)
        self.assertIsInstance(diag['triggered_guards'], list)

        # Verify caching
        sig_before = session._cached_proto_sig
        self.assertIsNotNone(sig_before)
        res_before = session._cached_proto_result
        self.assertIsNotNone(res_before)

        # Second recompute should use cache
        res2 = session.recompute_aospine_classification()
        self.assertIs(session._cached_proto_result, res_before)

        # Invalidate directly should clear cached signature
        session.invalidate()
        self.assertIsNone(session._cached_proto_sig)
        self.assertIsNone(session._cached_proto_result)

        # Changing landmarks recomputes and yields a new signature
        session.set_landmarks([[15.0, 50.0]] + session.landmarks[1:])
        self.assertIsNotNone(session._cached_proto_sig)
        self.assertNotEqual(session._cached_proto_sig, sig_before)

    def test_save_session_exports_3pillar_diagnostics(self):
        """Test save_session generates features.csv and report.html with 3-pillar details."""
        session = make_dummy_production_session('T12', fracture_type='wedge')
        session.approve()
        session.recompute_aospine_classification()

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / 'T12'
            save_session(session, out_path, samples=500, seed=42)

            # 1. Check features.csv
            csv_path = out_path / 'features.csv'
            self.assertTrue(csv_path.is_file(), "features.csv must exist")
            with csv_path.open('r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                row = next(reader)
                self.assertIn('p_anomaly', row)
                self.assertIn('prototype_class', row)
                self.assertIn('triggered_guards', row)
                self.assertIn('aospine_class', row)

            # 2. Check report.html
            html_path = out_path / 'report.html'
            self.assertTrue(html_path.is_file(), "report.html must exist")
            html_content = html_path.read_text(encoding='utf-8')
            self.assertIn('Kiến trúc Hợp nhất 3 Trụ cột (Three-Pillar AI Fusion)', html_content)
            self.assertIn('Trụ cột 1: Luật Hình thái 3D (Geometric Rules)', html_content)
            self.assertIn('Trụ cột 2: Ngân hàng Mẫu 2 Bước', html_content)
            self.assertIn('Trụ cột 3: Mạng Nơ-ron 2.5D Dual-Stream CNN', html_content)
            self.assertIn('Chốt bảo vệ Cơ sinh học (Guards)', html_content)
            if get_aospine_inference_engine() is not None:
                self.assertIn('P_frac=', html_content)
                self.assertNotIn('Không khả dụng (Chạy Fallback)', html_content)

            # 3. Check measurements.json
            meas_path = out_path / 'measurements.json'
            self.assertTrue(meas_path.is_file(), "measurements.json must exist")
            meas_data = json.loads(meas_path.read_text(encoding='utf-8'))
            self.assertIn('aospine', meas_data)
            self.assertIn('fusion_diagnostics', meas_data['aospine'])

    def test_spine_session_multi_level_3pillar_triage(self):
        """Test multi-vertebra sequence triage and ranking in SpineSession."""
        s_t11 = make_dummy_production_session('T11', fracture_type='normal')
        s_t12 = make_dummy_production_session('T12', fracture_type='burst')
        s_l1 = make_dummy_production_session('L1', fracture_type='normal')

        spine = SpineSession(patient_id='PT_TEST_001')
        spine.add_session(s_t11)
        spine.add_session(s_t12)
        spine.add_session(s_l1)

        result = spine.recompute_aospine_classification()
        ranked = result['ranked_vertebrae']
        psum = result['patient_summary']

        self.assertEqual(len(ranked), 3)
        # T12 should be ranked #1 due to burst severity
        self.assertEqual(ranked[0]['level'], 'T12')
        self.assertEqual(ranked[0]['rank'], 1)
        self.assertEqual(psum['primary_lesion_level'], 'T12')
        self.assertTrue(psum['has_surgical_instability'])

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_root = Path(tmp_dir) / 'do_than_dot'
            s_t11.approve()
            s_t12.approve()
            s_l1.approve()
            spine.save_session(out_root, samples=200, seed=42)

            summary_file = out_root / 'spine_patient_summary.json'
            self.assertTrue(summary_file.is_file())
            sum_doc = json.loads(summary_file.read_text(encoding='utf-8'))
            self.assertEqual(sum_doc['patient_summary']['primary_lesion_level'], 'T12')
            self.assertEqual(len(sum_doc['ranked_vertebrae']), 3)

    def test_whole_spine_recompute_latency_cpu(self):
        """Verify real-time performance: whole-spine (8 levels T10-L5) recompute < 100 ms on CPU."""
        levels = ['T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']
        spine = SpineSession(patient_id='PT_PERF_TEST')
        for lvl in levels:
            spine.add_session(make_dummy_production_session(lvl, fracture_type='normal'))

        # Warm-up
        spine.recompute_aospine_classification()

        # Benchmark
        t0 = time.perf_counter()
        res = spine.recompute_aospine_classification()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 100.0, f"Whole spine recompute took {elapsed_ms:.2f} ms, expected < 100 ms")
        self.assertEqual(len(res['ranked_vertebrae']), 8)

    def test_out_of_domain_level_skips_ai_and_triage_prefers_t10_l5(self):
        """Verify whole-spine C3-T9 runs regional_2pillar (Rules + level_matched Proto, NO CNN OOD) and ranks lesion Top-1."""
        s_t5 = make_dummy_production_session('T5', fracture_type='burst')
        s_t12 = make_dummy_production_session('T12', fracture_type='normal')
        s_c1 = make_dummy_production_session('C1', fracture_type='normal')

        mock_engine = MagicMock()
        mock_engine.predict_batch.side_effect = lambda body_rois, arch_rois: (
            [{'p_fracture': 0.05, 'p_pw': 0.05, 'p_ep2': 0.05, 'p_post_tb': 0.05, 'p_ant_tb': 0.05, 'p_trans': 0.05}
             for _ in body_rois],
            [],
        )
        mock_bank = MagicMock()
        mock_bank.predict.side_effect = lambda feats, level=None: {
            'level': level,
            'level_matched': (level == 'T5'),
            'is_anomaly': (level == 'T5'),
            'p_anomaly': 0.88 if level == 'T5' else 0.10,
            'predicted_class': 'A3' if level == 'T5' else 'Normal',
            'reference_level': level or 'L1',
            'class_probabilities': {'A3': 0.78, 'Normal': 0.12} if level == 'T5' else {'Normal': 0.90},
        }

        spine = SpineSession(patient_id='PT_WHOLE_SPINE')
        spine.add_session(s_c1)
        spine.add_session(s_t5)
        spine.add_session(s_t12)

        res = spine.recompute_aospine_classification(
            inference_engine=mock_engine,
            prototype_bank=mock_bank,
        )

        # C1 is anatomical reference -> excluded from AO Spine ranking (severity = 0, ranked last)
        self.assertEqual(s_c1.aospine.get('ai_mode'), 'anatomical_reference')
        self.assertEqual(s_c1.aospine.get('predicted_class'), 'C1 (Cổ trên · Tham chiếu)')
        self.assertEqual(s_c1.aospine.get('lesion_severity_score'), 0.0)
        self.assertEqual(spine.ranked_vertebrae[-1]['level'], 'C1')

        # T5 (C3-T9) uses regional_2pillar: Rules + level-matched Prototype Bank, NO CNN call (batch only saw T12)
        self.assertFalse(s_t5.aospine.get('is_out_of_aospine_scope', False))
        self.assertEqual(s_t5.aospine.get('ai_mode'), 'regional_2pillar')
        self.assertEqual(s_t5.aospine['fusion_diagnostics'].get('raw_p_dl'), {})
        self.assertEqual(s_t5.aospine['fusion_diagnostics']['prototype_result'].get('reference_level'), 'T5')
        self.assertEqual(mock_engine.predict_batch.call_count, 1)
        self.assertEqual(len(mock_engine.predict_batch.call_args[0][0]), 1)

        # T5 burst vs T12 normal -> T5 ranks Top-1
        self.assertEqual(spine.patient_summary['primary_lesion_level'], 'T5')
        self.assertEqual(res['ranked_vertebrae'][0]['level'], 'T5')

    def test_render_body_title_compact(self):
        """Verify draw_body produces concise AO titles across C3-L5 and anatomical reference title for S1/C1."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from spinal_ct.morphometry_render import draw_body

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
        try:
            # 1. Thoracolumbar level
            s_l1 = make_dummy_production_session('L1', fracture_type='normal')
            s_l1.recompute_aospine_classification()
            draw_body(ax1, s_l1)
            t1 = ax1.get_title()
            self.assertIn('L1', t1)
            self.assertIn('AO:', t1)
            self.assertLessEqual(len(t1), 45)

            # 2. Upper/mid thoracic level (now classifies AO Spine via regional_2pillar)
            s_t5 = make_dummy_production_session('T5', fracture_type='normal')
            s_t5.recompute_aospine_classification()
            draw_body(ax2, s_t5)
            t2 = ax2.get_title()
            self.assertIn('T5', t2)
            self.assertIn('AO:', t2)
            self.assertLessEqual(len(t2), 45)

            # 3. Anatomical reference level (C1)
            s_c1 = make_dummy_production_session('C1', fracture_type='normal')
            s_c1.recompute_aospine_classification()
            draw_body(ax3, s_c1)
            t3 = ax3.get_title()
            self.assertIn('C1', t3)
            self.assertIn('Tham chiếu giải phẫu', t3)
            self.assertLessEqual(len(t3), 45)
        finally:
            plt.close(fig)

    def test_cervical_and_upper_thoracic_regional_thresholds_and_cnn_ood_guard(self):
        """Verify C3-C7 & T1-T9 regional biomechanical thresholds and strict OOD CNN block."""
        from spinal_ct.aospine_fusion import fuse_vertebra_concept_probabilities
        from spinal_ct.aospine_rules import evaluate_aospine_decision_tree

        # 1. C4 translation 3.9mm with vertebral body trauma (not is_body_intact) >= cervical 3.8mm -> Type C;
        # L4 intact body with translation 4.0mm < lumbar threshold -> Normal
        c4_metrics = {
            'level': 'C4',
            'q_seg': 0.85,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.0,
            'translation_mm': 3.9,
            'relative_collapse_ratio': 0.82,
            'ha_hp_ratio': 0.78,
            'hm_hp_ratio': 0.90,
            'upper_endplate_deformity_mm': 0.5,
            'lower_endplate_deformity_mm': 0.5,
        }
        l4_metrics = {
            'level': 'L4',
            'q_seg': 0.85,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.0,
            'translation_mm': 4.0,
            'relative_collapse_ratio': 0.95,
            'ha_hp_ratio': 0.95,
            'hm_hp_ratio': 0.95,
            'upper_endplate_deformity_mm': 0.5,
            'lower_endplate_deformity_mm': 0.5,
        }

        # Even if bogus OOD CNN probs are passed for C4, fusion must ignore them
        c4_probs, c4_diag = fuse_vertebra_concept_probabilities(
            c4_metrics,
            dl_probs={'p_fracture': 0.01, 'p_pw': 0.99, 'p_post_tb': 0.99, 'p_ant_tb': 0.01, 'p_trans': 0.01, 'p_ep2': 0.01},
        )
        self.assertEqual(c4_diag['ai_mode'], 'regional_2pillar')
        self.assertEqual(c4_diag['raw_p_dl'], {})
        c4_eval = evaluate_aospine_decision_tree(c4_metrics, fused_concept_probs=c4_probs)
        self.assertEqual(c4_eval['predicted_class'], 'C')

        l4_probs, _ = fuse_vertebra_concept_probabilities(l4_metrics)
        l4_eval = evaluate_aospine_decision_tree(l4_metrics, fused_concept_probs=l4_probs)
        self.assertEqual(l4_eval['predicted_class'], 'Normal')

        # 2. C5 unmatched prototype fallback (level_matched=False) must NOT be fed into BodySession fusion
        s_c5 = make_dummy_production_session('C5', fracture_type='normal')
        unmatched_bank = MagicMock()
        unmatched_bank.predict.return_value = {
            'level': 'C5',
            'level_matched': False,
            'is_anomaly': True,
            'p_anomaly': 0.99,
            'predicted_class': 'C',
            'reference_level': 'global_normal_prototype',
            'class_probabilities': {'C': 0.95},
        }
        s_c5.recompute_aospine_classification(prototype_bank=unmatched_bank)
        self.assertEqual(s_c5.aospine['fusion_diagnostics'].get('prototype_result'), {})
        self.assertEqual(s_c5.aospine['predicted_class'], 'Normal')

    def test_phase53_detect_broken_spine_mask_triggers_on_geometry_only(self):
        """Detect poor segmentation geometry, ratios and internal level gaps without using labels."""
        from spinal_ct.localization import AOSPINE_TARGET_LEVELS
        from scripts.run_batch_diagnosis import detect_broken_spine_mask

        def vertebra(level, *, q_seg=0.90, rel_coll=0.90, ha_hp=1.00, hm_hp=1.00):
            return {
                'level': level,
                'ai_mode': 'full_3pillar',
                'is_fov_truncated': False,
                'raw_metrics': {
                    'relative_collapse_ratio': rel_coll,
                    'ha_hp_ratio': ha_hp,
                    'hm_hp_ratio': hm_hp,
                },
                'fusion_diagnostics': {'q_seg': q_seg},
            }

        broken = {
            'ranked_vertebrae': [
                vertebra('T10', q_seg=0.39),
                vertebra('T11', ha_hp=1.81),
                vertebra('T12'),
                vertebra('L2'),
            ],
        }
        reasons = detect_broken_spine_mask(broken)
        self.assertTrue(any('q_seg=0.390 < 0.40' in reason for reason in reasons))
        self.assertTrue(any('ha_hp_ratio=1.810 > 1.80' in reason for reason in reasons))
        self.assertTrue(any('L1' in reason for reason in reasons))

        normal = {
            'ranked_vertebrae': [vertebra(level) for level in AOSPINE_TARGET_LEVELS],
        }
        self.assertEqual(detect_broken_spine_mask(normal), [])

    def test_phase53b_detect_broken_spine_mask_ignores_fov_border_level(self):
        from spinal_ct.localization import AOSPINE_TARGET_LEVELS
        from scripts.run_batch_diagnosis import detect_broken_spine_mask

        def vertebra(level):
            return {
                'level': level,
                'ai_mode': 'full_3pillar',
                'predicted_class': 'A1',
                'raw_metrics': {
                    'relative_collapse_ratio': 0.90,
                    'ha_hp_ratio': 1.00,
                    'hm_hp_ratio': 1.00,
                },
                'fusion_diagnostics': {'q_seg': 0.90},
            }

        border = vertebra(AOSPINE_TARGET_LEVELS[0])
        border['predicted_class'] = 'Ngoài vùng khảo sát (Chạm biên CT)'
        border['fusion_diagnostics']['q_seg'] = 0.10
        normal = [vertebra(level) for level in AOSPINE_TARGET_LEVELS[1:]]

        self.assertEqual(
            detect_broken_spine_mask({'ranked_vertebrae': [border, *normal]}),
            [],
        )

    def test_phase53_fusion_preserves_raw_dl_fracture_probability(self):
        from spinal_ct.aospine_fusion import fuse_vertebra_concept_probabilities

        fused_probs, _ = fuse_vertebra_concept_probabilities(
            {
                'level': 'T10',
                'q_seg': 0.90,
                'ha_hp_ratio': 1.00,
                'hm_hp_ratio': 1.00,
                'relative_collapse_ratio': 1.00,
                'delta_posterior_mm': 0.0,
                'translation_mm': 0.0,
            },
            dl_probs={
                'p_fracture': 0.71234,
                'p_pw': 0.10,
                'p_ep2': 0.10,
                'p_post_tb': 0.10,
                'p_ant_tb': 0.10,
                'p_trans': 0.10,
            },
        )
        self.assertEqual(fused_probs['dl_p_fracture'], 0.7123)

    def test_body_session_source_ct_roi_parity_and_signature(self):
        """Hotfix 3.2 Task 1: source_ct gives 80x80mm full context + true Axial Ch3 without altering _signature."""
        import SimpleITK as sitk
        from spinal_ct.body_region import propose_plane, sample_plane, sample_parasagittal_slices
        from spinal_ct.morphometry import ct_fingerprint

        # Build synthetic 3D LPS CT (Z=100, Y=100, X=60) with T12, L1, L2 bodies + canal
        vol = np.full((100, 100, 60), -200.0, dtype=np.float32)
        lbl = np.zeros((100, 100, 60), dtype=np.uint8)
        # Body block cols Y=30..55, X=20..40 for three levels T12(14), L1(15), L2(16)
        vol[65:85, 30:55, 20:40] = 420.0
        vol[38:58, 30:55, 20:40] = 420.0
        vol[12:32, 30:55, 20:40] = 420.0
        lbl[65:85, 30:55, 20:40] = 14
        lbl[38:58, 30:55, 20:40] = 15
        lbl[12:32, 30:55, 20:40] = 16
        # Posterior elements
        vol[38:58, 70:82, 27:33] = 360.0

        ct_img = sitk.GetImageFromArray(vol)
        ct_img.SetSpacing((1.0, 1.0, 1.0))
        lbl_img = sitk.GetImageFromArray(lbl)
        lbl_img.SetSpacing((1.0, 1.0, 1.0))

        # propose_plane keeps default margin_mm=5.0
        plane = propose_plane(ct_img, lbl_img, 15)
        self.assertLessEqual(max(plane.size_xy), 60)

        ct_slice, valid_s, hint = sample_plane(ct_img, plane, lbl_img, 15)
        para = sample_parasagittal_slices(ct_img, plane)
        fp = ct_fingerprint(ct_img)

        sess_2d = BodySession(fp, 'L1', 'Baseline', plane, ct_slice, valid_s, hint,
                              mask=hint.copy(), age_group='adult', parasagittal_slices=para)
        sess_3d = BodySession(fp, 'L1', 'Baseline', plane, ct_slice, valid_s, hint,
                              mask=hint.copy(), age_group='adult', parasagittal_slices=para,
                              source_ct=ct_img)

        self.assertEqual(sess_2d._signature(), sess_3d._signature())

        roi2d_body, _ = sess_2d.extract_dualstream_rois()
        roi3d_body, _ = sess_3d.extract_dualstream_rois()

        # 2D clipped plane has substantial zero (-1024 HU) border padding at top/bottom,
        # whereas 3D wide extraction captures adjacent T12 & L2 context (> -200 HU)
        self.assertGreater(float(np.mean(roi2d_body[0] == 0.0)), float(np.mean(roi3d_body[0] == 0.0)))
        # Ch 3 (Axial bone window vs 2D sagittal soft-tissue window) must differ substantially
        self.assertFalse(np.allclose(roi2d_body[3], roi3d_body[3]))

    def test_run_batch_diagnosis_oof_fold_resolution_and_singleton_isolation(self):
        """Hotfix 3.3 / Phase 4.2: OOF batch mode excludes non-CSV folders and keeps singletons None."""
        import SimpleITK as sitk
        import torch
        from unittest.mock import patch
        import spinal_ct.morphometry as morph
        from spinal_ct.aospine_model import DualStreamAOSpineNet
        from spinal_ct.prototype_bank import AOSpinePrototypeBank
        from scripts.run_batch_diagnosis import resolve_oof_fold_for_patient, run_batch_diagnosis

        splits = {
            'rare_class_challenge_set': ['huynhtriet', 'havanquyet'],
            'folds': [
                {'fold_id': 0, 'val_patient_ids': ['patalpha'], 'train_patient_ids': ['patbeta']},
                {'fold_id': 1, 'val_patient_ids': ['patbeta'], 'train_patient_ids': ['patalpha']},
            ],
        }
        self.assertEqual(resolve_oof_fold_for_patient('patalpha', splits), (0, True, False))
        self.assertEqual(resolve_oof_fold_for_patient('patbeta', splits), (1, True, False))
        self.assertEqual(resolve_oof_fold_for_patient('huynhtriet', splits), (0, True, True))
        self.assertEqual(resolve_oof_fold_for_patient('alal', splits), (None, False, False))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_root = tmp / 'raw'
            out_root = tmp / 'output'
            models_dir = tmp / 'models'
            banks_dir = tmp / 'banks'
            models_dir.mkdir(parents=True)
            banks_dir.mkdir(parents=True)

            # CSV with only pat_alpha (A3 L1) and pat_beta (A4 L2); A4/a lal is absent from CSV
            (raw_root / 'A3' / 'pat alpha').mkdir(parents=True)
            (raw_root / 'A4' / 'pat beta').mkdir(parents=True)
            (raw_root / 'A4' / 'a lal').mkdir(parents=True)
            (raw_root / 'data ngay 27.09.2026.csv').write_text(
                'STT,Tên,Đốt gãy,phân loại,ID,kèm theo\n'
                '1,pat alpha,L1,A3,P01,\n'
                '2,pat beta,L2,A4,P02,\n',
                encoding='utf-8',
            )
            splits_file = tmp / 'splits.json'
            splits_file.write_text(json.dumps(splits), encoding='utf-8')

            # Create minimal synthetic 3D CT/mask shared via patched DICOM loader
            from spinal_ct.localization import LEVELS
            vol = np.full((90, 80, 60), -200.0, dtype=np.float32)
            lbl = np.zeros((90, 80, 60), dtype=np.uint8)
            for z0, lvl_name in [(62, 'T12'), (38, 'L1'), (14, 'L2')]:
                lid = LEVELS.index(lvl_name) + 1
                vol[z0:z0 + 16, 15:35, 20:40] = 400.0
                lbl[z0:z0 + 16, 15:35, 20:40] = lid
                vol[z0 + 4:z0 + 12, 46:60, 27:33] = 350.0
                lbl[z0 + 4:z0 + 12, 46:60, 27:33] = lid
            ct_img = sitk.GetImageFromArray(vol)
            lbl_img = sitk.GetImageFromArray(lbl)

            for slug in ('pat_alpha', 'pat_beta', 'a_lal'):
                m_dir = out_root / slug / 'dinh_vi_cot_song' / 'run_fast_test'
                m_dir.mkdir(parents=True)
                sitk.WriteImage(lbl_img, str(m_dir / 'vertebrae.nii.gz'))

            # Save two fold checkpoints and two fold prototype banks
            for fid, trained_pid in [(0, 'patbeta'), (1, 'patalpha')]:
                net = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
                torch.save(net.state_dict(), str(models_dir / f'aospine_dualstream_fold{fid}.pt'))
                bank = AOSpinePrototypeBank()
                dummy_feats = np.ones((2, 16), dtype=np.float32)
                dummy_feats[1] *= 2.0
                samples = [
                    {'sample_id': f'{trained_pid}_T12', 'patient_id': trained_pid, 'level': 'T12', 'aospine_class': 'Normal', 'prototype_features': dummy_feats[0].tolist()},
                    {'sample_id': f'{trained_pid}_L1', 'patient_id': trained_pid, 'level': 'L1', 'aospine_class': 'A3', 'prototype_features': dummy_feats[1].tolist()},
                ]
                bank.build_from_fold(samples, {s['sample_id'] for s in samples}, {trained_pid}, fold_id=fid)
                bank.save(banks_dir / f'bank_fold_{fid}.json')

            morph._INFERENCE_ENGINE = None
            morph._PROTOTYPE_BANK = None
            fake_ser = {'uid': '1.2.3.4', 'slices': 60, 'kernel': 'BONEPLUS', 'axial': True}

            with patch('scripts.run_batch_diagnosis.select_best_series', return_value=fake_ser), \
                 patch('scripts.run_batch_diagnosis.load_ct', return_value=ct_img):
                summary = run_batch_diagnosis(
                    force=True,
                    oof=True,
                    splits_path=splits_file,
                    models_dir=models_dir,
                    banks_dir=banks_dir,
                    raw_root=raw_root,
                    output_root=out_root,
                )

            self.assertEqual(summary['evaluation_mode'], '5fold_oof')
            self.assertTrue(summary['singleton_isolated'])
            self.assertEqual(summary['evaluated_cases'], 2)
            self.assertEqual(summary['unlabeled_cases_count'], 0)
            self.assertEqual(summary['skipped_unlabeled_oof'], ['A4/a lal'])
            self.assertEqual(summary['failure_count'], 0)
            self.assertIsNone(summary['classification_7class_with_controls'])
            self.assertIsNone(summary['lesion_detection']['specificity'])
            self.assertIn('non_a1_intervention', summary['surgical_instability_triage'])
            fold_by_slug = {r['slug']: r['diagnosis']['oof_fold_id'] for r in summary['results']}
            self.assertEqual(fold_by_slug, {'pat_alpha': 0, 'pat_beta': 1})
            self.assertIsNone(morph._INFERENCE_ENGINE)
            self.assertIsNone(morph._PROTOTYPE_BANK)

    def test_ground_truth_id_disambiguation_no_fracture_and_report_export(self):
        """Phase 2 matches duplicate names strictly by PatientID and exports patient/comparison reports."""
        import SimpleITK as sitk
        from unittest.mock import patch
        from spinal_ct.localization import LEVELS
        from scripts.run_batch_diagnosis import (
            load_ground_truth_map,
            match_ground_truth_entry,
            run_batch_diagnosis,
        )
        from scripts.export_patient_and_comparison_reports import (
            export_patient_report,
            generate_comparison_markdown_report,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_root = tmp / 'raw'
            out_root = tmp / 'output'
            (raw_root / 'A3' / 'pat gamma').mkdir(parents=True)
            (raw_root / 'A3' / 'pat gamma 1972').mkdir(parents=True)
            (raw_root / 'No fracture' / 'pat control').mkdir(parents=True)

            csv_path = raw_root / 'data ngay 27.09.2026.csv'
            csv_path.write_text(
                'STT,Tên,Năm sinh,Đốt gãy,ID,phân loại,kèm theo\n'
                '5,pat gamma,1972,L1,SYN_ID_1972,A3,\n',
                encoding='utf-8',
            )
            gt_map = load_ground_truth_map(csv_path)

            # Same name but different PatientID -> must NOT match STT 5
            self.assertIsNone(
                match_ground_truth_entry('patgamma', gt_map, dicom_patient_id='SYN_ID_OTHER', allow_fuzzy=True)
            )
            # Folder with birth year suffix and matching PatientID -> MUST match STT 5
            matched = match_ground_truth_entry(
                'patgamma1972', gt_map, dicom_patient_id='SYN_ID_1972', allow_fuzzy=True
            )
            self.assertIsNotNone(matched)
            self.assertEqual(matched['stt'], '5')
            self.assertEqual(matched['true_class'], 'A3')

            # Minimal synthetic 3D CT/mask to exercise No fracture + disambiguation end-to-end
            vol = np.full((90, 80, 60), -200.0, dtype=np.float32)
            lbl = np.zeros((90, 80, 60), dtype=np.uint8)
            for z0, lvl_name in [(62, 'T12'), (38, 'L1'), (14, 'L2')]:
                lid = LEVELS.index(lvl_name) + 1
                vol[z0:z0 + 16, 15:35, 20:40] = 400.0
                lbl[z0:z0 + 16, 15:35, 20:40] = lid
                vol[z0 + 4:z0 + 12, 46:60, 27:33] = 350.0
                lbl[z0 + 4:z0 + 12, 46:60, 27:33] = lid
            ct_img = sitk.GetImageFromArray(vol)
            lbl_img = sitk.GetImageFromArray(lbl)

            for slug in ('pat_gamma', 'pat_gamma_1972', 'pat_control'):
                m_dir = out_root / slug / 'dinh_vi_cot_song' / 'run_fast_test'
                m_dir.mkdir(parents=True)
                sitk.WriteImage(lbl_img, str(m_dir / 'vertebrae.nii.gz'))

            def fake_identity(p_dir, _uid):
                if p_dir.name == 'pat gamma':
                    return 'SYN_ID_OTHER', '1982'
                if p_dir.name == 'pat gamma 1972':
                    return 'SYN_ID_1972', '1972'
                return 'SYN_ID_CTRL', '1990'

            fake_ser = {'uid': '1.2.3.4', 'slices': 60, 'kernel': 'BONEPLUS', 'axial': True}
            with patch('scripts.run_batch_diagnosis.select_best_series', return_value=fake_ser), \
                 patch('scripts.run_batch_diagnosis.load_ct', return_value=ct_img), \
                 patch('scripts.run_batch_diagnosis._read_series_patient_identity', side_effect=fake_identity):
                summary = run_batch_diagnosis(
                    force=True,
                    oof=False,
                    raw_root=raw_root,
                    output_root=out_root,
                )

            self.assertEqual(summary['total_cases'], 3)
            self.assertEqual(summary['evaluated_cases'], 1)
            self.assertEqual(summary['unlabeled_cases_count'], 2)
            unlabeled_cats = {u['slug']: u['category'] for u in summary['unlabeled_cases']}
            self.assertEqual(unlabeled_cats, {'pat_gamma': 'A3', 'pat_control': 'No fracture'})

            for r in summary['results']:
                diag = r['diagnosis']
                md_p, html_p = export_patient_report(diag, out_root / diag['slug'])
                self.assertTrue(md_p.is_file())
                self.assertTrue(html_p.is_file())
                self.assertIn(diag['top1_level'], md_p.read_text(encoding='utf-8'))

            comp_md = tmp / 'reports' / 'comparison.md'
            generate_comparison_markdown_report(summary, csv_path, comp_md, output_root=out_root)
            self.assertTrue(comp_md.is_file())
            comp_txt = comp_md.read_text(encoding='utf-8')
            self.assertIn('pat_control', comp_txt)
            self.assertIn('pat_gamma_1972', comp_txt)
            self.assertIn('No fracture', comp_txt)

    def test_phase51c_regional_prototype_min_sample_gate(self):
        """Phase 5.1c: C3-T9 prototype predictions require normal count >= 25 (blocks C3=6, allows T8=30)."""
        class _SparseBank:
            def __init__(self):
                self.normal_prototypes_by_level = {
                    'C3': {'count': 6},
                    'T8': {'count': 30},
                    'T12': {'count': 60},
                }

            def predict(self, feats, level=None):
                lvl = str(level).upper()
                return {
                    'level': lvl,
                    'level_matched': True,
                    'is_anomaly': True,
                    'p_anomaly': 0.90,
                    'predicted_class': 'A3',
                    'reference_level': lvl,
                    'class_probabilities': {'A3': 0.80, 'Normal': 0.10},
                }

        bank = _SparseBank()
        mock_engine = MagicMock()
        mock_engine.predict_batch.side_effect = lambda body_rois, arch_rois: (
            [{'p_fracture': 0.05, 'p_pw': 0.05, 'p_ep2': 0.05, 'p_post_tb': 0.05, 'p_ant_tb': 0.05, 'p_trans': 0.05}
             for _ in body_rois],
            [],
        )

        # 1. Single-session checks (else branch)
        s_c3_single = make_dummy_production_session('C3', fracture_type='normal')
        s_c3_single.recompute_aospine_classification(prototype_bank=bank)
        self.assertEqual(s_c3_single.aospine['fusion_diagnostics'].get('prototype_result'), {})

        s_t8_single = make_dummy_production_session('T8', fracture_type='normal')
        s_t8_single.recompute_aospine_classification(prototype_bank=bank)
        self.assertEqual(s_t8_single.aospine['fusion_diagnostics'].get('prototype_result', {}).get('reference_level'), 'T8')

        # 2. Multi-vertebra SpineSession check (target_sessions branch)
        s_c3 = make_dummy_production_session('C3', fracture_type='normal')
        s_t8 = make_dummy_production_session('T8', fracture_type='normal')
        s_t12 = make_dummy_production_session('T12', fracture_type='normal')
        spine = SpineSession(patient_id='PT_MIN_PROTO_COUNT')
        spine.add_session(s_c3)
        spine.add_session(s_t8)
        spine.add_session(s_t12)
        spine.recompute_aospine_classification(inference_engine=mock_engine, prototype_bank=bank)

        self.assertEqual(s_c3.aospine['fusion_diagnostics'].get('prototype_result'), {})
        self.assertEqual(s_t8.aospine['fusion_diagnostics'].get('prototype_result', {}).get('reference_level'), 'T8')

    def test_phase54_refine_15mm_timeout_fallback_and_existing_masks_only(self):
        """Phase 5.4: 1.5mm refinement timeout falls back to --fast mask; existing_masks_only skips unsegmented cases."""
        import subprocess
        import SimpleITK as sitk
        from unittest.mock import patch
        from spinal_ct.localization import LEVELS
        from scripts.run_batch_diagnosis import run_batch_diagnosis

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_root = tmp / 'raw'
            out_root = tmp / 'output'
            (raw_root / 'A4' / 'pat has mask').mkdir(parents=True)
            (raw_root / 'A4' / 'pat no mask').mkdir(parents=True)

            csv_path = raw_root / 'data ngay 27.09.2026.csv'
            csv_path.write_text(
                'STT,Tên,Năm sinh,Đốt gãy,ID,phân loại,kèm theo\n'
                '1,pat has mask,1980,L1,SYN_HAS_MASK,A4,\n'
                '2,pat no mask,1981,L1,SYN_NO_MASK,A4,\n',
                encoding='utf-8',
            )

            vol = np.full((90, 80, 60), -200.0, dtype=np.float32)
            lbl = np.zeros((90, 80, 60), dtype=np.uint8)
            for z0, lvl_name in [(62, 'T12'), (38, 'L1'), (14, 'L2')]:
                lid = LEVELS.index(lvl_name) + 1
                vol[z0:z0 + 16, 15:35, 20:40] = 400.0
                lbl[z0:z0 + 16, 15:35, 20:40] = lid
                vol[z0 + 4:z0 + 12, 46:60, 27:33] = 350.0
                lbl[z0 + 4:z0 + 12, 46:60, 27:33] = lid
            ct_img = sitk.GetImageFromArray(vol)
            lbl_img = sitk.GetImageFromArray(lbl)

            fast_dir = out_root / 'pat_has_mask' / 'dinh_vi_cot_song' / 'run_fast_test'
            fast_dir.mkdir(parents=True)
            sitk.WriteImage(lbl_img, str(fast_dir / 'vertebrae.nii.gz'))

            fake_ser = {'uid': '1.2.3.4', 'slices': 60, 'kernel': 'BONEPLUS', 'axial': True}

            with patch('scripts.run_batch_diagnosis.ROOT', tmp), \
                 patch('scripts.run_batch_diagnosis.select_best_series', return_value=fake_ser), \
                 patch('scripts.run_batch_diagnosis.load_ct', return_value=ct_img), \
                 patch('scripts.run_batch_diagnosis._read_series_patient_identity', return_value=('SYN_HAS_MASK', '1980')), \
                 patch('scripts.run_batch_diagnosis.detect_broken_spine_mask', return_value=['L1: q_seg=0.20 < 0.40']), \
                 patch('scripts.run_batch_diagnosis.subprocess.run', side_effect=subprocess.TimeoutExpired(cmd='ts', timeout=900)):
                # Create fake .venv-model/Scripts/TotalSegmentator.exe at tmp
                ts_path = tmp / '.venv-model' / 'Scripts' / 'TotalSegmentator.exe'
                ts_path.parent.mkdir(parents=True)
                ts_path.write_text('dummy', encoding='utf-8')

                summary = run_batch_diagnosis(
                    force=True,
                    oof=False,
                    raw_root=raw_root,
                    output_root=out_root,
                    auto_refine_broken_mask=True,
                    existing_masks_only=True,
                )

            self.assertEqual(summary['total_cases'], 1)
            self.assertEqual(summary['success_count'], 1)
            self.assertEqual(summary['failure_count'], 0)
            diag = summary['results'][0]['diagnosis']
            self.assertFalse(diag['mask_refined_15mm'])
            self.assertIn('TimeoutExpired', diag['mask_refine_fallback_reason'])
            self.assertFalse((out_root / 'pat_no_mask').exists())

    def test_stage1_metrics_cleaning_and_edge_cases(self):
        """Stage 1: verify macro_f1, excluded_from_cm, non_a1_intervention, strict/joint loc, 7-class controls, and region breakdown."""
        from scripts.run_batch_diagnosis import (
            AOSPINE_6CLASSES,
            INTERVENTION_CLASSES,
            _ensure_evaluation_fields,
            compute_binary_triage_metrics,
            compute_evaluation_metrics,
            normalize_class_name,
        )

        # 1. macro_f1 excludes zero-support classes and excluded_from_cm counts Normal predictions
        m6 = compute_evaluation_metrics(
            y_true=['A3', 'A4', 'C'],
            y_pred=['A3', 'Normal', 'C'],
            class_order=AOSPINE_6CLASSES,
        )
        self.assertEqual(m6['excluded_from_cm'], 1)
        self.assertAlmostEqual(m6['macro_f1'], round((1.0 + 0.0 + 1.0) / 3.0, 4), places=4)

        # 2. non_a1_intervention must treat Normal as False (FN when GT is A3)
        triage = compute_binary_triage_metrics(
            [normalize_class_name(c) in INTERVENTION_CLASSES for c in ['A1', 'A3', 'A4']],
            [normalize_class_name(p) in INTERVENTION_CLASSES for p in ['A1', 'Normal', 'A4']],
        )
        self.assertEqual((triage['tp'], triage['fp'], triage['tn'], triage['fn']), (1, 0, 1, 1))
        self.assertEqual(triage['sensitivity'], 0.5)

        # 3. _ensure_evaluation_fields validates FRACTURE_CLASSES strictly on legacy cache
        for non_fx in ('Normal', 'A0', 'S1 (Tham chiếu)', 'Ngoài vùng khảo sát (Chạm biên CT)'):
            legacy = {
                'top1_level': 'L1',
                'top1_class': non_fx,
                'top2_levels': ['L1', 'L2'],
                'ground_truth': {'true_levels': ['L1'], 'true_class': 'A3', 'true_group': 'A'},
                'evaluation': {'loc_top1_match': True, 'loc_top2_match': True, 'cls_match': False, 'grp_match': False},
            }
            _ensure_evaluation_fields(legacy)
            self.assertFalse(legacy['evaluation']['loc_top1_strict_match'])
            self.assertFalse(legacy['evaluation']['joint_top1_cls_match'])
        fx_legacy = {
            'top1_level': 'L1',
            'top1_class': 'A3',
            'top2_levels': ['L1', 'L2'],
            'ground_truth': {'true_levels': ['L1'], 'true_class': 'A3', 'true_group': 'A'},
            'evaluation': {'loc_top1_match': True, 'loc_top2_match': True, 'cls_match': True, 'grp_match': True},
        }
        _ensure_evaluation_fields(fx_legacy)
        self.assertTrue(fx_legacy['evaluation']['loc_top1_strict_match'])
        self.assertTrue(fx_legacy['evaluation']['joint_top1_cls_match'])
        self.assertTrue(fx_legacy['evaluation']['joint_top1_grp_match'])

    def test_stage1_summary_payload_controls_and_zero_denominator_none(self):
        """Stage 1: verify summary keys in OOF (no 7class) vs Prod (7class_with_controls) and None on zero denominators."""
        import SimpleITK as sitk
        from unittest.mock import patch
        from spinal_ct.localization import LEVELS
        from scripts.run_batch_diagnosis import run_batch_diagnosis

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_root = tmp / 'raw'
            out_root = tmp / 'output'
            (raw_root / 'A1' / 'pat a1').mkdir(parents=True)
            (raw_root / 'No fracture' / 'pat ctrl').mkdir(parents=True)
            (raw_root / 'data ngay 27.09.2026.csv').write_text(
                'STT,Tên,Năm sinh,Đốt gãy,ID,phân loại,kèm theo\n'
                '1,pat a1,1980,L1,SYN_A1,A1,\n',
                encoding='utf-8',
            )

            vol = np.full((90, 80, 60), -200.0, dtype=np.float32)
            lbl = np.zeros((90, 80, 60), dtype=np.uint8)
            for z0, lvl_name in [(62, 'T12'), (38, 'L1'), (14, 'L2')]:
                lid = LEVELS.index(lvl_name) + 1
                vol[z0:z0 + 16, 15:35, 20:40] = 400.0
                lbl[z0:z0 + 16, 15:35, 20:40] = lid
                vol[z0 + 4:z0 + 12, 46:60, 27:33] = 350.0
                lbl[z0 + 4:z0 + 12, 46:60, 27:33] = lid
            ct_img = sitk.GetImageFromArray(vol)
            lbl_img = sitk.GetImageFromArray(lbl)

            for slug in ('pat_a1', 'pat_ctrl'):
                m_dir = out_root / slug / 'dinh_vi_cot_song' / 'run_fast_test'
                m_dir.mkdir(parents=True)
                sitk.WriteImage(lbl_img, str(m_dir / 'vertebrae.nii.gz'))

            fake_ser = {'uid': '1.2.3.4', 'slices': 60, 'kernel': 'BONEPLUS', 'axial': True}
            with patch('scripts.run_batch_diagnosis.select_best_series', return_value=fake_ser), \
                 patch('scripts.run_batch_diagnosis.load_ct', return_value=ct_img), \
                 patch('scripts.run_batch_diagnosis._read_series_patient_identity', side_effect=[('SYN_A1', '1980'), ('SYN_CTRL', '1990')]):
                summary = run_batch_diagnosis(
                    force=True,
                    oof=False,
                    raw_root=raw_root,
                    output_root=out_root,
                )

            self.assertNotIn('classification_7class', summary)
            self.assertIsNotNone(summary['classification_7class_with_controls'])
            self.assertEqual(summary['classification_7class_with_controls']['total'], 2)
            self.assertEqual(summary['lesion_detection']['fracture_total'], 1)
            self.assertEqual(summary['lesion_detection']['no_fracture_total'], 1)
            self.assertIsNotNone(summary['lesion_detection']['specificity'])
            reg_full = summary['breakdown_by_region']['full_3pillar']
            # GT is A1 (non-instability): tp + fn == 0 -> triage_sensitivity must be None
            self.assertIsNone(reg_full['triage_sensitivity'])

    def test_stage2b_normalize_level_name_multilevel_d_to_t(self):
        """Stage 2B: normalize_level_name converts all D-prefixed thoracic tokens in multi-level strings."""
        from scripts.run_batch_diagnosis import normalize_level_name

        self.assertEqual(normalize_level_name('D11-D12'), 'T11-T12')
        self.assertEqual(normalize_level_name('D12-L1'), 'T12-L1')
        self.assertEqual(normalize_level_name('T11-D12'), 'T11-T12')


if __name__ == '__main__':
    unittest.main()
