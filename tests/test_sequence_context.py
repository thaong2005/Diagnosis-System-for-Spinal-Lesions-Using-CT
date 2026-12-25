"""Unit tests for Stage-4 SpineSequenceContextRefiner (Option 4)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from spinal_ct.aospine_fusion import fuse_and_classify_spine
from spinal_ct.sequence_context import (
    FEATURE_DIM,
    NUM_FOLDS,
    SEQ_CLASSES,
    SequenceContextInferenceEngine,
    SpineSequenceContextRefiner,
    apply_sequence_context_refinement,
    extract_spine_sequence_features,
    get_sequence_context_engine,
    reset_sequence_context_engine,
)


def _make_vertebra_eval(
    level: str,
    *,
    predicted_class: str = 'Normal',
    loc_score: float = 0.0,
    sev_score: float = 0.0,
    ai_mode: str = 'full_3pillar',
    p_anomaly: float | None = 0.15,
    ha_hp: float = 1.0,
    hm_hp: float = 1.0,
    rel_coll: float = 1.0,
    delta_pw: float = 0.0,
    isp: float = 1.0,
    trans: float = 0.5,
    is_fov_truncated: bool = False,
) -> dict:
    probs = {c: 0.02 for c in SEQ_CLASSES}
    probs['A2'] = 0.0
    if predicted_class in probs:
        probs[predicted_class] = 0.86
    cp = {
        'p_fracture': 0.80 if predicted_class != 'Normal' else 0.05,
        'p_pw': 0.70 if predicted_class in ('A3', 'A4') else 0.05,
        'p_ep2': 0.75 if predicted_class == 'A4' else 0.05,
        'p_post_tb': 0.75 if predicted_class == 'B2' else 0.05,
        'p_ant_tb': 0.75 if predicted_class == 'B3' else 0.01,
        'p_trans': 0.75 if predicted_class == 'C' else 0.05,
    }
    if p_anomaly is not None:
        cp['p_anomaly'] = p_anomaly
    return {
        'level': level,
        'predicted_class': predicted_class,
        'confidence': 0.86,
        'secondary_subtype': None,
        'class_probabilities': probs,
        'concept_probs': cp,
        'raw_metrics': {
            'ha_hp_ratio': ha_hp,
            'hm_hp_ratio': hm_hp,
            'relative_collapse_ratio': rel_coll,
            'delta_posterior_mm': delta_pw,
            'isp_ratio': isp,
            'translation_mm': trans,
            'anterior_disc_angle_deg': 5.0,
        },
        'modifier_m1': False,
        'modifier_m2': False,
        'modifiers': [],
        'is_indeterminate': is_fov_truncated,
        'is_fov_truncated': is_fov_truncated,
        'clinical_rationale_vi': f'{level} - {predicted_class}',
        'ai_mode': ai_mode,
        'localization_score': loc_score,
        'lesion_severity_score': sev_score,
        'fusion_diagnostics': {'q_seg': 1.0},
    }


class TestSequenceContextRefiner(unittest.TestCase):
    def tearDown(self) -> None:
        reset_sequence_context_engine()

    def test_feature_extraction_order_and_filtering(self) -> None:
        ranked = [
            _make_vertebra_eval('L2', predicted_class='A3', loc_score=0.60, sev_score=0.55, rel_coll=0.75, delta_pw=3.5),
            _make_vertebra_eval('S1', predicted_class='S1 (Tham chiếu)', ai_mode='anatomical_reference'),
            _make_vertebra_eval('T7', predicted_class='A1', loc_score=0.65, sev_score=0.35, ai_mode='regional_2pillar', p_anomaly=None),
            _make_vertebra_eval('C1', predicted_class='C1 (Cổ trên · Tham chiếu)', ai_mode='anatomical_reference'),
            _make_vertebra_eval('C3', predicted_class='Ngoài vùng khảo sát (Chạm biên CT)', is_fov_truncated=True),
            _make_vertebra_eval('T12', predicted_class='Normal', loc_score=0.0),
        ]
        valid_idx, feats, base_loc, base_probs = extract_spine_sequence_features(ranked)
        levels_ordered = [ranked[i]['level'] for i in valid_idx]
        self.assertEqual(levels_ordered, ['T7', 'T12', 'L2'])
        self.assertEqual(feats.shape, (3, FEATURE_DIM))
        self.assertTrue(np.isfinite(feats).all())
        self.assertEqual(base_loc.shape, (3,))
        self.assertEqual(base_probs.shape, (3, len(SEQ_CLASSES)))
        # T7 has regional_2pillar (is_full_3pillar=0) and max_full3p_loc_in_spine=0.60
        self.assertAlmostEqual(float(feats[0, 33]), 0.0, places=4)
        self.assertAlmostEqual(float(feats[0, 28]), 0.60, places=4)
        self.assertAlmostEqual(float(feats[2, 33]), 1.0, places=4)

    def test_model_param_count_and_cpu_latency(self) -> None:
        model = SpineSequenceContextRefiner()
        self.assertLess(model.count_parameters(), 30_000)

        engine = SequenceContextInferenceEngine([SpineSequenceContextRefiner() for _ in range(NUM_FOLDS)])
        self.assertTrue(engine.is_ensemble)
        feats = np.zeros((14, FEATURE_DIM), dtype=np.float32)
        base_loc = np.full((14,), 0.25, dtype=np.float32)
        base_probs = np.full((14, len(SEQ_CLASSES)), 1.0 / len(SEQ_CLASSES), dtype=np.float32)
        engine.predict(feats, base_loc, base_probs)  # warm-up PyTorch CPU kernels
        times = []
        for _ in range(5):
            loc_ref, cls_ref, elapsed_ms = engine.predict(feats, base_loc, base_probs)
            times.append(elapsed_ms)
        self.assertEqual(loc_ref.shape, (14,))
        self.assertEqual(cls_ref.shape, (14, len(SEQ_CLASSES)))
        self.assertLess(float(np.mean(times)), 100.0)

    def test_fallback_invariance_when_disabled_or_missing_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reset_sequence_context_engine()
            self.assertIsNone(get_sequence_context_engine(models_dir=tmpdir, use_ensemble=True))

        base_res = {
            'ranked_vertebrae': [
                _make_vertebra_eval('T7', predicted_class='A1', loc_score=0.65, sev_score=0.35, ai_mode='regional_2pillar'),
                _make_vertebra_eval('L1', predicted_class='A3', loc_score=0.55, sev_score=0.55),
            ],
            'patient_summary': {'primary_lesion_level': 'T7', 'primary_aospine_class': 'A1'},
        }
        engine = SequenceContextInferenceEngine([SpineSequenceContextRefiner()])
        res_disabled = apply_sequence_context_refinement(
            base_res,
            enable_sequence_context=False,
            sequence_context_engine=engine,
        )
        self.assertEqual(res_disabled['patient_summary']['primary_lesion_level'], 'T7')
        self.assertNotIn('sequence_context', res_disabled['ranked_vertebrae'][0]['fusion_diagnostics'])

    def test_preserves_normal_control_spine(self) -> None:
        engine = SequenceContextInferenceEngine([SpineSequenceContextRefiner()])
        res = {
            'ranked_vertebrae': [
                _make_vertebra_eval('T9', predicted_class='Normal', loc_score=0.0, ai_mode='regional_2pillar'),
                _make_vertebra_eval('T12', predicted_class='Normal', loc_score=0.0),
                _make_vertebra_eval('L1', predicted_class='Normal', loc_score=0.0),
            ],
            'patient_summary': {'primary_lesion_level': 'T9', 'primary_aospine_class': 'Normal'},
        }
        refined = apply_sequence_context_refinement(res, enable_sequence_context=True, sequence_context_engine=engine)
        for v in refined['ranked_vertebrae']:
            self.assertEqual(v['predicted_class'], 'Normal')
            self.assertEqual(v['localization_score'], 0.0)
        self.assertFalse(refined['patient_summary']['has_surgical_instability'])

    def test_checkpoint_roundtrip_and_fuse_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fid in range(NUM_FOLDS):
                net = SpineSequenceContextRefiner()
                net.class_update_mask[1] = 0.0
                net.save_checkpoint(tmp / f'seq_context_fold_{fid}.pt', trained_patient_ids=['pat_a'])

            reset_sequence_context_engine()
            eng = get_sequence_context_engine(models_dir=tmp, use_ensemble=True)
            self.assertIsNotNone(eng)
            self.assertTrue(eng.is_ensemble)
            self.assertEqual(eng.trained_patient_ids, ['pat_a'])

            metrics = [
                {'level': 'T11', 'heights': {'anterior_posterior_ratio': 1.0, 'middle_posterior_ratio': 1.0}, 'relative_collapse_ratio': 1.0, 'delta_posterior_mm': 0.0, 'isp_ratio': 1.0, 'translation_mm': 0.2},
                {'level': 'T12', 'heights': {'anterior_posterior_ratio': 0.72, 'middle_posterior_ratio': 0.80}, 'relative_collapse_ratio': 0.75, 'delta_posterior_mm': 3.5, 'isp_ratio': 1.05, 'translation_mm': 0.5},
            ]
            out = fuse_and_classify_spine(
                metrics,
                dl_model_trained=False,
                sequence_context_engine=eng,
                enable_sequence_context=True,
            )
            self.assertIn('sequence_context', out['ranked_vertebrae'][0]['fusion_diagnostics'])

    def test_loc_only_preserves_classification_fields_100_percent(self) -> None:
        model = SpineSequenceContextRefiner(mode='loc_only', refine_classification=False)
        with torch.no_grad():
            model.head_loc[-1].weight.fill_(0.5)
            model.head_loc[-1].bias.fill_(0.25)
            model.head_cls[-1].weight.fill_(1.5)
            model.head_cls[-1].bias.fill_(0.5)
            model.raw_gate_loc.fill_(2.0)
            model.raw_gate_cls.fill_(2.0)
        engine = SequenceContextInferenceEngine([model])

        v_t7 = _make_vertebra_eval('T7', predicted_class='A1', loc_score=0.65, sev_score=0.35, ai_mode='regional_2pillar')
        v_t7['modifiers'] = ['M1: Nghi ngờ tổn thương dải căng sau trên CT (ISP ratio > 1.15)']
        v_t7['modifier_m1'] = True
        v_l1 = _make_vertebra_eval('L1', predicted_class='B2', loc_score=0.60, sev_score=0.75)
        v_l1['secondary_subtype'] = 'A4'
        v_l2 = _make_vertebra_eval('L2', predicted_class='Normal', loc_score=0.0, sev_score=0.0)

        snapshot = {
            v['level']: {
                'predicted_class': v['predicted_class'],
                'confidence': v['confidence'],
                'class_probabilities': dict(v['class_probabilities']),
                'secondary_subtype': v['secondary_subtype'],
                'lesion_severity_score': v['lesion_severity_score'],
                'modifier_m1': v['modifier_m1'],
                'modifiers': list(v['modifiers']),
                'clinical_rationale_vi': v['clinical_rationale_vi'],
            }
            for v in (v_t7, v_l1, v_l2)
        }

        res = {
            'ranked_vertebrae': [v_t7, v_l1, v_l2],
            'patient_summary': {'primary_lesion_level': 'T7', 'primary_aospine_class': 'A1'},
        }
        refined = apply_sequence_context_refinement(
            res,
            enable_sequence_context=True,
            sequence_context_engine=engine,
            refine_classification=False,
        )

        for v in refined['ranked_vertebrae']:
            sc = v['fusion_diagnostics']['sequence_context']
            self.assertEqual(sc['mode'], 'loc_only')
            self.assertFalse(sc['refine_classification'])
            orig = snapshot[v['level']]
            for key, expected in orig.items():
                self.assertEqual(v[key], expected)
            if v['level'] != 'L2':
                self.assertNotEqual(v['localization_score'], 0.65 if v['level'] == 'T7' else 0.60)
            else:
                self.assertEqual(v['localization_score'], 0.0)

        top1 = refined['ranked_vertebrae'][0]
        self.assertEqual(refined['patient_summary']['primary_lesion_level'], top1['level'])
        self.assertEqual(refined['patient_summary']['primary_aospine_class'], top1['predicted_class'])

    def test_fuse_and_classify_spine_default_enables_and_fallbacks_safely(self) -> None:
        engine = SequenceContextInferenceEngine([SpineSequenceContextRefiner()])
        metrics = [
            {'level': 'T11', 'heights': {'anterior_posterior_ratio': 1.0, 'middle_posterior_ratio': 1.0}, 'relative_collapse_ratio': 1.0, 'delta_posterior_mm': 0.0, 'isp_ratio': 1.0, 'translation_mm': 0.2},
            {'level': 'T12', 'heights': {'anterior_posterior_ratio': 0.72, 'middle_posterior_ratio': 0.80}, 'relative_collapse_ratio': 0.75, 'delta_posterior_mm': 3.5, 'isp_ratio': 1.05, 'translation_mm': 0.5},
        ]

        # Case 1: Default enable_sequence_context=True with engine activates sequence_context (loc_only)
        out_default = fuse_and_classify_spine(
            metrics,
            dl_model_trained=False,
            sequence_context_engine=engine,
        )
        self.assertTrue(out_default['ranked_vertebrae'])
        for v in out_default['ranked_vertebrae']:
            sc = (v.get('fusion_diagnostics') or {}).get('sequence_context')
            self.assertIsInstance(sc, dict)
            self.assertTrue(sc['applied'])
            self.assertEqual(sc['mode'], 'loc_only')

        # Case 2: Default enable_sequence_context=True with engine=None falls back safely to GĐ3B
        out_fallback = fuse_and_classify_spine(
            metrics,
            dl_model_trained=False,
            sequence_context_engine=None,
        )
        self.assertTrue(out_fallback['ranked_vertebrae'])
        for v in out_fallback['ranked_vertebrae']:
            self.assertNotIn('sequence_context', v.get('fusion_diagnostics') or {})

        # Case 3: Explicit enable_sequence_context=False disables completely even with engine
        out_disabled = fuse_and_classify_spine(
            metrics,
            dl_model_trained=False,
            sequence_context_engine=engine,
            enable_sequence_context=False,
        )
        for v in out_disabled['ranked_vertebrae']:
            self.assertNotIn('sequence_context', v.get('fusion_diagnostics') or {})


if __name__ == '__main__':
    unittest.main()
