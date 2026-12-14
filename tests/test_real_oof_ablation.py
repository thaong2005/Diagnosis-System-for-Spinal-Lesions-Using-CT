"""Unit tests for Stage 2A: Real 52-Case 5-Fold OOF Ablation Study and Synthetic Stress-Test Labeling."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import SimpleITK as sitk
import numpy as np

from scripts.run_ablation_study import run_ablation_study
from scripts.run_real_oof_ablation import (
    MODEL_KEYS,
    evaluate_4_ablation_configs,
    run_real_oof_ablation,
)


def _make_sample_inter_metrics() -> list[dict]:
    return [
        {
            'level': 'T8',
            'delta_posterior_mm': 3.5,
            'isp_ratio': 1.02,
            'translation_mm': 0.5,
            'relative_collapse_ratio': 0.72,
            'ha_hp_ratio': 0.78,
            'hm_hp_ratio': 0.75,
            'anterior_disc_angle_deg': 4.0,
            'disc_opening_ratio': 1.0,
            'q_seg': 0.90,
            'heights': {'anterior_posterior_ratio': 0.78, 'middle_posterior_ratio': 0.75},
        },
        {
            'level': 'L1',
            'delta_posterior_mm': 3.2,
            'isp_ratio': 1.05,
            'translation_mm': 0.4,
            'relative_collapse_ratio': 0.68,
            'ha_hp_ratio': 0.74,
            'hm_hp_ratio': 0.70,
            'anterior_disc_angle_deg': 5.0,
            'disc_opening_ratio': 1.0,
            'q_seg': 0.88,
            'heights': {'anterior_posterior_ratio': 0.74, 'middle_posterior_ratio': 0.70},
        },
    ]


class TestRealOOFAblation(unittest.TestCase):
    """Tests for 4-config isolation, OOF singleton isolation, and synthetic ablation labeling."""

    def test_evaluate_4_ablation_configs_isolates_pillars_and_guards(self):
        inter_metrics = _make_sample_inter_metrics()
        # OOD T8 has None for DL; L1 has raw DL concept probs
        dl_list = [
            None,
            {'p_pw': 0.85, 'p_ep2': 0.82, 'p_post_tb': 0.10, 'p_ant_tb': 0.02, 'p_trans': 0.05, 'p_fracture': 0.92},
        ]
        proto_list = [
            None,
            {'predicted_class': 'A4', 'p_anomaly': 0.86, 'is_anomaly': True, 'class_probabilities': {'A4': 0.7, 'A3': 0.2, 'B2': 0.1}},
        ]

        out = evaluate_4_ablation_configs(inter_metrics, dl_list, proto_list)
        self.assertEqual(set(out.keys()), set(MODEL_KEYS))

        for k in MODEL_KEYS:
            self.assertGreater(len(out[k]['ranked_vertebrae']), 0)
            self.assertIn('patient_summary', out[k])
            self.assertIn('latency_ms', out[k])

        # M1: Rule-Only has no triggered guards, no DL, no prototype
        m1_rv = {rv['level']: rv for rv in out['model_1_rule_only']['ranked_vertebrae']}
        self.assertEqual(m1_rv['L1']['fusion_diagnostics']['triggered_guards'], [])
        self.assertEqual(m1_rv['L1']['fusion_diagnostics']['raw_p_dl'], {})
        self.assertEqual(m1_rv['L1']['fusion_diagnostics']['prototype_result'], {})

        # M2: Pure DL keeps non-T10-L5 (T8) Normal (no silent Pillar 1 rule fallback)
        m2_rv = {rv['level']: rv for rv in out['model_2_pure_dl']['ranked_vertebrae']}
        self.assertEqual(m2_rv['T8']['predicted_class'], 'Normal')
        self.assertEqual(m2_rv['L1']['fusion_diagnostics']['raw_p_rule'], {})
        self.assertGreater(m2_rv['L1']['fusion_diagnostics']['raw_p_dl']['p_pw'], 0.8)

        # M3: 2-Pillar disables CNN (alpha_weights == 0.0 and raw_p_dl == {})
        m3_rv = {rv['level']: rv for rv in out['model_3_2pillar']['ranked_vertebrae']}
        self.assertEqual(m3_rv['L1']['fusion_diagnostics']['raw_p_dl'], {})
        self.assertTrue(all(v == 0.0 for v in m3_rv['L1']['fusion_diagnostics']['alpha_weights'].values()))

        # M4: Full 3-Pillar fuses DL + Rules + Prototype
        m4_rv = {rv['level']: rv for rv in out['model_4_3pillar_full']['ranked_vertebrae']}
        self.assertGreater(m4_rv['L1']['fusion_diagnostics']['alpha_weights']['pw'], 0.0)
        self.assertEqual(m4_rv['L1']['fusion_diagnostics']['prototype_result']['predicted_class'], 'A4')

    def test_run_real_oof_ablation_singleton_isolation_and_schema(self):
        import spinal_ct.morphometry as morph

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_root = tmp / 'raw'
            out_root = tmp / 'output'
            (raw_root / 'A4').mkdir(parents=True)
            (raw_root / 'A3').mkdir(parents=True)
            (raw_root / 'No fracture').mkdir(parents=True)

            # 2 labeled OOF patients + 1 non-CSV folder to be skipped
            for cat, p_name in [('A4', 'pat alpha'), ('A3', 'pat beta'), ('No fracture', 'pat ctrl')]:
                p_dir = raw_root / cat / p_name
                p_dir.mkdir(parents=True)
                slug = p_name.replace(' ', '_')
                mask_dir = out_root / slug / 'dinh_vi_cot_song' / 'run_fast_1'
                mask_dir.mkdir(parents=True)
                img = sitk.GetImageFromArray(np.zeros((4, 4, 4), dtype=np.uint8))
                sitk.WriteImage(img, str(mask_dir / 'vertebrae.nii.gz'))

            csv_text = (
                "STT,Tên,Năm sinh,Đốt gãy,phân loại,ID,kèm theo\n"
                "1,pat alpha,1980,L1,A4,PID_ALPHA,\n"
                "2,pat beta,1985,L2,A3,PID_BETA,\n"
            )
            (raw_root / 'data ngay 27.09.2026.csv').write_text(csv_text, encoding='utf-8')

            splits_path = tmp / 'splits.json'
            splits_path.write_text(
                json.dumps({
                    'folds': [
                        {'fold_id': 0, 'val_patient_ids': ['patalpha'], 'train_patient_ids': ['patbeta']},
                        {'fold_id': 1, 'val_patient_ids': ['patbeta'], 'train_patient_ids': ['patalpha']},
                    ],
                    'rare_class_challenge_set': [],
                }),
                encoding='utf-8',
            )

            class DummyBank:
                def __init__(self, trained_ids):
                    self.trained_patient_ids = trained_ids

            def fake_loader(fold_id, **kwargs):
                trained = ['patbeta'] if fold_id == 0 else ['patalpha']
                return object(), DummyBank(trained)

            def fake_extract(mask_path, ct_image, patient_id='patient', **kwargs):
                lvl = 'L1' if 'alpha' in patient_id else 'L2'
                inter = [{
                    'level': lvl,
                    'delta_posterior_mm': 3.4,
                    'isp_ratio': 1.05,
                    'translation_mm': 0.5,
                    'relative_collapse_ratio': 0.68,
                    'ha_hp_ratio': 0.72,
                    'hm_hp_ratio': 0.70,
                    'anterior_disc_angle_deg': 4.0,
                    'disc_opening_ratio': 1.0,
                    'q_seg': 0.90,
                    'heights': {'anterior_posterior_ratio': 0.72, 'middle_posterior_ratio': 0.70},
                }]
                dl = [{'p_pw': 0.85, 'p_ep2': 0.80 if lvl == 'L1' else 0.15, 'p_post_tb': 0.10, 'p_ant_tb': 0.02, 'p_trans': 0.05, 'p_fracture': 0.92}]
                proto = [{'predicted_class': 'A4' if lvl == 'L1' else 'A3', 'p_anomaly': 0.85, 'is_anomaly': True, 'class_probabilities': {'A4': 0.7, 'A3': 0.2}}]
                return inter, dl, proto

            dummy_ct = sitk.GetImageFromArray(np.zeros((4, 4, 4), dtype=np.int16))
            out_json = tmp / 'real_oof_ablation.json'

            # Pre-populate singletons to ensure run_real_oof_ablation clears and isolates them
            morph._INFERENCE_ENGINE = object()
            morph._PROTOTYPE_BANK = object()
            try:
                with mock.patch('scripts.run_real_oof_ablation._load_oof_engine_and_bank', side_effect=fake_loader), \
                     mock.patch('scripts.run_real_oof_ablation.select_best_series', return_value={'uid': '1.2.3.4', 'slices': 4, 'kernel': 'BONE'}), \
                     mock.patch('scripts.run_real_oof_ablation.load_ct', return_value=dummy_ct), \
                     mock.patch('scripts.run_real_oof_ablation._read_series_patient_identity', side_effect=lambda p_dir, uid: ('PID_ALPHA' if 'alpha' in p_dir.name else 'PID_BETA', p_dir.name)), \
                     mock.patch('scripts.run_real_oof_ablation.extract_patient_oof_inputs', side_effect=fake_extract):
                    payload = run_real_oof_ablation(
                        splits_path=splits_path,
                        baseline_oof_path=tmp / 'nonexistent_baseline.json',
                        output_path=out_json,
                        raw_root=raw_root,
                        output_root=out_root,
                        categories=['A4', 'A3', 'No fracture'],
                    )
            finally:
                morph._INFERENCE_ENGINE = None
                morph._PROTOTYPE_BANK = None

            self.assertTrue(payload['singleton_isolated'])
            self.assertEqual(payload['evaluated_cases'], 2)
            self.assertEqual(payload['failure_count'], 0)
            self.assertEqual(payload['skipped_unlabeled_oof'], ['No fracture/pat ctrl'])
            self.assertTrue(out_json.is_file())
            self.assertIn('error_cluster_audit', payload)
            for k in MODEL_KEYS:
                m_sum = payload['models'][k]
                self.assertIn('localization', m_sum)
                self.assertIn('lesion_detection', m_sum)
                self.assertIn('classification_6class', m_sum)
                self.assertIn('classification_group', m_sum)
                self.assertIn('surgical_instability_triage', m_sum)
                self.assertIn('non_a1_intervention', m_sum['surgical_instability_triage'])

    def test_synthetic_ablation_report_labeling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_ablation_study(
                model_path='models/aospine_dualstream_best.pt',
                output_dir=tmpdir,
                seed=42,
            )
            md_text = (Path(tmpdir) / 'ablation_report.md').read_text(encoding='utf-8')
            self.assertIn('Synthetic Stress-Test', md_text)
            self.assertNotIn('54 ca lâm sàng thực tế', md_text)


if __name__ == '__main__':
    unittest.main()
