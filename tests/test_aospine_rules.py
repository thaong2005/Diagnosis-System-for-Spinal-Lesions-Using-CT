"""Unit tests for AO Spine fuzzy decision tree and ranking in spinal_ct/aospine_rules.py."""
import unittest

from spinal_ct.aospine_rules import (
    apply_temperature_scaling,
    fuzzy_sigmoid,
    compute_anatomical_rule_probabilities,
    evaluate_aospine_decision_tree,
    load_confidence_calibration_temperature,
    rank_and_classify_spine,
)


class TestAOSpineRules(unittest.TestCase):
    """Test suite covering AO Spine fuzzy clinical reasoning and full-spine ranking."""

    def test_fuzzy_sigmoid_properties(self):
        """Test standard, inverted, edge cases and clipping bounds of fuzzy sigmoid."""
        # Midpoint: x == threshold -> p == 0.50
        self.assertAlmostEqual(fuzzy_sigmoid(3.5, threshold=3.5, temperature=0.8), 0.50, delta=1e-3)
        # Normal direction: x > threshold -> p > 0.50
        self.assertGreater(fuzzy_sigmoid(5.0, threshold=3.5, temperature=0.8), 0.80)
        # Normal direction: x < threshold -> p < 0.50
        self.assertLess(fuzzy_sigmoid(1.0, threshold=3.5, temperature=0.8), 0.10)

        # Inverted direction (for collapse/height loss ratios): x < threshold -> p > 0.50
        self.assertGreater(fuzzy_sigmoid(0.60, threshold=0.78, temperature=0.06, invert=True), 0.90)
        self.assertLess(fuzzy_sigmoid(1.00, threshold=0.78, temperature=0.06, invert=True), 0.05)

        # Clipping bounds to avoid zero-probability collapse
        self.assertGreaterEqual(fuzzy_sigmoid(-1000.0, threshold=0.0, temperature=1.0), 0.01)
        self.assertLessEqual(fuzzy_sigmoid(1000.0, threshold=0.0, temperature=1.0), 0.99)

        # Temperature validation
        with self.assertRaises(ValueError):
            fuzzy_sigmoid(1.0, threshold=1.0, temperature=0.0)

    def test_case_normal(self):
        """Test intact vertebra with physiological metrics -> Predicted Normal with high confidence."""
        metrics = {
            'level': 'L2',
            'ha_hp_ratio': 1.02,
            'hm_hp_ratio': 0.98,
            'relative_collapse_ratio': 1.01,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00,
            'anterior_disc_angle_deg': 2.0,
            'disc_opening_ratio': 1.05,
            'translation_mm': 0.2,
            'q_seg': 0.92,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'Normal')
        self.assertGreater(res['confidence'], 0.80)
        self.assertFalse(res['is_indeterminate'])
        self.assertFalse(res['modifier_m1'])
        self.assertIn('Đốt sống bình thường', res['clinical_rationale_vi'])

    def test_hm_hp_ratio_prefers_explicit_metric_over_height_fallback(self):
        metrics = {
            'level': 'L2',
            'ha_hp_ratio': 1.0,
            'hm_hp_ratio': 0.65,
            'heights': {'middle_posterior_ratio': 1.20},
        }

        result = evaluate_aospine_decision_tree(metrics)

        self.assertEqual(result['raw_metrics']['hm_hp_ratio'], 0.65)

    def test_case_a1_wedge_compression(self):
        """Test A1 wedge compression: anterior loss Ha/Hp = 0.72, posterior wall intact (0.2 mm)."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.72,
            'hm_hp_ratio': 0.82,
            'relative_collapse_ratio': 0.88,
            'delta_posterior_mm': 0.2,
            'isp_ratio': 1.02,
            'anterior_disc_angle_deg': 3.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.3,
            'q_seg': 0.88,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A1')
        self.assertGreater(res['confidence'], 0.50)
        self.assertFalse(res['is_indeterminate'])
        self.assertIn('Gãy lún chêm A1', res['clinical_rationale_vi'])

    def test_case_a3_incomplete_burst(self):
        """Test A3 incomplete burst: posterior wall retropulsion 3.2 mm, single endplate involved."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.78,
            'hm_hp_ratio': 0.75,
            'relative_collapse_ratio': 0.85,  # not complete collapse (<0.78)
            'delta_posterior_mm': 3.2,
            'isp_ratio': 1.05,
            'anterior_disc_angle_deg': 4.0,
            'disc_opening_ratio': 1.1,
            'translation_mm': 0.4,
            'q_seg': 0.85,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A3')
        self.assertGreater(res['confidence'], 0.50)
        self.assertIn('Gãy vỡ nhiều mảnh không hoàn toàn A3', res['clinical_rationale_vi'])

    def test_case_a4_complete_burst(self):
        """Test A4 complete burst: severe collapse (0.62) with PW 4.5 mm, internal Ha/Hp normal (0.95)."""
        metrics = {
            'level': 'T12',
            'ha_hp_ratio': 0.95,  # internal ratio symmetric, masking burst internally
            'hm_hp_ratio': 0.93,
            'relative_collapse_ratio': 0.62,  # severe symmetric collapse vs adjacent
            'delta_posterior_mm': 4.5,
            'isp_ratio': 1.08,
            'anterior_disc_angle_deg': 2.5,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.5,
            'q_seg': 0.80,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A4')
        self.assertGreater(res['confidence'], 0.50)
        self.assertIn('Gãy vỡ nhiều mảnh hoàn toàn A4', res['clinical_rationale_vi'])

    def test_case_b2_combined_with_a4(self):
        """Test B2 posterior tension band disruption combined with A4 vertebral burst."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.90,
            'hm_hp_ratio': 0.85,
            'relative_collapse_ratio': 0.65,
            'delta_posterior_mm': 3.8,
            'isp_ratio': 1.50,  # Distracted spinous process (ISP ratio >= 1.45)
            'anterior_disc_angle_deg': 3.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.8,
            'q_seg': 0.82,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'B2')
        self.assertEqual(res['secondary_subtype'], 'A4')
        self.assertIn('B2 (kèm gãy thân đốt kiểu A4)', res['clinical_rationale_vi'])

    def test_case_b3_hyperextension(self):
        """Test B3 anterior tension band disruption: gaping anterior disc (26.5 deg, ratio 2.4)."""
        metrics = {
            'level': 'T11',
            'ha_hp_ratio': 1.05,
            'hm_hp_ratio': 1.00,
            'relative_collapse_ratio': 0.98,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.02,
            'anterior_disc_angle_deg': 26.5,  # Traumatic anterior disc gaping (>= 25.0 deg for intact body)
            'disc_opening_ratio': 2.4,
            'translation_mm': 0.5,
            'q_seg': 0.90,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'B3')
        self.assertGreater(res['confidence'], 0.60)
        self.assertTrue(res['modifier_m2'])
        self.assertIn('Tổn thương dải căng trước loại B3', res['clinical_rationale_vi'])

    def test_case_c_translation(self):
        """Test Type C translation/dislocation: lateral/AP slip 5.8 mm (threshold 4.5 mm / intact body 5.5 mm)."""
        metrics = {
            'level': 'T12',
            'ha_hp_ratio': 0.90,
            'hm_hp_ratio': 0.88,
            'relative_collapse_ratio': 0.92,
            'delta_posterior_mm': 1.5,
            'isp_ratio': 1.10,
            'anterior_disc_angle_deg': 4.0,
            'disc_opening_ratio': 1.1,
            'translation_mm': 5.8,
            'q_seg': 0.85,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'C')
        self.assertGreater(res['confidence'], 0.70)
        self.assertIn('Gãy trật cột sống loại C', res['clinical_rationale_vi'])

    def test_modifier_m1_trigger(self):
        """Test trigger of Modifier M1 flag when ISP ratio falls into grey zone (1.15 to 1.30)."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.75,
            'hm_hp_ratio': 0.72,
            'relative_collapse_ratio': 0.85,
            'delta_posterior_mm': 2.5,
            'isp_ratio': 1.22,  # 1.15 < 1.22 <= 1.30 -> M1 warning
            'anterior_disc_angle_deg': 3.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.3,
            'q_seg': 0.85,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A3')
        self.assertTrue(res['modifier_m1'])
        self.assertTrue(any('M1:' in mod for mod in res['modifiers']))

    def test_indeterminate_rejection(self):
        """Test rejection / indeterminate state when segmentation quality q_seg < 0.40."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.70,
            'hm_hp_ratio': 0.70,
            'relative_collapse_ratio': 0.70,
            'delta_posterior_mm': 3.0,
            'isp_ratio': 1.0,
            'anterior_disc_angle_deg': 0.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.0,
            'q_seg': 0.25,  # Severely fragmented mask below threshold 0.40
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertTrue(res['is_indeterminate'])
        self.assertTrue(any('q_seg' in r for r in res['rejection_reasons']))

    def test_rank_and_classify_spine_t10_l5(self):
        """Test full-spine ranking on 8 vertebrae (T10-L5) with single severe L1 burst fracture."""
        spine = []
        levels = ['T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']
        for lvl in levels:
            if lvl == 'L1':
                # Severe burst fracture A4
                spine.append({
                    'level': lvl,
                    'ha_hp_ratio': 0.88,
                    'hm_hp_ratio': 0.85,
                    'relative_collapse_ratio': 0.65,
                    'delta_posterior_mm': 4.0,
                    'isp_ratio': 1.05,
                    'anterior_disc_angle_deg': 2.0,
                    'disc_opening_ratio': 1.0,
                    'translation_mm': 0.4,
                    'q_seg': 0.85,
                })
            else:
                # Intact vertebrae
                spine.append({
                    'level': lvl,
                    'ha_hp_ratio': 1.0,
                    'hm_hp_ratio': 1.0,
                    'relative_collapse_ratio': 1.0,
                    'delta_posterior_mm': 0.0,
                    'isp_ratio': 1.0,
                    'anterior_disc_angle_deg': 2.0,
                    'disc_opening_ratio': 1.0,
                    'translation_mm': 0.2,
                    'q_seg': 0.90,
                })

        summary = rank_and_classify_spine(spine)
        ranked = summary['ranked_vertebrae']
        pat = summary['patient_summary']

        self.assertEqual(len(ranked), 8)
        # Top-1 must be L1
        self.assertEqual(ranked[0]['level'], 'L1')
        self.assertEqual(ranked[0]['predicted_class'], 'A4')
        self.assertGreater(ranked[0]['lesion_severity_score'], 0.60)

        # Other vertebrae must have low severity (< 0.15)
        for v in ranked[1:]:
            self.assertLess(v['lesion_severity_score'], 0.15)
            self.assertEqual(v['predicted_class'], 'Normal')

        # Patient summary verification
        self.assertEqual(pat['primary_lesion_level'], 'L1')
        self.assertEqual(pat['primary_aospine_class'], 'A4')
        self.assertTrue(pat['has_surgical_instability'])
        self.assertEqual(pat['top2_levels'][0], 'L1')

    def test_case_severe_a1_no_a2_leakage(self):
        """Test severe wedge compression A1 does not leak into A2 when no coronal split is present."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.58,  # severe anterior wedging
            'hm_hp_ratio': 0.72,
            'relative_collapse_ratio': 0.70,  # severe collapse < 0.78
            'delta_posterior_mm': 0.1,  # posterior wall completely intact
            'isp_ratio': 1.0,
            'anterior_disc_angle_deg': 2.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.0,
            'q_seg': 0.90,
            # No coronal_split_mm provided
        }
        res = evaluate_aospine_decision_tree(metrics)
        # Must strictly predict A1, with zero leakage to A2
        self.assertEqual(res['predicted_class'], 'A1')
        self.assertGreater(res['class_probabilities']['A1'], 0.70)
        self.assertEqual(res['class_probabilities'].get('A2', 0.0), 0.0)

    def test_case_a2_split_when_explicit_metric_present(self):
        """Test A2 pincer/split classification when explicit coronal split metric is present (> 2.0 mm)."""
        metrics = {
            'level': 'L2',
            'ha_hp_ratio': 0.90,
            'hm_hp_ratio': 0.88,
            'relative_collapse_ratio': 0.92,
            'delta_posterior_mm': 0.3,  # posterior wall intact
            'coronal_split_mm': 4.0,  # explicit vertical split through vertebral body
            'isp_ratio': 1.02,
            'anterior_disc_angle_deg': 2.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.2,
            'q_seg': 0.90,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A2')
        self.assertGreater(res['class_probabilities']['A2'], 0.60)
        self.assertIn('Gãy chẻ/tách A2', res['clinical_rationale_vi'])

    def test_case_severe_a3_asymmetric_collapse_not_a4(self):
        """Test severe asymmetric burst A3 (relative_collapse < 0.78) is not misclassified as A4."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.60,  # severe asymmetric anterior wedge burst
            'hm_hp_ratio': 0.70,
            'relative_collapse_ratio': 0.72,  # < 0.78 overall collapse due to massive upper endplate crater
            'hp_relative_ratio': 0.95,  # posterior height intact
            'delta_posterior_mm': 3.5,  # retropulsion into canal
            'isp_ratio': 1.05,
            'anterior_disc_angle_deg': 4.0,
            'disc_opening_ratio': 1.0,
            'translation_mm': 0.3,
            'q_seg': 0.88,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A3')
        self.assertLess(res['concept_probs']['p_ep2'], 0.40)
        self.assertGreater(res['class_probabilities']['A3'], 0.50)

    def test_thoracolumbar_a1_wedge_regression(self):
        """Regression test for thoracolumbar junction (T12-L1) A1 wedge compression.

        Ensures that subtle physiological ISP ratio (1.08) at the thoracolumbar junction
        does not falsely trigger B2 distraction override on a classic A1 wedge fracture.
        """
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.784,
            'hm_hp_ratio': 0.814,
            'relative_collapse_ratio': 0.953,
            'delta_posterior_mm': 0.3,
            'isp_ratio': 1.080,
            'translation_mm': 0.94,
            'anterior_disc_angle_deg': 12.73,
            'disc_opening_ratio': 1.0,
            'q_seg': 0.88,
        }
        res = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res['predicted_class'], 'A1')
        self.assertGreater(res['confidence'], 0.45)
        self.assertIn('Gãy lún chêm A1', res['clinical_rationale_vi'])
        self.assertLess(res['concept_probs']['p_post_tb'], 0.25)

    def test_hotfix33_b2_vs_burst_gating_keeps_grey_isp_in_m1(self):
        """Hotfix 3.3: clear burst (p_pw >= 0.50) with grey-zone ISP (< 1.45) stays A3/A4 + M1 when s_post_tb < 0.55."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.88,
            'hm_hp_ratio': 0.78,
            'relative_collapse_ratio': 0.82,
            'delta_posterior_mm': 3.2,
            'isp_ratio': 1.38,  # grey zone (1.15 - 1.45)
            'translation_mm': 0.6,
            'q_seg': 0.90,
        }
        probs_grey_tb = {
            'p_trans': 0.05,
            'p_ant_tb': 0.05,
            'p_post_tb': 0.51,  # < 0.55 threshold
            'p_pw': 0.65,
            'p_ep2': 0.25,
            'p_fracture': 0.92,
            'p_split': 0.0,
        }
        res = evaluate_aospine_decision_tree(metrics, fused_concept_probs=probs_grey_tb)
        self.assertEqual(res['predicted_class'], 'A3')
        self.assertTrue(res['modifier_m1'])

        # When s_post_tb >= 0.55, B2 overtakes burst
        probs_confirmed_tb = dict(probs_grey_tb, p_post_tb=0.60)
        res_b2 = evaluate_aospine_decision_tree(metrics, fused_concept_probs=probs_confirmed_tb)
        self.assertEqual(res_b2['predicted_class'], 'B2')

    def test_hotfix33_p_ep2_separates_wedged_a4_from_single_endplate_a3(self):
        """Hotfix 3.3: severe A4 with concomitant wedging (Ha/Hp < 0.75) yields high p_ep2;
        mild/moderate single-endplate A3 (rel_coll >= 0.72) stays A3."""
        # Wedged A4 with severe whole-body + middle collapse & large retropulsion
        wedged_a4 = {
            'level': 'L1',
            'ha_hp_ratio': 0.57,
            'hm_hp_ratio': 0.71,
            'relative_collapse_ratio': 0.62,
            'upper_endplate_deformity_mm': 0.0,
            'lower_endplate_deformity_mm': 1.5,
            'delta_posterior_mm': 5.5,
            'isp_ratio': 1.12,
            'translation_mm': 0.8,
            'q_seg': 0.90,
        }
        res_a4 = evaluate_aospine_decision_tree(wedged_a4)
        self.assertGreater(res_a4['concept_probs']['p_ep2'], 0.80)
        self.assertEqual(res_a4['predicted_class'], 'A4')

        # Bilateral moderate endplate deformities (>= 1.5mm each) also escalate p_ep2
        bilateral_a4 = dict(wedged_a4, relative_collapse_ratio=0.73, hm_hp_ratio=0.78,
                            upper_endplate_deformity_mm=1.6, lower_endplate_deformity_mm=1.7)
        res_bi = evaluate_aospine_decision_tree(bilateral_a4)
        self.assertGreater(res_bi['concept_probs']['p_ep2'], 0.65)
        self.assertEqual(res_bi['predicted_class'], 'A4')

        # Moderate single-endplate A3 (rel_coll >= 0.72, one endplate < 1.5mm) stays A3
        single_ep_a3 = {
            'level': 'L1',
            'ha_hp_ratio': 0.70,
            'hm_hp_ratio': 0.76,
            'relative_collapse_ratio': 0.76,
            'upper_endplate_deformity_mm': 2.6,
            'lower_endplate_deformity_mm': 0.7,
            'delta_posterior_mm': 3.6,
            'isp_ratio': 1.05,
            'translation_mm': 0.4,
            'q_seg': 0.90,
        }
        res_a3 = evaluate_aospine_decision_tree(single_ep_a3)
        self.assertLessEqual(res_a3['concept_probs']['p_ep2'], 0.25)
        self.assertEqual(res_a3['predicted_class'], 'A3')

    def test_hotfix43a_normal_sequence_tiebreak_prefers_higher_anomaly(self):
        """Hotfix 4.3a: when all vertebrae are Normal (lesion_severity_score=0), ranking prioritizes
        higher latent p_abnormal / p_anomaly instead of defaulting to T10."""
        m_crisp = {
            'level': 'T10',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.99,
            'hm_hp_ratio': 0.99,
            'relative_collapse_ratio': 1.00,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00,
            'translation_mm': 0.2,
        }
        m_sub = dict(m_crisp, level='T12', ha_hp_ratio=0.84, relative_collapse_ratio=0.87)
        m_l1 = dict(m_crisp, level='L1')

        p_crisp = {'p_trans': 0.05, 'p_ant_tb': 0.05, 'p_post_tb': 0.05, 'p_pw': 0.05, 'p_ep2': 0.05, 'p_fracture': 0.05, 'p_split': 0.0, 'p_anomaly': 0.08}
        p_t12 = {'p_trans': 0.08, 'p_ant_tb': 0.06, 'p_post_tb': 0.10, 'p_pw': 0.12, 'p_ep2': 0.08, 'p_fracture': 0.25, 'p_split': 0.0, 'p_anomaly': 0.44}
        p_l1 = dict(p_t12, p_anomaly=0.20, p_fracture=0.25)

        res = rank_and_classify_spine([m_crisp, m_t12 := m_sub, m_l1], [p_crisp, p_t12, p_l1])
        self.assertTrue(all(v['predicted_class'] == 'Normal' for v in res['ranked_vertebrae']))
        self.assertTrue(all(v['lesion_severity_score'] == 0.0 for v in res['ranked_vertebrae']))
        self.assertEqual(res['patient_summary']['primary_lesion_level'], 'T12')
        self.assertEqual(res['ranked_vertebrae'][0]['level'], 'T12')
        self.assertEqual(res['ranked_vertebrae'][1]['level'], 'L1')

    def test_phase51_rank_pairing_type_c_and_uncollapsed_penalty(self):
        """Phase 5.1: Type C arbitration demotes pristine neighbor and uncollapsed low-anomaly scores are penalized."""
        m_injured_c = {
            'level': 'T12',
            'q_seg': 0.88,
            'ha_hp_ratio': 0.75,
            'hm_hp_ratio': 0.78,
            'relative_collapse_ratio': 0.72,
            'delta_posterior_mm': 3.5,
            'isp_ratio': 1.05,
            'translation_mm': 5.8,
        }
        m_pristine_c = {
            'level': 'L1',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.96,
            'hm_hp_ratio': 0.97,
            'relative_collapse_ratio': 0.98,
            'delta_posterior_mm': 0.2,
            'isp_ratio': 1.02,
            'translation_mm': 5.8,
        }
        # Give pristine neighbor borderline p_fracture=0.35 (fails old <0.25 check) while morphometry + p_anomaly < 0.35 show intact body
        p_t12 = {'p_trans': 0.85, 'p_ant_tb': 0.05, 'p_post_tb': 0.10, 'p_pw': 0.75, 'p_ep2': 0.20, 'p_fracture': 0.85, 'p_split': 0.0, 'p_anomaly': 0.80}
        p_l1 = {'p_trans': 0.75, 'p_ant_tb': 0.05, 'p_post_tb': 0.05, 'p_pw': 0.30, 'p_ep2': 0.10, 'p_fracture': 0.35, 'p_split': 0.0, 'p_anomaly': 0.18}

        res = rank_and_classify_spine([m_injured_c, m_pristine_c], [p_t12, p_l1])
        by_lvl = {v['level']: v for v in res['ranked_vertebrae']}
        self.assertEqual(by_lvl['T12']['predicted_class'], 'C')
        self.assertEqual(by_lvl['L1']['predicted_class'], 'Normal')
        self.assertEqual(res['patient_summary']['primary_lesion_level'], 'T12')

        # Uncollapsed low-anomaly lesion penalty (0.75x) vs collapsed vertebra with identical concepts
        m_uncoll = dict(m_pristine_c, level='L2', translation_mm=0.2)
        m_coll = dict(m_uncoll, level='L3', relative_collapse_ratio=0.80, ha_hp_ratio=0.78, hm_hp_ratio=0.80)
        p_a3 = {'p_trans': 0.10, 'p_ant_tb': 0.05, 'p_post_tb': 0.10, 'p_pw': 0.75, 'p_ep2': 0.10, 'p_fracture': 0.85, 'p_split': 0.0, 'p_anomaly': 0.20}
        res_pen = rank_and_classify_spine([m_uncoll, m_coll], [dict(p_a3), dict(p_a3)])
        scores = {v['level']: v['lesion_severity_score'] for v in res_pen['ranked_vertebrae']}
        self.assertGreater(scores['L3'], scores['L2'])
        self.assertEqual(res_pen['patient_summary']['primary_lesion_level'], 'L3')

    def test_phase52b_rank_uncollapsed_penalty_excludes_severe_ha_hm_type_c(self):
        """Phase 5.2b: T12 Type C with severe deformity (ha_hp=2.03 > 1.35) is exempt from 0.75x penalty."""
        m_deformed_c = {
            'level': 'T12',
            'q_seg': 0.90,
            'ha_hp_ratio': 2.03,
            'hm_hp_ratio': 1.15,
            'relative_collapse_ratio': 1.01,
            'delta_posterior_mm': 4.2,
            'isp_ratio': 1.00,
            'translation_mm': 6.5,
        }
        m_regular_c = dict(m_deformed_c, level='L1', ha_hp_ratio=1.00, hm_hp_ratio=1.00)
        p_c = {
            'p_trans': 0.80, 'p_ant_tb': 0.05, 'p_post_tb': 0.10,
            'p_pw': 0.65, 'p_ep2': 0.10, 'p_fracture': 0.85,
            'p_split': 0.0, 'p_anomaly': 0.20,
        }
        res = rank_and_classify_spine([m_deformed_c, m_regular_c], [dict(p_c), dict(p_c)])
        scores = {v['level']: v['lesion_severity_score'] for v in res['ranked_vertebrae']}
        self.assertGreater(scores['T12'], scores['L1'])
        self.assertEqual(res['patient_summary']['primary_lesion_level'], 'T12')

    def test_phase53_localization_score_prevents_intact_type_c_or_b2_stealing_top1(self):
        """Localization evidence ranks a fractured body above an intact false-positive class."""
        intact_type_c = {
            'level': 'L5',
            'q_seg': 0.90,
            'ha_hp_ratio': 1.00,
            'hm_hp_ratio': 1.00,
            'relative_collapse_ratio': 0.95,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00,
            'translation_mm': 6.5,
        }
        fractured_l2 = {
            'level': 'L2',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.72,
            'hm_hp_ratio': 0.72,
            'relative_collapse_ratio': 0.72,
            'delta_posterior_mm': 5.9,
            'isp_ratio': 1.00,
            'translation_mm': 0.2,
        }
        false_c_probs = {
            'p_trans': 0.90, 'p_ant_tb': 0.01, 'p_post_tb': 0.01,
            'p_pw': 0.05, 'p_ep2': 0.01, 'p_fracture': 0.10,
            'p_split': 0.0, 'p_anomaly': 0.35, 'dl_p_fracture': 0.10,
        }
        fracture_probs = {
            'p_trans': 0.05, 'p_ant_tb': 0.01, 'p_post_tb': 0.01,
            'p_pw': 0.90, 'p_ep2': 0.30, 'p_fracture': 0.85,
            'p_split': 0.0, 'p_anomaly': 0.78, 'dl_p_fracture': 0.65,
        }

        result = rank_and_classify_spine(
            [intact_type_c, fractured_l2],
            [false_c_probs, fracture_probs],
        )
        by_level = {item['level']: item for item in result['ranked_vertebrae']}
        self.assertEqual(by_level['L5']['predicted_class'], 'C')
        self.assertIn(by_level['L2']['predicted_class'], ('A3', 'A4'))
        self.assertGreater(by_level['L2']['localization_score'], by_level['L5']['localization_score'])
        self.assertEqual(result['patient_summary']['primary_lesion_level'], 'L2')
        self.assertEqual(
            result['patient_summary']['localization_score'],
            by_level['L2']['localization_score'],
        )

        true_type_c = {
            'level': 'T12',
            'q_seg': 0.90,
            'ha_hp_ratio': 2.03,
            'hm_hp_ratio': 1.15,
            'relative_collapse_ratio': 1.01,
            'delta_posterior_mm': 4.2,
            'isp_ratio': 1.00,
            'translation_mm': 6.5,
        }
        true_c_probs = {
            'p_trans': 0.90, 'p_ant_tb': 0.01, 'p_post_tb': 0.01,
            'p_pw': 0.70, 'p_ep2': 0.10, 'p_fracture': 0.85,
            'p_split': 0.0, 'p_anomaly': 0.78, 'dl_p_fracture': 0.80,
        }
        true_c_result = rank_and_classify_spine(
            [true_type_c, fractured_l2],
            [true_c_probs, fracture_probs],
        )
        self.assertEqual(true_c_result['ranked_vertebrae'][0]['level'], 'T12')
        self.assertEqual(true_c_result['ranked_vertebrae'][0]['predicted_class'], 'C')

    def test_phase53b_missing_image_evidence_gets_reduced_localization_score(self):
        metrics = {
            'level': 'C3',
            'q_seg': 0.90,
            'ha_hp_ratio': 1.00,
            'hm_hp_ratio': 1.00,
            'relative_collapse_ratio': 0.98,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00,
            'translation_mm': 6.5,
        }
        concept_probs = {
            'p_trans': 0.90,
            'p_ant_tb': 0.01,
            'p_post_tb': 0.01,
            'p_pw': 0.05,
            'p_ep2': 0.01,
            'p_fracture': 0.10,
            'p_split': 0.0,
        }

        result = rank_and_classify_spine([metrics], [concept_probs])
        vertebra = result['ranked_vertebrae'][0]
        p_abnormal = 1.0 - vertebra['class_probabilities']['Normal']
        expected = (
            0.35 * 0.50 * p_abnormal
            + 0.20 * p_abnormal * (0.50 + 0.50 * vertebra['confidence'])
        ) * 0.55

        self.assertEqual(vertebra['predicted_class'], 'C')
        self.assertEqual(vertebra['localization_score'], round(expected, 4))

    def test_phase54_b2_blocked_by_burst_and_m1_above_145(self):
        """Phase 5.4: burst (s_pw >= 0.50) blocks B2 when s_post_tb < 0.45 even with isp >= 1.45, and sets M1."""
        metrics = {
            'level': 'L1',
            'ha_hp_ratio': 0.54,
            'hm_hp_ratio': 0.54,
            'relative_collapse_ratio': 0.70,
            'delta_posterior_mm': 5.16,
            'isp_ratio': 1.62,
            'translation_mm': 1.01,
            'q_seg': 0.61,
        }
        probs_suppressed_tb = {
            'p_trans': 0.04,
            'p_ant_tb': 0.01,
            'p_post_tb': 0.25,
            'p_pw': 0.76,
            'p_ep2': 0.54,
            'p_fracture': 0.77,
            'p_split': 0.0,
        }
        res = evaluate_aospine_decision_tree(metrics, fused_concept_probs=probs_suppressed_tb)
        self.assertEqual(res['predicted_class'], 'A4')
        self.assertTrue(res['modifier_m1'])

        # Pure rule mode (without fused_concept_probs) preserves B2 when isp_ratio=1.62
        res_rule = evaluate_aospine_decision_tree(metrics)
        self.assertEqual(res_rule['predicted_class'], 'B2')
        self.assertFalse(res_rule['modifier_m1'])

    def test_stage2b_ep2_uniform_crush_and_pw_floor_without_a3_regression(self):
        """Stage 2B: uniform bilateral crush & pw_floor_mm rescue A4 while asymmetric wedge remains A3."""
        uniform_a4 = {
            'level': 'L1', 'ha_hp_ratio': 0.92, 'hm_hp_ratio': 0.92,
            'relative_collapse_ratio': 0.74, 'delta_posterior_mm': 2.5,
            'isp_ratio': 1.05, 'translation_mm': 0.2,
            'upper_endplate_deformity_mm': 0.5, 'lower_endplate_deformity_mm': 0.5,
        }
        p_unif = compute_anatomical_rule_probabilities(uniform_a4)
        self.assertGreaterEqual(p_unif['p_ep2'], 0.60)
        self.assertEqual(evaluate_aospine_decision_tree(uniform_a4)['predicted_class'], 'A4')

        severe_dp_a4 = {
            'level': 'L1', 'ha_hp_ratio': 0.49, 'hm_hp_ratio': 0.83,
            'relative_collapse_ratio': 0.58, 'delta_posterior_mm': 3.03,
            'isp_ratio': 1.10, 'translation_mm': 0.5,
            'upper_endplate_deformity_mm': 1.54, 'lower_endplate_deformity_mm': 0.13,
        }
        p_sev = compute_anatomical_rule_probabilities(severe_dp_a4)
        self.assertGreaterEqual(p_sev['p_ep2'], 0.60)

        asym_a3 = {
            'level': 'L1', 'ha_hp_ratio': 0.70, 'hm_hp_ratio': 0.76,
            'relative_collapse_ratio': 0.72, 'delta_posterior_mm': 3.45,
            'isp_ratio': 1.05, 'translation_mm': 0.5,
            'upper_endplate_deformity_mm': 2.0, 'lower_endplate_deformity_mm': 0.5,
        }
        self.assertEqual(evaluate_aospine_decision_tree(asym_a3)['predicted_class'], 'A3')

    def test_stage2b_probability_splitting_bias_group_a(self):
        """Stage 2B: when P(A3)+P(A4) > P(A1)+P(A2), route to Burst with sum confidence; s_pw=0.40 stays A1."""
        m = {
            'level': 'L1', 'ha_hp_ratio': 0.80, 'hm_hp_ratio': 0.78,
            'relative_collapse_ratio': 0.78, 'delta_posterior_mm': 1.8,
            'isp_ratio': 1.05, 'translation_mm': 0.2,
        }
        probs_split = {
            'p_trans': 0.05, 'p_ant_tb': 0.01, 'p_post_tb': 0.10,
            'p_pw': 0.55, 'p_ep2': 0.50, 'p_fracture': 0.90, 'p_split': 0.0,
        }
        res_burst = evaluate_aospine_decision_tree(m, fused_concept_probs=probs_split)
        self.assertIn(res_burst['predicted_class'], ('A3', 'A4'))
        expected_conf = round(res_burst['class_probabilities']['A3'] + res_burst['class_probabilities']['A4'], 4)
        self.assertEqual(res_burst['confidence'], expected_conf)

        probs_a1 = dict(probs_split, p_pw=0.40)
        res_a1 = evaluate_aospine_decision_tree(m, fused_concept_probs=probs_a1)
        self.assertEqual(res_a1['predicted_class'], 'A1')

    def test_stage2b_regional_bevel_excluded_from_asym_ev(self):
        """Stage 2B: regional_2pillar thoracic bevel (dpw<1.5) excludes asym_ev=0.50, preserving true burst scores."""
        bevel_t7 = {
            'level': 'T7', 'q_seg': 1.0, 'ha_hp_ratio': 1.25, 'hm_hp_ratio': 2.00,
            'relative_collapse_ratio': 0.95, 'delta_posterior_mm': 0.0,
            'isp_ratio': 1.05, 'translation_mm': 0.3,
        }
        lumbar_same = dict(bevel_t7, level='L1')
        p_t7 = {'p_trans': 0.02, 'p_ant_tb': 0.01, 'p_post_tb': 0.05, 'p_pw': 0.05, 'p_ep2': 0.05, 'p_fracture': 0.60, 'p_split': 0.0, 'p_anomaly': 0.50}
        res_t7 = rank_and_classify_spine([bevel_t7], [dict(p_t7)])['ranked_vertebrae'][0]
        res_l1 = rank_and_classify_spine([lumbar_same], [dict(p_t7)])['ranked_vertebrae'][0]
        self.assertLess(res_t7['localization_score'], res_l1['localization_score'])

        burst_t7 = dict(bevel_t7, delta_posterior_mm=3.8, relative_collapse_ratio=0.70)
        p_burst = dict(p_t7, p_pw=0.90, p_fracture=0.95, p_anomaly=0.85)
        res_b = rank_and_classify_spine([burst_t7], [p_burst])['ranked_vertebrae'][0]
        self.assertGreater(res_b['localization_score'], 0.60)

    def test_hierarchy_c_gt_b3_and_temperature_scaling_invariance(self):
        """Step 1 & 2: C > B3 hierarchy gives C >= 0.80 when s_trans=0.85, s_ant_tb=0.70;
        temperature scaling preserves argmax, structural zeros, unit sum, and Normal/fallback."""
        import tempfile
        from pathlib import Path

        m_c = {'level': 'T12', 'q_seg': 0.90, 'translation_mm': 7.1, 'anterior_disc_angle_deg': 27.0}
        probs_cb3 = {
            'p_trans': 0.85, 'p_ant_tb': 0.70, 'p_post_tb': 0.05,
            'p_pw': 0.20, 'p_ep2': 0.10, 'p_fracture': 0.85, 'p_split': 0.0,
        }
        res_c = evaluate_aospine_decision_tree(m_c, fused_concept_probs=probs_cb3, calibration_temperature=1.0)
        self.assertEqual(res_c['predicted_class'], 'C')
        self.assertGreaterEqual(res_c['confidence'], 0.80)

        # Argmax, structural zero (A2=0.0), and unit sum invariance across T > 0
        orig_probs = res_c['class_probabilities']
        for temp in (0.3, 0.7, 1.0, 1.5, 2.0):
            scaled = apply_temperature_scaling(orig_probs, temp)
            self.assertEqual(max(scaled, key=scaled.get), 'C')
            self.assertEqual(scaled['A2'], 0.0)
            self.assertAlmostEqual(sum(scaled.values()), 1.0, places=3)

            res_t = evaluate_aospine_decision_tree(m_c, fused_concept_probs=probs_cb3, calibration_temperature=temp)
            self.assertEqual(res_t['predicted_class'], 'C')
            self.assertAlmostEqual(res_t['confidence'], scaled['C'], places=3)

        # Normal vertebra confidence is NOT altered by calibration temperature
        m_norm = {'level': 'L2', 'ha_hp_ratio': 1.0, 'hm_hp_ratio': 1.0, 'relative_collapse_ratio': 1.0, 'q_seg': 0.92}
        res_n1 = evaluate_aospine_decision_tree(m_norm, calibration_temperature=1.0)
        res_n2 = evaluate_aospine_decision_tree(m_norm, calibration_temperature=1.8)
        self.assertEqual(res_n1['predicted_class'], 'Normal')
        self.assertEqual(res_n1['confidence'], res_n2['confidence'])

        # Borderline fracture does not flip is_indeterminate under temperature scaling
        m_border = {'level': 'T7', 'q_seg': 1.0, 'ha_hp_ratio': 1.25, 'hm_hp_ratio': 2.00, 'relative_collapse_ratio': 0.95}
        p_border = {'p_trans': 0.02, 'p_ant_tb': 0.01, 'p_post_tb': 0.05, 'p_pw': 0.05, 'p_ep2': 0.05, 'p_fracture': 0.60, 'p_split': 0.0}
        b1 = evaluate_aospine_decision_tree(m_border, fused_concept_probs=p_border, calibration_temperature=1.0)
        b2 = evaluate_aospine_decision_tree(m_border, fused_concept_probs=p_border, calibration_temperature=1.5)
        self.assertEqual(b1['is_indeterminate'], b2['is_indeterminate'])
        self.assertFalse(b2['is_indeterminate'])

        # Missing calibration config falls back cleanly to 1.0
        with tempfile.TemporaryDirectory() as tmpd:
            self.assertEqual(load_confidence_calibration_temperature(Path(tmpd) / 'missing.json'), 1.0)

    def test_stage6_a0_and_a2_unlock_and_backward_compat(self):
        """Stage 6: s_process=0.85 yields A0 with positive loc score; s_process=0.0 stays Normal/0.0; s_split=0.80 yields A2."""
        from spinal_ct.aospine_fusion import fuse_vertebra_concept_probabilities
        from spinal_ct.sequence_context import apply_sequence_context_refinement

        intact_m = {
            'level': 'L1', 'ha_hp_ratio': 0.98, 'hm_hp_ratio': 0.97,
            'relative_collapse_ratio': 0.98, 'delta_posterior_mm': 0.0,
            'isp_ratio': 1.02, 'translation_mm': 0.2, 'q_seg': 0.90,
        }
        # s_process = 0.85 on intact body -> A0 ranked above Normal with positive scores
        p_a0 = {
            'p_trans': 0.02, 'p_ant_tb': 0.01, 'p_post_tb': 0.02,
            'p_pw': 0.02, 'p_ep2': 0.02, 'p_fracture': 0.05,
            'p_split': 0.0, 'p_process': 0.85,
        }
        ranked_a0 = rank_and_classify_spine([intact_m], [p_a0])
        top_a0 = ranked_a0['ranked_vertebrae'][0]
        self.assertEqual(top_a0['predicted_class'], 'A0')
        self.assertAlmostEqual(top_a0['lesion_severity_score'], round(0.15 * 0.85, 4), places=4)
        self.assertAlmostEqual(top_a0['localization_score'], round(0.20 * 0.85, 4), places=4)
        self.assertGreater(top_a0['localization_score'], 0.0)

        # Verify sequence context preserves A0 localization_score (does not zero it out)
        class _DummySeqEngine:
            is_ensemble = False
            def predict(self, feats, base_loc, base_probs_7):
                return base_loc, base_probs_7, 0.1

        m_norm2 = dict(intact_m, level='L2')
        p_norm2 = dict(p_a0, p_process=0.0)
        ranked_pair = rank_and_classify_spine([intact_m, m_norm2], [p_a0, p_norm2])
        ref_pair = apply_sequence_context_refinement(
            ranked_pair, enable_sequence_context=True, sequence_context_engine=_DummySeqEngine()
        )
        by_lvl = {v['level']: v for v in ref_pair['ranked_vertebrae']}
        self.assertAlmostEqual(by_lvl['L1']['localization_score'], round(0.20 * 0.85, 4), places=4)
        self.assertEqual(by_lvl['L2']['localization_score'], 0.0)

        # s_process = 0.0 preserves legacy behavior (Normal, scores = 0.0)
        p_leg = dict(p_a0, p_process=0.0)
        top_leg = rank_and_classify_spine([intact_m], [p_leg])['ranked_vertebrae'][0]
        self.assertEqual(top_leg['predicted_class'], 'Normal')
        self.assertEqual(top_leg['lesion_severity_score'], 0.0)
        self.assertEqual(top_leg['localization_score'], 0.0)

        # s_split = 0.80 on fractured body with intact posterior wall -> A2
        fx_m = dict(intact_m, level='L2', ha_hp_ratio=0.78, relative_collapse_ratio=0.84)
        p_a2 = {
            'p_trans': 0.02, 'p_ant_tb': 0.01, 'p_post_tb': 0.02,
            'p_pw': 0.08, 'p_ep2': 0.10, 'p_fracture': 0.90,
            'p_split': 0.80, 'p_process': 0.0,
        }
        res_a2 = evaluate_aospine_decision_tree(fx_m, fused_concept_probs=p_a2)
        self.assertEqual(res_a2['predicted_class'], 'A2')

        # Fusion gating checks
        f_low, _ = fuse_vertebra_concept_probabilities(
            intact_m, dl_probs={
                'p_pw': 0.05, 'p_ep2': 0.05, 'p_post_tb': 0.05, 'p_ant_tb': 0.01,
                'p_trans': 0.05, 'p_fracture': 0.05, 'p_split': 0.40, 'p_process': 0.70,
            },
        )
        self.assertEqual(f_low['p_split'], 0.0)
        self.assertAlmostEqual(f_low['p_process'], 0.70, places=4)

        burst_m = dict(intact_m, delta_posterior_mm=3.5, relative_collapse_ratio=0.70)
        f_burst, _ = fuse_vertebra_concept_probabilities(
            burst_m, dl_probs={
                'p_pw': 0.85, 'p_ep2': 0.80, 'p_post_tb': 0.05, 'p_ant_tb': 0.01,
                'p_trans': 0.05, 'p_fracture': 0.92, 'p_split': 0.65, 'p_process': 0.90,
            },
        )
        self.assertAlmostEqual(f_burst['p_split'], 0.65, places=4)
        self.assertEqual(f_burst['p_process'], 0.0)


if __name__ == '__main__':
    unittest.main()

