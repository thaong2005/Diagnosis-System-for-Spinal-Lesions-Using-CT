"""Unit tests for Phase 2 & 3: Adaptive Rule Fusion Layer and Biomechanical Guards."""
import unittest

from spinal_ct.aospine_fusion import (
    compute_adaptive_fusion_weights,
    fuse_vertebra_concept_probabilities,
    fuse_and_classify_spine,
)
from spinal_ct.aospine_rules import evaluate_aospine_decision_tree


class TestAOSpineFusion(unittest.TestCase):
    """Test Adaptive Rule Fusion Layer and Biomechanical Guards."""

    def test_adaptive_weights_by_segmentation_quality(self):
        """Test reciprocal reliability: high q_seg favours rules, low q_seg favours DL."""
        # Crisp mask (q_seg = 0.85) -> rule-heavy alpha ~ 0.35
        weights_crisp = compute_adaptive_fusion_weights(q_seg=0.85)
        self.assertAlmostEqual(weights_crisp['pw'], 0.35, places=2)

        # Broken mask (q_seg = 0.30) -> visual-heavy alpha ~ 0.80
        weights_broken = compute_adaptive_fusion_weights(q_seg=0.30)
        self.assertAlmostEqual(weights_broken['pw'], 0.80, places=2)

        # Fallback when model not trained -> alpha = 0.0
        weights_untrained = compute_adaptive_fusion_weights(q_seg=0.90, dl_model_trained=False)
        self.assertEqual(weights_untrained['pw'], 0.0)

    def test_rare_class_a1_rescue_test(self):
        """Test Rare Class n=1 A1 rescue: Intact Wall Guard prevents noisy CNN from causing false A3/A4."""
        # Clinical A1 vertebra: Ha/Hp = 0.62 (wedge deformity), posterior wall pristine (delta_pw = 0.2mm)
        metrics = {
            'level': 'L1',
            'q_seg': 0.85,
            'delta_posterior_mm': 0.2,
            'isp_ratio': 1.02,
            'translation_mm': 0.0,
            'relative_collapse_ratio': 0.88,
            'heights': {
                'anterior_posterior_ratio': 0.62,
                'middle_posterior_ratio': 0.75,
            },
            'ha_hp_ratio': 0.62,
        }

        # Simulated CNN output with high false-positive posterior wall activation
        noisy_dl = {
            'p_pw': 0.75,  # CNN false alarm!
            'p_ep2': 0.10,
            'p_post_tb': 0.05,
            'p_ant_tb': 0.01,
            'p_trans': 0.05,
            'p_fracture': 0.88,
        }

        result = fuse_and_classify_spine([metrics], dl_concept_probs_list=[noisy_dl], dl_model_trained=True)
        top1 = result['ranked_vertebrae'][0]

        # The Intact Wall Guard MUST trigger and cap S_pw <= 0.35, preventing false A3/A4
        diag = top1['fusion_diagnostics']
        self.assertLessEqual(diag['fused_probs']['p_pw'], 0.35)
        self.assertTrue(any('Intact Wall Guard' in g for g in diag['triggered_guards']))

        # Final prediction MUST stay A1 (Wedge Compression)!
        self.assertEqual(top1['predicted_class'], 'A1')

    def test_broken_mask_a4_rescue_test(self):
        """Test Comminuted / Broken Mask A4 rescue: High visual CNN alpha (0.80) rescues geometric rule miss."""
        # Comminuted burst fracture where segmentation mask is fragmented (q_seg = 0.30)
        # leading rule geometry to underestimate retropulsion (delta_pw = 0.5mm, P_Rule = 0.20)
        metrics = {
            'level': 'T12',
            'q_seg': 0.30,
            'delta_posterior_mm': 0.5,
            'isp_ratio': 1.05,
            'translation_mm': 0.0,
            'relative_collapse_ratio': 0.90,  # Rule thinks height is okay
            'heights': {
                'anterior_posterior_ratio': 0.85,
                'middle_posterior_ratio': 0.85,
            },
            'ha_hp_ratio': 0.85,
        }

        # DL CNN visual features correctly identify severe burst and comminution
        dl_burst = {
            'p_pw': 0.92,
            'p_ep2': 0.88,
            'p_post_tb': 0.05,
            'p_ant_tb': 0.01,
            'p_trans': 0.05,
            'p_fracture': 0.95,
        }

        result = fuse_and_classify_spine([metrics], dl_concept_probs_list=[dl_burst], dl_model_trained=True)
        top1 = result['ranked_vertebrae'][0]

        diag = top1['fusion_diagnostics']
        # Alpha should shift to DL (alpha ~ 0.80)
        self.assertAlmostEqual(diag['alpha_weights']['pw'], 0.80, places=2)
        # Fused posterior wall probability should be high
        self.assertGreater(diag['fused_probs']['p_pw'], 0.65)
        self.assertGreater(diag['fused_probs']['p_ep2'], 0.65)

        # Final prediction successfully rescued to A4!
        self.assertEqual(top1['predicted_class'], 'A4')

    def test_boundary_guards_coverage(self):
        """Test Bone Fragment, Distraction, and Translation floor guards."""
        # Bone Fragment Floor Guard (delta_pw >= 2.8)
        m_burst = {'level': 'L1', 'q_seg': 0.80, 'delta_posterior_mm': 3.2, 'isp_ratio': 1.0, 'translation_mm': 0.0}
        dl_low = {'p_pw': 0.10, 'p_ep2': 0.10, 'p_post_tb': 0.10, 'p_ant_tb': 0.01, 'p_trans': 0.10, 'p_fracture': 0.10}
        fused, diag = fuse_vertebra_concept_probabilities(m_burst, dl_low)
        self.assertGreaterEqual(fused['p_pw'], 0.65)
        self.assertTrue(any('Bone Fragment Floor Guard' in g for g in diag['triggered_guards']))

        # Distraction Floor Guard (isp_ratio >= 1.45)
        m_dist = {'level': 'L2', 'q_seg': 0.80, 'delta_posterior_mm': 0.0, 'isp_ratio': 1.45, 'translation_mm': 0.0}
        fused_d, diag_d = fuse_vertebra_concept_probabilities(m_dist, dl_low)
        self.assertGreaterEqual(fused_d['p_post_tb'], 0.65)
        self.assertTrue(any('Distraction Floor Guard' in g for g in diag_d['triggered_guards']))

        # Translation Floor Guard (trans >= 3.8mm for L1)
        m_trans = {'level': 'L1', 'q_seg': 0.80, 'delta_posterior_mm': 0.0, 'isp_ratio': 1.0, 'translation_mm': 4.2}
        fused_t, diag_t = fuse_vertebra_concept_probabilities(m_trans, dl_low)
        self.assertGreaterEqual(fused_t['p_trans'], 0.65)
        self.assertTrue(any('Translation Floor Guard' in g for g in diag_t['triggered_guards']))

    def test_b3_hyperextension_preservation(self):
        """Test B3 hyperextension disruption is preserved even if DL model defaults p_ant_tb=0.01."""
        m_b3 = {'level': 'T11', 'q_seg': 0.40, 'anterior_disc_angle_deg': 21.0, 'disc_opening_ratio': 2.5}
        dl_dummy = {'p_pw': 0.05, 'p_ep2': 0.05, 'p_post_tb': 0.05, 'p_ant_tb': 0.01, 'p_trans': 0.05, 'p_fracture': 0.20}
        res_b3 = fuse_and_classify_spine([m_b3], [dl_dummy], dl_model_trained=True)
        pred_b3 = res_b3['ranked_vertebrae'][0]['predicted_class']
        self.assertEqual(pred_b3, 'B3')

    def test_bone_fragment_floor_prevents_normal_drop(self):
        """Test Bone Fragment Floor Guard raises s_frac so clear burst does not drop to Normal."""
        m_burst = {'level': 'L1', 'q_seg': 0.80, 'delta_posterior_mm': 3.2, 'isp_ratio': 1.0, 'translation_mm': 0.0}
        dl_low = {'p_pw': 0.10, 'p_ep2': 0.10, 'p_post_tb': 0.05, 'p_ant_tb': 0.01, 'p_trans': 0.05, 'p_fracture': 0.05}
        res_burst = fuse_and_classify_spine([m_burst], [dl_low], dl_model_trained=True)
        pred_burst = res_burst['ranked_vertebrae'][0]['predicted_class']
        self.assertIn(pred_burst, ('A3', 'A4'))

    def test_classic_a1_wedge_guard_prevents_false_b2(self):
        """Test Classic A1 Wedge Guard prevents false B2 distraction override on mild wedge metrics."""
        m_a1 = {
            'level': 'L1',
            'q_seg': 0.88,
            'ha_hp_ratio': 0.784,
            'hm_hp_ratio': 0.814,
            'relative_collapse_ratio': 0.953,
            'delta_posterior_mm': 0.3,
            'isp_ratio': 1.080,
            'translation_mm': 0.94,
            'anterior_disc_angle_deg': 12.73,
            'disc_opening_ratio': 1.0,
            'lower_endplate_deformity_mm': 0.0,
        }
        res_fallback = fuse_and_classify_spine([m_a1], dl_concept_probs_list=None, dl_model_trained=False)
        eval_fb = res_fallback['ranked_vertebrae'][0]
        self.assertEqual(eval_fb['predicted_class'], 'A1')
        self.assertLess(eval_fb['concept_probs']['p_post_tb'], 0.25)

    def test_proto_b2_not_blocked_by_guard_6(self):
        """Test is_proto_b2 is not blocked by Guard 6 (Intact Tension Band Guard)."""
        metrics = {
            'level': 'L1',
            'q_seg': 0.85,
            'isp_ratio': 1.05,
            'delta_posterior_mm': 0.0,
            'translation_mm': 0.5,
            'relative_collapse_ratio': 0.95,
            'ha_hp_ratio': 0.92,
            'hm_hp_ratio': 0.90,
        }
        prototype_result = {
            'p_anomaly': 0.78,
            'predicted_class': 'B2',
            'class_probabilities': {'B2': 0.80, 'A4': 0.10, 'A3': 0.05, 'Normal': 0.05},
        }
        fused_probs, diag = fuse_vertebra_concept_probabilities(
            metrics,
            dl_probs=None,
            dl_model_trained=False,
            prototype_result=prototype_result,
        )
        self.assertFalse(any('Intact Tension Band Guard' in g for g in diag['triggered_guards']))
        self.assertGreaterEqual(fused_probs['p_post_tb'], 0.70)
        self.assertTrue(any('Prototype B2 Support' in g for g in diag['triggered_guards']))

    def test_burst_collapse_not_forced_to_type_c_by_guard_4(self):
        """Test is_burst_collapse is not forced into Type C by Guard 4."""
        metrics = {
            'level': 'L1',
            'q_seg': 0.80,
            'delta_posterior_mm': 3.5,
            'relative_collapse_ratio': 0.65,
            'translation_mm': 4.2,
            'isp_ratio': 1.0,
            'ha_hp_ratio': 0.60,
            'hm_hp_ratio': 0.62,
        }
        prototype_result = {
            'p_anomaly': 0.85,
            'predicted_class': 'A4',
            'class_probabilities': {'A4': 0.82, 'A3': 0.10, 'Normal': 0.02},
        }
        fused_probs, diag = fuse_vertebra_concept_probabilities(
            metrics,
            dl_probs=None,
            dl_model_trained=False,
            prototype_result=prototype_result,
        )
        self.assertFalse(any('Translation Floor Guard' in g for g in diag['triggered_guards']))
        self.assertLessEqual(fused_probs['p_trans'], 0.45)
        self.assertTrue(any('Burst Collapse Guard' in g for g in diag['triggered_guards']))

        res = fuse_and_classify_spine(
            [metrics],
            dl_concept_probs_list=None,
            dl_model_trained=False,
            prototype_results_list=[prototype_result],
        )
        pred_cls = res['ranked_vertebrae'][0]['predicted_class']
        self.assertIn(pred_cls, ('A4', 'A3'))
        self.assertNotEqual(pred_cls, 'C')

    def test_guard3_intact_neighbor_does_not_force_b2(self):
        """Hotfix 3.2 Guard 3: intact adjacent vertebra with moderate isp_ratio stays Normal."""
        intact_l2 = {
            'level': 'L2',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.95,
            'hm_hp_ratio': 0.95,
            'relative_collapse_ratio': 1.05,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.53,
            'translation_mm': 1.2,
        }
        fused, diag = fuse_vertebra_concept_probabilities(intact_l2, dl_probs=None, dl_model_trained=False)
        self.assertFalse(any('Distraction Floor Guard' in g for g in diag['triggered_guards']))
        self.assertLess(fused['p_post_tb'], 0.65)
        self.assertLess(fused['p_fracture'], 0.25)

        # Standalone extreme widening (>= 1.65) or multimodal B2 confirmation still triggers Guard 3
        proto_b2 = {'p_anomaly': 0.85, 'predicted_class': 'B2', 'class_probabilities': {'B2': 0.80}}
        fused_proto, diag_proto = fuse_vertebra_concept_probabilities(
            intact_l2, dl_probs=None, dl_model_trained=False, prototype_result=proto_b2
        )
        self.assertTrue(any('Distraction Floor Guard' in g for g in diag_proto['triggered_guards']))
        self.assertGreaterEqual(fused_proto['p_post_tb'], 0.65)

    def test_guard4_intact_lower_lumbar_physiological_slip_not_type_c(self):
        """Hotfix 3.2 Guard 4: intact L4/L5 with 6-7mm degenerative slip is protected from Type C."""
        intact_l5 = {
            'level': 'L5',
            'q_seg': 0.90,
            'ha_hp_ratio': 1.0,
            'hm_hp_ratio': 1.0,
            'relative_collapse_ratio': 1.05,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.0,
            'translation_mm': 7.1,
        }
        fused, diag = fuse_vertebra_concept_probabilities(intact_l5, dl_probs=None, dl_model_trained=False)
        self.assertLessEqual(fused['p_trans'], 0.45)
        self.assertTrue(any('Lower Lumbar Degenerative Slip Guard' in g for g in diag['triggered_guards']))

        res = fuse_and_classify_spine([intact_l5], dl_concept_probs_list=None, dl_model_trained=False)
        self.assertNotEqual(res['ranked_vertebrae'][0]['predicted_class'], 'C')

        # True L5 dislocation (>= 7.5 mm) still classifies as C
        true_c_l5 = dict(intact_l5, translation_mm=8.5, isp_ratio=1.80)
        res_c = fuse_and_classify_spine([true_c_l5], dl_concept_probs_list=None, dl_model_trained=False)
        self.assertEqual(res_c['ranked_vertebrae'][0]['predicted_class'], 'C')

    def test_guard5_severe_burst_not_overridden_to_b3_and_intact_neighbor_unfloored(self):
        """Hotfix 3.2 Guard 5: severe A4 burst with secondary wedging is not overridden to B3."""
        burst_l1 = {
            'level': 'L1',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.57,
            'hm_hp_ratio': 0.71,
            'relative_collapse_ratio': 0.62,
            'delta_posterior_mm': 5.5,
            'isp_ratio': 1.18,
            'translation_mm': 1.4,
            'anterior_disc_angle_deg': 18.25,
            'disc_opening_ratio': 3.24,
        }
        res = fuse_and_classify_spine([burst_l1], dl_concept_probs_list=None, dl_model_trained=False)
        top1 = res['ranked_vertebrae'][0]
        self.assertIn(top1['predicted_class'], ('A4', 'A3'))
        self.assertNotEqual(top1['predicted_class'], 'B3')
        self.assertTrue(any('Burst Kyphosis B3 Suppression' in g for g in top1['fusion_diagnostics']['triggered_guards']))

        # Intact neighbor exposed to large adjacent disc angle must not get synthetic s_frac=0.65
        intact_t11 = {
            'level': 'T11',
            'q_seg': 0.90,
            'ha_hp_ratio': 1.0,
            'hm_hp_ratio': 0.90,
            'relative_collapse_ratio': 0.95,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.0,
            'translation_mm': 1.2,
            'anterior_disc_angle_deg': 20.0,
            'disc_opening_ratio': 2.4,
        }
        fused_t11, _ = fuse_vertebra_concept_probabilities(intact_t11, dl_probs=None, dl_model_trained=False)
        self.assertLess(fused_t11['p_fracture'], 0.25)

    def test_decision_tree_p_abnormal_prevents_normal_and_preserves_raw_metrics(self):
        """Hotfix 3.2 rules: high aggregate p_abnormal beats Normal argmax; Normal preserves raw_metrics."""
        diffuse_probs = {
            'p_trans': 0.10,
            'p_ant_tb': 0.25,
            'p_post_tb': 0.25,
            'p_pw': 0.35,
            'p_ep2': 0.35,
            'p_fracture': 0.72,
            'p_split': 0.0,
        }
        res_abn = evaluate_aospine_decision_tree({'level': 'L1', 'q_seg': 0.85}, fused_concept_probs=diffuse_probs)
        self.assertNotEqual(res_abn['predicted_class'], 'Normal')

        res_norm = evaluate_aospine_decision_tree({
            'level': 'L2',
            'q_seg': 0.90,
            'ha_hp_ratio': 0.96,
            'hm_hp_ratio': 0.95,
            'relative_collapse_ratio': 0.98,
            'delta_posterior_mm': 0.85,
            'isp_ratio': 1.05,
            'translation_mm': 1.1,
        })
        self.assertEqual(res_norm['predicted_class'], 'Normal')
        self.assertAlmostEqual(res_norm['raw_metrics']['delta_posterior_mm'], 0.85, places=2)
        self.assertAlmostEqual(res_norm['raw_metrics']['isp_ratio'], 1.05, places=3)

    def test_hotfix33_is_proto_b2_tightened_on_clear_burst(self):
        """Hotfix 3.3: marginal prototype B2 with clear posterior wall burst (delta_pw >= 2.8)
        and narrow ISP (< 1.30) must NOT trigger Guard 8 / override A3/A4 into B2."""
        burst_l1 = {
            'level': 'L1',
            'q_seg': 0.90,
            'delta_posterior_mm': 5.8,
            'isp_ratio': 1.14,
            'translation_mm': 0.5,
            'relative_collapse_ratio': 0.75,
            'ha_hp_ratio': 0.85,
            'hm_hp_ratio': 0.78,
            'upper_endplate_deformity_mm': 2.2,
            'lower_endplate_deformity_mm': 0.6,
        }
        # Prototype bank slightly favors B2 over A3 (margin = 0.06 < 0.15)
        marginal_proto_b2 = {
            'p_anomaly': 0.72,
            'predicted_class': 'B2',
            'class_probabilities': {'B2': 0.32, 'A3': 0.26, 'A4': 0.20, 'Normal': 0.22},
        }
        dl_ambig = {
            'p_pw': 0.80,
            'p_ep2': 0.25,
            'p_post_tb': 0.60,
            'p_ant_tb': 0.05,
            'p_trans': 0.10,
            'p_fracture': 0.85,
        }
        res = fuse_and_classify_spine(
            [burst_l1],
            dl_concept_probs_list=[dl_ambig],
            dl_model_trained=True,
            prototype_results_list=[marginal_proto_b2],
        )
        top1 = res['ranked_vertebrae'][0]
        self.assertNotIn('Prototype B2 Support', ' '.join(top1['fusion_diagnostics']['triggered_guards']))
        self.assertEqual(top1['predicted_class'], 'A3')

        # Conversely, strong margin (>= 0.15) AND CNN confirmation (dl_tb >= 0.55) does trigger Guard 8
        strong_proto_b2 = {
            'p_anomaly': 0.85,
            'predicted_class': 'B2',
            'class_probabilities': {'B2': 0.52, 'A3': 0.20, 'A4': 0.15, 'Normal': 0.13},
        }
        fused_strong, diag_strong = fuse_vertebra_concept_probabilities(
            burst_l1,
            dl_probs=dl_ambig,
            dl_model_trained=True,
            prototype_result=strong_proto_b2,
        )
        self.assertTrue(any('Prototype B2 Support' in g for g in diag_strong['triggered_guards']))
        self.assertGreaterEqual(fused_strong['p_post_tb'], 0.70)

    def test_principle1_multimodal_normal_consensus_preserves_true_c(self):
        """Principle 1: intact heights + Normal prototype + low CNN suppresses edge noise across T10-L5
        without suppressing true Type C dislocation (ha_hp out of bounds / trans >= thresh)."""
        # Physiological L5 with spurious borderline delta_pw and moderate lordotic translation (< 5.5mm)
        normal_l5 = {
            'level': 'L5',
            'q_seg': 0.90,
            'relative_collapse_ratio': 0.96,
            'ha_hp_ratio': 1.02,
            'hm_hp_ratio': 0.98,
            'delta_posterior_mm': 5.2,
            'isp_ratio': 1.20,
            'translation_mm': 4.4,  # < 5.5 L4/L5 trans_thresh
            'anterior_disc_angle_deg': 26.0,
            'disc_opening_ratio': 2.2,
        }
        proto_norm = {'is_anomaly': False, 'p_anomaly': 0.22, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.85}}
        dl_low = {'p_fracture': 0.18, 'p_pw': 0.15, 'p_post_tb': 0.16, 'p_ant_tb': 0.12, 'p_trans': 0.14, 'p_ep2': 0.10}

        fused_n, diag_n = fuse_vertebra_concept_probabilities(
            normal_l5, dl_probs=dl_low, dl_model_trained=True, prototype_result=proto_norm
        )
        self.assertTrue(any('Multimodal Normal Consensus' in g for g in diag_n['triggered_guards']))
        self.assertLessEqual(fused_n['p_pw'], 0.35)
        self.assertLessEqual(fused_n['p_trans'], 0.35)
        self.assertLessEqual(fused_n['p_post_tb'], 0.35)
        self.assertLessEqual(fused_n['p_fracture'], 0.35)

        res_n = fuse_and_classify_spine([normal_l5], [dl_low], dl_model_trained=True, prototype_results_list=[proto_norm])
        self.assertEqual(res_n['ranked_vertebrae'][0]['predicted_class'], 'Normal')

        # True Type C (e.g. T12 wedge-dislocation: ha_hp=2.03, trans_mm=6.6, proto=Normal) is NOT suppressed
        true_c_t12 = {
            'level': 'T12',
            'q_seg': 0.90,
            'relative_collapse_ratio': 1.01,
            'ha_hp_ratio': 2.03,
            'hm_hp_ratio': 1.15,
            'delta_posterior_mm': 4.7,
            'isp_ratio': 1.00,
            'translation_mm': 6.6,
        }
        res_c = fuse_and_classify_spine([true_c_t12], [dl_low], dl_model_trained=True, prototype_results_list=[proto_norm])
        top_c = res_c['ranked_vertebrae'][0]
        self.assertFalse(any('Multimodal Normal Consensus' in g for g in top_c['fusion_diagnostics']['triggered_guards']))
        self.assertEqual(top_c['predicted_class'], 'C')

    def test_principle2_burst_vs_b2_consensus_at_guard3(self):
        """Principle 2: clear burst (delta_pw >= 2.8) with isp_ratio=1.48 and proto=A3 stays A3
        instead of B2; true proto=B2 at the same metrics still classifies as B2."""
        burst_l1 = {
            'level': 'L1',
            'q_seg': 0.90,
            'delta_posterior_mm': 5.8,
            'isp_ratio': 1.48,
            'translation_mm': 0.8,
            'relative_collapse_ratio': 0.73,
            'ha_hp_ratio': 0.72,
            'hm_hp_ratio': 0.76,
            'upper_endplate_deformity_mm': 2.5,
            'lower_endplate_deformity_mm': 0.6,
        }
        dl_burst_ambig = {
            'p_pw': 0.85,
            'p_ep2': 0.18,
            'p_post_tb': 0.65,
            'p_ant_tb': 0.05,
            'p_trans': 0.08,
            'p_fracture': 0.90,
        }
        proto_a3 = {
            'is_anomaly': True,
            'p_anomaly': 0.85,
            'predicted_class': 'A3',
            'class_probabilities': {'A3': 0.70, 'A4': 0.15, 'B2': 0.05, 'Normal': 0.10},
        }
        res_a3 = fuse_and_classify_spine([burst_l1], [dl_burst_ambig], dl_model_trained=True, prototype_results_list=[proto_a3])
        top_a3 = res_a3['ranked_vertebrae'][0]
        self.assertFalse(any('Distraction Floor Guard' in g for g in top_a3['fusion_diagnostics']['triggered_guards']))
        self.assertEqual(top_a3['predicted_class'], 'A3')

        # Conversely, true proto=B2 at the exact same burst+ISP metrics activates B2
        proto_b2 = {
            'is_anomaly': True,
            'p_anomaly': 0.85,
            'predicted_class': 'B2',
            'class_probabilities': {'B2': 0.75, 'A3': 0.10, 'A4': 0.10, 'Normal': 0.05},
        }
        res_b2 = fuse_and_classify_spine([burst_l1], [dl_burst_ambig], dl_model_trained=True, prototype_results_list=[proto_b2])
        top_b2 = res_b2['ranked_vertebrae'][0]
        self.assertTrue(any('Distraction Floor Guard' in g for g in top_b2['fusion_diagnostics']['triggered_guards']))
        self.assertEqual(top_b2['predicted_class'], 'B2')

    def test_hotfix43a_multimodal_normal_caps_s_ant_tb(self):
        """Hotfix 4.3a: intact T11 with large anterior disc angle (22 deg, opening 2.5)
        satisfying Multimodal Normal Consensus caps p_ant_tb <= 0.25 and stays Normal (not B3)."""
        intact_t11 = {
            'level': 'T11',
            'q_seg': 0.90,
            'relative_collapse_ratio': 1.12,
            'ha_hp_ratio': 0.99,
            'hm_hp_ratio': 0.86,
            'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00,
            'translation_mm': 0.8,
            'anterior_disc_angle_deg': 22.0,
            'disc_opening_ratio': 2.5,
            'upper_endplate_deformity_mm': 2.5,
            'lower_endplate_deformity_mm': 0.5,
        }
        proto_norm = {'is_anomaly': False, 'p_anomaly': 0.15, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.90}}
        # Simulates p_ant_tb default low (<= 0.02) where initial blend falls back to p_rule['p_ant_tb']
        dl_norm = {'p_fracture': 0.09, 'p_pw': 0.05, 'p_post_tb': 0.09, 'p_ant_tb': 0.01, 'p_trans': 0.06, 'p_ep2': 0.06}

        fused, diag = fuse_vertebra_concept_probabilities(
            intact_t11, dl_probs=dl_norm, dl_model_trained=True, prototype_result=proto_norm
        )
        self.assertLessEqual(fused['p_ant_tb'], 0.25)
        self.assertLessEqual(fused['p_frac' if 'p_frac' in fused else 'p_fracture'], 0.35)
        self.assertTrue(any('S_ant_tb' in g for g in diag['triggered_guards']))

        res = fuse_and_classify_spine([intact_t11], [dl_norm], dl_model_trained=True, prototype_results_list=[proto_norm])
        self.assertEqual(res['ranked_vertebrae'][0]['predicted_class'], 'Normal')

    def test_phase51_multimodal_normal_slip_and_guard_fixes(self):
        """Phase 5.1: strong visual normal suppresses false lumbar slip while preserving severe bursts, B2, and C."""
        # 1. Strong visual normal suppresses borderline physiological translation > trans_thresh (L4 trans=7.8 < 7.5+3.5)
        slip_l4 = {
            'level': 'L4',
            'q_seg': 0.90,
            'relative_collapse_ratio': 0.96,
            'ha_hp_ratio': 1.00,
            'hm_hp_ratio': 0.97,
            'delta_posterior_mm': 0.5,
            'isp_ratio': 1.15,
            'translation_mm': 7.8,
        }
        proto_strong_norm = {'is_anomaly': False, 'p_anomaly': 0.20, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.90}}
        dl_strong_norm = {'p_fracture': 0.12, 'p_pw': 0.10, 'p_post_tb': 0.10, 'p_ant_tb': 0.08, 'p_trans': 0.14, 'p_ep2': 0.10}
        res_slip = fuse_and_classify_spine([slip_l4], [dl_strong_norm], dl_model_trained=True, prototype_results_list=[proto_strong_norm])
        top_slip = res_slip['ranked_vertebrae'][0]
        self.assertEqual(top_slip['predicted_class'], 'Normal')
        self.assertFalse(any('Translation Floor Guard' in g for g in top_slip['fusion_diagnostics']['triggered_guards']))
        self.assertTrue(any('Multimodal Normal Consensus' in g for g in top_slip['fusion_diagnostics']['triggered_guards']))

        # True Type C (T12 ha_hp=2.03, trans=6.6) stays C
        true_c_t12 = {
            'level': 'T12', 'q_seg': 0.90, 'relative_collapse_ratio': 1.01,
            'ha_hp_ratio': 2.03, 'hm_hp_ratio': 1.15, 'delta_posterior_mm': 4.7,
            'isp_ratio': 1.00, 'translation_mm': 6.6,
        }
        res_c = fuse_and_classify_spine([true_c_t12], [dl_strong_norm], dl_model_trained=True, prototype_results_list=[proto_strong_norm])
        self.assertEqual(res_c['ranked_vertebrae'][0]['predicted_class'], 'C')

        # 2. Guard 7 preserves B2 when isp >= 1.55 and CNN strongly reports fracture (p_fracture >= 0.55)
        b2_clear = {
            'level': 'T12', 'q_seg': 0.85, 'relative_collapse_ratio': 0.82,
            'ha_hp_ratio': 0.84, 'hm_hp_ratio': 0.85, 'delta_posterior_mm': 0.5,
            'isp_ratio': 1.60, 'translation_mm': 0.5,
        }
        dl_b2 = {'p_fracture': 0.72, 'p_pw': 0.15, 'p_post_tb': 0.70, 'p_ant_tb': 0.05, 'p_trans': 0.10, 'p_ep2': 0.15}
        proto_low_anom = {'is_anomaly': False, 'p_anomaly': 0.25, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.75}}
        fused_g7, diag_g7 = fuse_vertebra_concept_probabilities(b2_clear, dl_probs=dl_b2, dl_model_trained=True, prototype_result=proto_low_anom)
        self.assertFalse(any('Prototype Anomaly Gating' in g for g in diag_g7['triggered_guards']))
        self.assertGreaterEqual(fused_g7['p_post_tb'], 0.65)

        # 3. Guard 3 Concept Collapse fix: dl_pw >= 0.80 and (dl_pw - dl_tb) >= 0.15 prevents false B2; proto=A1/A3 caps S_post_tb
        burst_collapse_ambig = {
            'level': 'L1', 'q_seg': 0.88, 'relative_collapse_ratio': 0.70,
            'ha_hp_ratio': 0.72, 'hm_hp_ratio': 0.74, 'delta_posterior_mm': 2.2,
            'isp_ratio': 1.40, 'translation_mm': 0.5, 'upper_endplate_deformity_mm': 2.5, 'lower_endplate_deformity_mm': 0.5,
        }
        dl_burst_dom = {'p_fracture': 0.90, 'p_pw': 0.88, 'p_post_tb': 0.60, 'p_ant_tb': 0.05, 'p_trans': 0.08, 'p_ep2': 0.15}
        proto_a3 = {'is_anomaly': True, 'p_anomaly': 0.82, 'predicted_class': 'A3', 'class_probabilities': {'A3': 0.68, 'A1': 0.15, 'B2': 0.05}}
        fused_g3, diag_g3 = fuse_vertebra_concept_probabilities(burst_collapse_ambig, dl_probs=dl_burst_dom, dl_model_trained=True, prototype_result=proto_a3)
        self.assertTrue(any('Burst vs B2 Consensus Guard' in g for g in diag_g3['triggered_guards']))
        self.assertLessEqual(fused_g3['p_post_tb'], 0.25)

        # 4. Guard 1 severe_visual_burst unclipped (not classic A1, rel_coll < 0.72, dl_pw >= 0.85, p_anom >= 0.50)
        severe_burst_no_pw_rule = {
            'level': 'L1', 'q_seg': 0.72, 'relative_collapse_ratio': 0.66,
            'ha_hp_ratio': 0.72, 'hm_hp_ratio': 0.62, 'delta_posterior_mm': 0.7,
            'isp_ratio': 1.05, 'translation_mm': 0.4,
            'upper_endplate_deformity_mm': 2.8, 'lower_endplate_deformity_mm': 2.6,
        }
        dl_severe_pw = {'p_fracture': 0.92, 'p_pw': 0.94, 'p_post_tb': 0.10, 'p_ant_tb': 0.05, 'p_trans': 0.05, 'p_ep2': 0.85}
        proto_burst = {'is_anomaly': True, 'p_anomaly': 0.78, 'predicted_class': 'A4', 'class_probabilities': {'A4': 0.80}}
        fused_g1, diag_g1 = fuse_vertebra_concept_probabilities(severe_burst_no_pw_rule, dl_probs=dl_severe_pw, dl_model_trained=True, prototype_result=proto_burst)
        self.assertFalse(any('Intact Wall Guard' in g for g in diag_g1['triggered_guards']))
        self.assertGreater(fused_g1['p_pw'], 0.35)

    def test_phase51b_regional_2pillar_intact_slip_and_proto_obliquity_guard(self):
        """Phase 5.1b: regional_2pillar protects intact C3-T9 from false C/B2 while keeping true Type C."""
        # 1. Intact T1 / C7 hinge with physiological/3mm mask step-off (trans=6.9mm < 7.5mm) stays non-C
        intact_t1 = {
            'level': 'T1', 'q_seg': 0.90, 'relative_collapse_ratio': 1.0,
            'ha_hp_ratio': 1.0, 'hm_hp_ratio': 1.0, 'delta_posterior_mm': 0.0,
            'isp_ratio': 0.90, 'translation_mm': 6.9,
        }
        proto_anom = {'is_anomaly': True, 'p_anomaly': 0.72, 'predicted_class': 'A1', 'class_probabilities': {'A1': 0.70}}
        res_t1 = fuse_and_classify_spine([intact_t1], [None], dl_model_trained=True, prototype_results_list=[proto_anom])
        top_t1 = res_t1['ranked_vertebrae'][0]
        self.assertNotEqual(top_t1['predicted_class'], 'C')
        self.assertLessEqual(top_t1['concept_probs']['p_trans'], 0.45)
        self.assertTrue(any('Regional Intact Slip Guard' in g for g in top_t1['fusion_diagnostics']['triggered_guards']))

        # 2a. True C6 dislocation with vertebral fracture (rel_coll=0.72, trans=5.0mm) -> C
        c6_frac_c = {
            'level': 'C6', 'q_seg': 0.85, 'relative_collapse_ratio': 0.72,
            'ha_hp_ratio': 0.75, 'hm_hp_ratio': 0.76, 'delta_posterior_mm': 0.5,
            'isp_ratio': 1.10, 'translation_mm': 5.0,
        }
        res_c6_frac = fuse_and_classify_spine([c6_frac_c], [None], dl_model_trained=True, prototype_results_list=[proto_anom])
        self.assertEqual(res_c6_frac['ranked_vertebrae'][0]['predicted_class'], 'C')

        # 2b. True C6 extreme dislocation (trans=8.5mm >= 7.5mm) even if body heights intact -> C
        c6_extreme_c = {
            'level': 'C6', 'q_seg': 0.90, 'relative_collapse_ratio': 0.95,
            'ha_hp_ratio': 0.95, 'hm_hp_ratio': 0.96, 'delta_posterior_mm': 0.0,
            'isp_ratio': 1.00, 'translation_mm': 8.5,
        }
        res_c6_ext = fuse_and_classify_spine([c6_extreme_c], [None], dl_model_trained=True, prototype_results_list=[proto_anom])
        self.assertEqual(res_c6_ext['ranked_vertebrae'][0]['predicted_class'], 'C')

        # 3. Intact T9 with Normal prototype (is_anomaly=False, p_anomaly=0.25) and isp_ratio=1.67
        # triggers Thoracic Spinous Obliquity Guard and does NOT report B2
        intact_t9_obl = {
            'level': 'T9', 'q_seg': 0.88, 'relative_collapse_ratio': 0.92,
            'ha_hp_ratio': 0.95, 'hm_hp_ratio': 0.95, 'delta_posterior_mm': 1.1,
            'isp_ratio': 1.67, 'translation_mm': 1.0, 'anterior_disc_angle_deg': 2.0,
        }
        proto_t9_norm = {'is_anomaly': False, 'p_anomaly': 0.25, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.80}}
        res_t9 = fuse_and_classify_spine([intact_t9_obl], [None], dl_model_trained=True, prototype_results_list=[proto_t9_norm])
        top_t9 = res_t9['ranked_vertebrae'][0]
        self.assertNotEqual(top_t9['predicted_class'], 'B2')
        self.assertLessEqual(top_t9['concept_probs']['p_post_tb'], 0.35)
        self.assertTrue(any('Thoracic Spinous Obliquity Guard' in g for g in top_t9['fusion_diagnostics']['triggered_guards']))

        # 4. C7 with beveling endplate noise (rel_coll=1.03, ha_hp=0.95, hm_hp=1.58, up_def=3.2) -> ep_noise_thresh=6.5
        # recognizes is_body_intact=True -> activates Regional Intact Slip Guard (not C)
        c7_bevel = {
            'level': 'C7', 'q_seg': 0.90, 'relative_collapse_ratio': 1.03,
            'ha_hp_ratio': 0.95, 'hm_hp_ratio': 1.58,
            'upper_endplate_deformity_mm': 3.2, 'lower_endplate_deformity_mm': 0.5,
            'delta_posterior_mm': 0.0, 'isp_ratio': 0.90, 'translation_mm': 6.9,
        }
        res_c7 = fuse_and_classify_spine([c7_bevel], [None], dl_model_trained=True, prototype_results_list=[proto_anom])
        top_c7 = res_c7['ranked_vertebrae'][0]
        self.assertNotEqual(top_c7['predicted_class'], 'C')
        self.assertTrue(any('Regional Intact Slip Guard' in g for g in top_c7['fusion_diagnostics']['triggered_guards']))

        # 5. Intact T9 with domain-shift anomalous A3 prototype (not B2) and isp_ratio=1.67
        # still activates Thoracic Spinous Obliquity Guard (not B2)
        t9_shift = {
            'level': 'T9', 'q_seg': 0.88, 'relative_collapse_ratio': 0.91,
            'ha_hp_ratio': 0.92, 'hm_hp_ratio': 0.92,
            'delta_posterior_mm': 1.1, 'isp_ratio': 1.67, 'translation_mm': 0.5,
        }
        proto_t9_a3 = {
            'is_anomaly': True, 'p_anomaly': 0.85, 'predicted_class': 'A3',
            'class_probabilities': {'A3': 0.60, 'B2': 0.15},
        }
        res_t9_shift = fuse_and_classify_spine([t9_shift], [None], dl_model_trained=True, prototype_results_list=[proto_t9_a3])
        top_t9_shift = res_t9_shift['ranked_vertebrae'][0]
        self.assertNotEqual(top_t9_shift['predicted_class'], 'B2')
        self.assertLessEqual(top_t9_shift['concept_probs']['p_post_tb'], 0.35)
        self.assertTrue(any('Thoracic Spinous Obliquity Guard' in g for g in top_t9_shift['fusion_diagnostics']['triggered_guards']))

    def test_phase52b_guard7_ant_tb_capping_and_b3_preservation(self):
        """Phase 5.2b: Guard 7 caps s_ant_tb <= 0.35 for mild disc_deg (<25) & intact body (rel_coll >= 0.90),
        while preserving true B3 hyperextension when disc_deg >= 25.0."""
        proto_norm = {
            'is_anomaly': False, 'p_anomaly': 0.21, 'predicted_class': 'Normal',
            'class_probabilities': {'Normal': 0.79},
        }
        dl_low = {
            'p_pw': 0.05, 'p_ep2': 0.03, 'p_post_tb': 0.19,
            'p_ant_tb': 0.01, 'p_trans': 0.18, 'p_fracture': 0.11,
        }
        false_b3_t12 = {
            'level': 'T12', 'q_seg': 0.90, 'relative_collapse_ratio': 1.21,
            'ha_hp_ratio': 0.77, 'hm_hp_ratio': 0.89, 'delta_posterior_mm': 0.7,
            'isp_ratio': 1.02, 'translation_mm': 2.5,
            'anterior_disc_angle_deg': 18.4, 'disc_opening_ratio': 3.55,
        }
        res_sup = fuse_and_classify_spine(
            [false_b3_t12], dl_concept_probs_list=[dl_low], dl_model_trained=True, prototype_results_list=[proto_norm]
        )
        top_sup = res_sup['ranked_vertebrae'][0]
        self.assertLessEqual(top_sup['concept_probs']['p_ant_tb'], 0.35)
        self.assertEqual(top_sup['predicted_class'], 'Normal')
        self.assertTrue(any('Anterior Tension Band Floor Guard' in g for g in top_sup['fusion_diagnostics']['triggered_guards']))
        self.assertTrue(any('Prototype Anomaly Gating' in g for g in top_sup['fusion_diagnostics']['triggered_guards']))

        true_b3_t12 = dict(false_b3_t12, anterior_disc_angle_deg=26.0)
        res_b3 = fuse_and_classify_spine(
            [true_b3_t12], dl_concept_probs_list=[dl_low], dl_model_trained=True, prototype_results_list=[proto_norm]
        )
        top_b3 = res_b3['ranked_vertebrae'][0]
        self.assertGreaterEqual(top_b3['concept_probs']['p_ant_tb'], 0.65)
        self.assertEqual(top_b3['predicted_class'], 'B3')

    def test_phase54_burst_vs_b2_consensus_and_true_b2_preservation(self):
        """Phase 5.4: A4 burst with high ISP (without CNN/Proto B2) stays non-B2 + M1; true B2 stays B2."""
        # 1a. Burst A4 with 1.5mm mask widening (dp=4.77, isp=2.04 < 2.15), proto=A3, dl_tb=0.35
        a4_burst = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.52,
            'ha_hp_ratio': 1.50, 'hm_hp_ratio': 1.40, 'delta_posterior_mm': 4.77,
            'isp_ratio': 2.04, 'translation_mm': 1.62,
        }
        dl_a4 = {'p_pw': 0.78, 'p_ep2': 0.53, 'p_post_tb': 0.35, 'p_ant_tb': 0.01, 'p_trans': 0.13, 'p_fracture': 0.81}
        proto_a3 = {'is_anomaly': True, 'p_anomaly': 0.51, 'predicted_class': 'A3', 'class_probabilities': {'A3': 0.25, 'A4': 0.23, 'B2': 0.16}}
        res_a4 = fuse_and_classify_spine([a4_burst], [dl_a4], dl_model_trained=True, prototype_results_list=[proto_a3])
        top_a4 = res_a4['ranked_vertebrae'][0]
        self.assertEqual(top_a4['predicted_class'], 'A4')
        self.assertTrue(top_a4['modifier_m1'])
        self.assertLessEqual(top_a4['concept_probs']['p_post_tb'], 0.25)

        # 1b. Collapsed A4 with small delta_pw (dp=0.0, rel_coll=0.74, isp=1.47), proto=A4 -> suppressed from B2
        a4_collapsed_small_dp = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.74,
            'ha_hp_ratio': 0.93, 'hm_hp_ratio': 0.93, 'delta_posterior_mm': 0.0,
            'isp_ratio': 1.47, 'translation_mm': 0.18,
        }
        dl_low_tb = {'p_pw': 0.29, 'p_ep2': 0.19, 'p_post_tb': 0.25, 'p_ant_tb': 0.01, 'p_trans': 0.11, 'p_fracture': 0.31}
        proto_a4 = {'is_anomaly': True, 'p_anomaly': 0.96, 'predicted_class': 'A4', 'class_probabilities': {'A4': 0.30, 'A3': 0.26, 'B2': 0.28}}
        res_col = fuse_and_classify_spine([a4_collapsed_small_dp], [dl_low_tb], dl_model_trained=True, prototype_results_list=[proto_a4])
        top_col = res_col['ranked_vertebrae'][0]
        self.assertNotEqual(top_col['predicted_class'], 'B2')
        self.assertLessEqual(top_col['concept_probs']['p_post_tb'], 0.25)

        # 2a. True B2 with proto=B2 and margin >= 0.06 (dp=4.11, isp=1.53) -> B2
        b2_proto = {
            'level': 'L1', 'q_seg': 0.89, 'relative_collapse_ratio': 0.67,
            'ha_hp_ratio': 0.71, 'hm_hp_ratio': 0.71, 'delta_posterior_mm': 4.11,
            'isp_ratio': 1.53, 'translation_mm': 0.87,
        }
        dl_b2 = {'p_pw': 0.85, 'p_ep2': 0.63, 'p_post_tb': 0.46, 'p_ant_tb': 0.01, 'p_trans': 0.22, 'p_fracture': 0.88}
        proto_true_b2 = {'is_anomaly': True, 'p_anomaly': 0.88, 'predicted_class': 'B2', 'class_probabilities': {'B2': 0.32, 'A4': 0.24, 'A3': 0.19}}
        res_b2_1 = fuse_and_classify_spine([b2_proto], [dl_b2], dl_model_trained=True, prototype_results_list=[proto_true_b2])
        self.assertEqual(res_b2_1['ranked_vertebrae'][0]['predicted_class'], 'B2')

        # 2b. True B2 with extreme widening (isp=2.68 >= 2.15) even if proto=A3 -> B2
        b2_extreme = {
            'level': 'L2', 'q_seg': 1.0, 'relative_collapse_ratio': 0.18,
            'ha_hp_ratio': 0.79, 'hm_hp_ratio': 0.58, 'delta_posterior_mm': 3.95,
            'isp_ratio': 2.68, 'translation_mm': 1.67,
        }
        res_b2_2 = fuse_and_classify_spine([b2_extreme], [dl_b2], dl_model_trained=True, prototype_results_list=[proto_a3])
        self.assertEqual(res_b2_2['ranked_vertebrae'][0]['predicted_class'], 'B2')

    def test_phase54_mid_thoracic_borderline_guard(self):
        """Phase 5.4: T5-T9 borderline metrics stay Normal while severe thoracic fractures stay A3/A4."""
        # 1. Borderline T9 with single-endplate 3mm noise (rel_coll=0.84, hm_hp=0.75, dp=1.98, proto=A1 p_anom=0.53)
        t9_border = {
            'level': 'T9', 'q_seg': 1.0, 'relative_collapse_ratio': 0.839,
            'ha_hp_ratio': 0.898, 'hm_hp_ratio': 0.746,
            'upper_endplate_deformity_mm': 3.93, 'lower_endplate_deformity_mm': 0.0,
            'delta_posterior_mm': 1.98, 'isp_ratio': 0.916, 'translation_mm': 0.0,
        }
        proto_t9 = {'is_anomaly': True, 'p_anomaly': 0.5266, 'predicted_class': 'A1', 'class_probabilities': {'A1': 0.16, 'A3': 0.12}}
        res_t9 = fuse_and_classify_spine([t9_border], [None], dl_model_trained=True, prototype_results_list=[proto_t9])
        top_t9 = res_t9['ranked_vertebrae'][0]
        self.assertEqual(top_t9['predicted_class'], 'Normal')
        self.assertLessEqual(top_t9['concept_probs']['p_pw'], 0.25)
        self.assertLessEqual(top_t9['concept_probs']['p_fracture'], 0.35)
        self.assertTrue(any('Mid-Thoracic Regional Borderline Guard' in g for g in top_t9['fusion_diagnostics']['triggered_guards']))

        # 2. Severe mid-thoracic burst fracture (rel_coll=0.55, dp=3.2) is NOT suppressed
        t7_burst = {
            'level': 'T7', 'q_seg': 0.90, 'relative_collapse_ratio': 0.55,
            'ha_hp_ratio': 0.75, 'hm_hp_ratio': 0.72,
            'upper_endplate_deformity_mm': 2.8, 'lower_endplate_deformity_mm': 2.5,
            'delta_posterior_mm': 3.2, 'isp_ratio': 1.05, 'translation_mm': 0.5,
        }
        res_t7 = fuse_and_classify_spine([t7_burst], [None], dl_model_trained=True, prototype_results_list=[proto_t9])
        self.assertIn(res_t7['ranked_vertebrae'][0]['predicted_class'], ('A3', 'A4'))

    def test_phase55_severe_collapse_without_mid_pw_triggers_burst_collapse_guard(self):
        """Phase 5.5: severe symmetric collapse (rel_coll < 0.65) suppresses false Type C when dl_trans_low."""
        collapsed_a4 = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.586,
            'ha_hp_ratio': 0.818, 'hm_hp_ratio': 0.818, 'delta_posterior_mm': 0.0,
            'isp_ratio': 1.05, 'translation_mm': 4.86,
        }
        dl_a4 = {'p_pw': 0.78, 'p_ep2': 0.55, 'p_post_tb': 0.32, 'p_ant_tb': 0.01, 'p_trans': 0.10, 'p_fracture': 0.85}
        proto_a4 = {'is_anomaly': True, 'p_anomaly': 0.88, 'predicted_class': 'A4', 'class_probabilities': {'A4': 0.50, 'A3': 0.25}}
        res = fuse_and_classify_spine([collapsed_a4], [dl_a4], dl_model_trained=True, prototype_results_list=[proto_a4])
        top1 = res['ranked_vertebrae'][0]
        self.assertNotEqual(top1['predicted_class'], 'C')
        self.assertLessEqual(top1['concept_probs']['p_trans'], 0.45)
        self.assertTrue(any('Burst Collapse Guard' in g for g in top1['fusion_diagnostics']['triggered_guards']))

        # Intact-body Type C dislocation still stays Type C
        true_c = {
            'level': 'T12', 'q_seg': 0.90, 'relative_collapse_ratio': 0.98,
            'ha_hp_ratio': 0.95, 'hm_hp_ratio': 0.95, 'delta_posterior_mm': 1.5,
            'isp_ratio': 1.10, 'translation_mm': 6.0,
        }
        res_c = fuse_and_classify_spine([true_c], [dl_a4], dl_model_trained=True, prototype_results_list=[proto_a4])
        self.assertEqual(res_c['ranked_vertebrae'][0]['predicted_class'], 'C')

    def test_phase55c_strong_visual_normal_guards_lumbar_slip(self):
        """Phase 5.5c: intact L4/L5 with 7.8mm slip, p_anom=0.43 (is_anomaly=False) and all CNN < 0.15 stays Normal."""
        for lvl in ('L4', 'L5'):
            slip = {
                'level': lvl, 'q_seg': 1.0, 'relative_collapse_ratio': 0.98,
                'ha_hp_ratio': 0.95, 'hm_hp_ratio': 1.02, 'delta_posterior_mm': 0.0,
                'isp_ratio': 1.0, 'translation_mm': 7.84,
            }
            dl_low = {'p_pw': 0.05, 'p_ep2': 0.05, 'p_post_tb': 0.09, 'p_ant_tb': 0.01, 'p_trans': 0.07, 'p_fracture': 0.08}
            proto_norm = {'is_anomaly': False, 'p_anomaly': 0.43, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.90}}
            res = fuse_and_classify_spine([slip], [dl_low], dl_model_trained=True, prototype_results_list=[proto_norm])
            top1 = res['ranked_vertebrae'][0]
            self.assertEqual(top1['predicted_class'], 'Normal')
            self.assertTrue(any('Multimodal Normal Consensus' in g for g in top1['fusion_diagnostics']['triggered_guards']))

    def test_phase55c_clear_burst_blocks_noisy_proto_b2_margin(self):
        """Phase 5.5c: clear burst with dominant dl_pw and noisy B2 margin (<0.05) stays A3/A4; margin >= 0.05 stays B2."""
        burst = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.58,
            'ha_hp_ratio': 0.50, 'hm_hp_ratio': 0.82, 'delta_posterior_mm': 3.05,
            'isp_ratio': 1.48, 'translation_mm': 0.82,
        }
        dl_burst = {'p_pw': 0.96, 'p_ep2': 0.78, 'p_post_tb': 0.65, 'p_ant_tb': 0.01, 'p_trans': 0.32, 'p_fracture': 0.96}
        proto_noisy_b2 = {
            'is_anomaly': True, 'p_anomaly': 0.75, 'predicted_class': 'B2',
            'class_probabilities': {'A3': 0.31, 'A4': 0.23, 'B2': 0.34, 'C': 0.05},
        }
        res_noisy = fuse_and_classify_spine([burst], [dl_burst], dl_model_trained=True, prototype_results_list=[proto_noisy_b2])
        self.assertIn(res_noisy['ranked_vertebrae'][0]['predicted_class'], ('A3', 'A4'))

        # Even with delta_pw=1.46 (below pw_thresh) + severe collapse rel_coll=0.64 + dl_pw=0.88, noisy B2 margin is blocked
        burst_low_dp = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.64,
            'ha_hp_ratio': 0.60, 'hm_hp_ratio': 0.78, 'delta_posterior_mm': 1.46,
            'isp_ratio': 1.42, 'translation_mm': 2.8,
        }
        dl_low_dp = {'p_pw': 0.88, 'p_ep2': 0.75, 'p_post_tb': 0.63, 'p_ant_tb': 0.01, 'p_trans': 0.24, 'p_fracture': 0.90}
        res_low_dp = fuse_and_classify_spine([burst_low_dp], [dl_low_dp], dl_model_trained=True, prototype_results_list=[proto_noisy_b2])
        self.assertNotEqual(res_low_dp['ranked_vertebrae'][0]['predicted_class'], 'B2')

        proto_real_b2 = {
            'is_anomaly': True, 'p_anomaly': 0.95, 'predicted_class': 'B2',
            'class_probabilities': {'A3': 0.21, 'A4': 0.23, 'B2': 0.287, 'C': 0.05},
        }
        res_real = fuse_and_classify_spine([burst], [dl_burst], dl_model_trained=True, prototype_results_list=[proto_real_b2])
        self.assertEqual(res_real['ranked_vertebrae'][0]['predicted_class'], 'B2')

    def test_phase55c_severe_collapse_type_c_with_high_dl_trans_stays_c(self):
        """Phase 5.5c: severe collapse with borderline translation [3.8, 5.3) and dl_trans >= 0.50 remains Type C."""
        sev_c = {
            'level': 'T12', 'q_seg': 1.0, 'relative_collapse_ratio': 0.55,
            'ha_hp_ratio': 0.75, 'hm_hp_ratio': 0.78, 'delta_posterior_mm': 2.5,
            'isp_ratio': 1.20, 'translation_mm': 4.6,
        }
        dl_c = {'p_pw': 0.80, 'p_ep2': 0.65, 'p_post_tb': 0.50, 'p_ant_tb': 0.01, 'p_trans': 0.60, 'p_fracture': 0.90}
        proto_c = {'is_anomaly': True, 'p_anomaly': 0.92, 'predicted_class': 'C', 'class_probabilities': {'C': 0.55, 'A4': 0.25}}
        res = fuse_and_classify_spine([sev_c], [dl_c], dl_model_trained=True, prototype_results_list=[proto_c])
        self.assertEqual(res['ranked_vertebrae'][0]['predicted_class'], 'C')

    def test_stage2b_multimodal_visual_burst_support(self):
        """Stage 2B: severe_visual_burst rescues borderline-dpw burst when CNN+Proto+Morph agree, without hurting A1."""
        borderline_burst = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.82,
            'ha_hp_ratio': 0.93, 'hm_hp_ratio': 0.79, 'delta_posterior_mm': 0.93,
            'isp_ratio': 1.26, 'translation_mm': 0.62,
        }
        dl_high = {'p_pw': 0.87, 'p_ep2': 0.68, 'p_post_tb': 0.30, 'p_ant_tb': 0.02, 'p_trans': 0.15, 'p_fracture': 0.90}
        proto_a3 = {'is_anomaly': True, 'p_anomaly': 0.58, 'predicted_class': 'A3', 'class_probabilities': {'A3': 0.45, 'A4': 0.20}}

        fused_b, diag_b = fuse_vertebra_concept_probabilities(
            borderline_burst, dl_probs=dl_high, dl_model_trained=True, prototype_result=proto_a3
        )
        self.assertGreaterEqual(fused_b['p_pw'], 0.55)
        self.assertTrue(any('Multimodal Visual Burst Support' in g for g in diag_b['triggered_guards']))

        # dl_pw < 0.85 must NOT trigger Multimodal Visual Burst Support
        dl_mid = dict(dl_high, p_pw=0.73)
        fused_mid, diag_mid = fuse_vertebra_concept_probabilities(
            borderline_burst, dl_probs=dl_mid, dl_model_trained=True, prototype_result=proto_a3
        )
        self.assertLess(fused_mid['p_pw'], 0.55)
        self.assertFalse(any('Multimodal Visual Burst Support' in g for g in diag_mid['triggered_guards']))

        # Classic A1 wedge (delta_pw=0.30, dl_pw=0.17) must remain A1
        classic_a1 = {
            'level': 'L1', 'q_seg': 1.0, 'relative_collapse_ratio': 0.95,
            'ha_hp_ratio': 0.78, 'hm_hp_ratio': 0.81, 'delta_posterior_mm': 0.30,
            'isp_ratio': 1.00, 'translation_mm': 0.40,
        }
        dl_a1 = {'p_pw': 0.17, 'p_ep2': 0.10, 'p_post_tb': 0.08, 'p_ant_tb': 0.01, 'p_trans': 0.05, 'p_fracture': 0.25}
        proto_norm = {'is_anomaly': False, 'p_anomaly': 0.39, 'predicted_class': 'Normal', 'class_probabilities': {'Normal': 0.70}}
        res_a1 = fuse_and_classify_spine([classic_a1], [dl_a1], dl_model_trained=True, prototype_results_list=[proto_norm])
        self.assertEqual(res_a1['ranked_vertebrae'][0]['predicted_class'], 'A1')

    def test_proportional_translation_floor_guard(self):
        """Step 1: Translation Floor Guard scales linearly from 0.65 at threshold up to 0.90 cap."""
        dl_low = {'p_pw': 0.10, 'p_ep2': 0.10, 'p_post_tb': 0.05, 'p_ant_tb': 0.01, 'p_trans': 0.10, 'p_fracture': 0.10}
        # L1 effective_trans_thresh = 3.8mm
        fused_38, diag_38 = fuse_vertebra_concept_probabilities(
            {'level': 'L1', 'q_seg': 0.85, 'translation_mm': 3.8}, dl_low, dl_model_trained=True
        )
        self.assertAlmostEqual(fused_38['p_trans'], 0.65, places=4)
        self.assertTrue(any('S_trans floored to 0.65' in g for g in diag_38['triggered_guards']))

        fused_55, diag_55 = fuse_vertebra_concept_probabilities(
            {'level': 'L1', 'q_seg': 0.85, 'translation_mm': 5.5}, dl_low, dl_model_trained=True
        )
        self.assertAlmostEqual(fused_55['p_trans'], 0.786, places=3)
        self.assertTrue(any('S_trans floored to 0.79' in g for g in diag_55['triggered_guards']))

        fused_71, diag_71 = fuse_vertebra_concept_probabilities(
            {'level': 'L1', 'q_seg': 0.85, 'translation_mm': 7.1}, dl_low, dl_model_trained=True
        )
        self.assertAlmostEqual(fused_71['p_trans'], 0.90, places=4)
        self.assertAlmostEqual(fused_71['p_fracture'], 0.90, places=4)
        self.assertTrue(any('S_trans floored to 0.90' in g for g in diag_71['triggered_guards']))

        # Intact vertebra below threshold remains unaffected
        fused_ok, diag_ok = fuse_vertebra_concept_probabilities(
            {'level': 'L1', 'q_seg': 0.90, 'translation_mm': 1.2}, dl_low, dl_model_trained=True
        )
        self.assertLess(fused_ok['p_trans'], 0.50)
        self.assertFalse(any('Translation Floor Guard' in g for g in diag_ok['triggered_guards']))


if __name__ == '__main__':
    unittest.main()
