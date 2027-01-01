"""Unit tests for Phase 2 DualStreamAOSpineNet concept CNN, masked loss, and ONNX export."""
import time
import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnx
import torch

from spinal_ct.aospine_model import (
    CONCEPT_NAMES,
    ORDINAL_CLASSES,
    ORDINAL_CLASSES_8,
    AsymmetricEMDSquaredLoss,
    BatchedCPUInferenceEngine,
    DualStreamAOSpineNet,
    EnsembleCPUInferenceEngine,
    MaskedMultiConceptLoss,
    export_to_onnx,
)


class TestAOSpineModel(unittest.TestCase):
    """Test DualStreamAOSpineNet architecture, masked loss, and CPU inference speed."""

    def setUp(self):
        self.model = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        self.model.eval()

    def test_forward_pass_shape_and_speed_cpu(self):
        """Test B=8 forward pass runs on CPU in < 0.25 seconds with outputs in [0.01, 0.99]."""
        batch_size = 8
        dummy_body = torch.randn(batch_size, 5, 128, 128, dtype=torch.float32)
        dummy_arch = torch.randn(batch_size, 5, 128, 128, dtype=torch.float32)

        t0 = time.perf_counter()
        probs_list = self.model.predict_concept_probabilities(dummy_body, dummy_arch)
        latency = time.perf_counter() - t0

        self.assertLess(latency, 0.25, f"B=8 inference latency too high: {latency*1000:.1f}ms (limit 250ms)")
        self.assertEqual(len(probs_list), batch_size)

        for probs in probs_list:
            for k in ['p_pw', 'p_ep2', 'p_post_tb', 'p_ant_tb', 'p_trans', 'p_fracture']:
                self.assertIn(k, probs)
                val = probs[k]
                self.assertGreaterEqual(val, 0.01)
                self.assertLessEqual(val, 0.99)

    def test_masked_loss_gradient_isolation(self):
        """Test MaskedMultiConceptLoss isolates unobserved concepts (zero gradients for masked heads)."""
        trainable_model = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        trainable_model.train()

        b_roi = torch.randn(2, 5, 128, 128)
        a_roi = torch.randn(2, 5, 128, 128)

        out = trainable_model(b_roi, a_roi)
        loss_fn = MaskedMultiConceptLoss()

        # Concept order: [pw, ep2, tb, trans]
        # Supervise pw and tb only; mask out ep2 and trans (m_ep2 = 0, m_trans = 0)
        y = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)

        loss = loss_fn(out, y, mask)
        loss.backward()

        # head_pw and head_tb MUST have gradients
        self.assertIsNotNone(trainable_model.head_pw[0].weight.grad)
        self.assertGreater(float(trainable_model.head_pw[0].weight.grad.abs().sum()), 0.0)

        self.assertIsNotNone(trainable_model.head_tb[0].weight.grad)
        self.assertGreater(float(trainable_model.head_tb[0].weight.grad.abs().sum()), 0.0)

        # head_ep2 and head_trans MUST receive zero gradient because they were masked out
        ep2_grad = trainable_model.head_ep2[0].weight.grad
        self.assertTrue(ep2_grad is None or bool(torch.all(ep2_grad == 0.0)))

        trans_grad = trainable_model.head_trans[0].weight.grad
        self.assertTrue(trans_grad is None or bool(torch.all(trans_grad == 0.0)))

    def test_batched_cpu_inference_engine(self):
        """Test BatchedCPUInferenceEngine processes list of numpy ROIs."""
        engine = BatchedCPUInferenceEngine(self.model)
        body_list = [np.random.randn(5, 128, 128).astype(np.float32) for _ in range(6)]
        arch_list = [np.random.randn(5, 128, 128).astype(np.float32) for _ in range(6)]

        # Warm-up pass for cold-start JIT overhead on Windows CPU
        engine.predict_batch(body_list[:1], arch_list[:1])

        probs, latency = engine.predict_batch(body_list, arch_list)
        self.assertEqual(len(probs), 6)
        self.assertLess(latency, 1.5)

    def test_is_trained_checkpoint_flag(self):
        """Test DualStreamAOSpineNet tracks is_trained_checkpoint attribute."""
        net = DualStreamAOSpineNet()
        self.assertTrue(hasattr(net, 'is_trained_checkpoint'))
        self.assertFalse(net.is_trained_checkpoint)

    def test_export_to_onnx_wrapper_clean_outputs(self):
        """Test export_to_onnx exports exactly 5 concept heads via _ONNXExportWrapper."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "model.onnx"
            res_path = export_to_onnx(self.model, out_path, batch_size=2)
            self.assertTrue(res_path.is_file())
            onnx_model = onnx.load(str(res_path))
            output_names = [o.name for o in onnx_model.graph.output]
            expected = ['logits_pw', 'logits_ep2', 'logits_fracture', 'logits_tb', 'logits_trans']
            self.assertEqual(output_names, expected)

    def test_masked_loss_fracture_conditional_weights_and_backward_compat(self):
        """Phase 5.2: Hard negatives on fractured cases outweigh Normal controls; defaults match 1.0 behavior."""
        torch.manual_seed(0)
        b_roi = torch.randn(2, 5, 128, 128)
        a_roi = torch.randn(2, 5, 128, 128)
        y = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.ones((2, 4), dtype=torch.float32)
        is_frac = torch.tensor([1.0, 0.0], dtype=torch.float32)

        net = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        net.eval()
        with torch.no_grad():
            out = net(b_roi, a_roi)

        loss_default = MaskedMultiConceptLoss()(out, y, mask, is_fractured=is_frac)
        loss_explicit = MaskedMultiConceptLoss(
            hard_negative_weight=1.0,
            normal_concept_weight=1.0,
        )(out, y, mask, is_fractured=is_frac)
        self.assertAlmostEqual(float(loss_default.item()), float(loss_explicit.item()), places=6)

        # Compare weighted loss and tb gradient on a false-positive tb prediction:
        # Fractured hard negative (A3 with y_tb=0) vs Normal (is_fractured=0 with y_tb=0).
        loss_fn_fc = MaskedMultiConceptLoss(
            fracture_weight=0.0,
            hard_negative_weight=3.0,
            normal_concept_weight=0.25,
        )
        y_single = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        mask_single = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)

        logits_fp_frac = {
            'logits_pw': torch.tensor([[0.0]], requires_grad=True),
            'logits_ep2': torch.tensor([[0.0]], requires_grad=True),
            'logits_tb': torch.tensor([[3.0]], requires_grad=True),
            'logits_trans': torch.tensor([[0.0]], requires_grad=True),
            'logits_fracture': torch.tensor([[0.0]], requires_grad=True),
        }
        logits_fp_norm = {
            'logits_pw': torch.tensor([[0.0]], requires_grad=True),
            'logits_ep2': torch.tensor([[0.0]], requires_grad=True),
            'logits_tb': torch.tensor([[3.0]], requires_grad=True),
            'logits_trans': torch.tensor([[0.0]], requires_grad=True),
            'logits_fracture': torch.tensor([[0.0]], requires_grad=True),
        }
        # Evaluate raw weighted BCE contribution using a 2-sample batch where normalization denominator is shared
        logits_pair = {
            'logits_pw': torch.tensor([[0.0], [0.0]], requires_grad=True),
            'logits_ep2': torch.tensor([[0.0], [0.0]], requires_grad=True),
            'logits_tb': torch.tensor([[3.0], [3.0]], requires_grad=True),
            'logits_trans': torch.tensor([[0.0], [0.0]], requires_grad=True),
            'logits_fracture': torch.tensor([[0.0], [0.0]], requires_grad=True),
        }
        loss_pair = loss_fn_fc(
            logits_pair,
            torch.zeros((2, 4), dtype=torch.float32),
            torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32),
            is_fractured=torch.tensor([[1.0], [0.0]], dtype=torch.float32),
        )
        loss_pair.backward()
        grad_frac = abs(float(logits_pair['logits_tb'].grad[0, 0]))
        grad_norm = abs(float(logits_pair['logits_tb'].grad[1, 0]))
        self.assertAlmostEqual(grad_frac / max(grad_norm, 1e-8), 3.0 / 0.25, places=4)
        self.assertGreater(grad_frac, grad_norm * 10.0)

        # Also check scalar loss is strictly higher when hard negative has FP vs Normal having FP
        loss_only_frac = loss_fn_fc(logits_fp_frac, y_single, mask_single, is_fractured=torch.tensor([1.0]))
        loss_only_norm = loss_fn_fc(logits_fp_norm, y_single, mask_single, is_fractured=torch.tensor([0.0]))
        # Single-element normalization cancels constant weight; test asymmetric mixed batch:
        mixed_a = loss_fn_fc(
            {
                'logits_pw': torch.zeros((2, 1)),
                'logits_ep2': torch.zeros((2, 1)),
                'logits_tb': torch.tensor([[3.0], [-3.0]]),
                'logits_trans': torch.zeros((2, 1)),
                'logits_fracture': torch.zeros((2, 1)),
            },
            torch.zeros((2, 4)),
            torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
            is_fractured=torch.tensor([1.0, 0.0]),
        )
        mixed_b = loss_fn_fc(
            {
                'logits_pw': torch.zeros((2, 1)),
                'logits_ep2': torch.zeros((2, 1)),
                'logits_tb': torch.tensor([[-3.0], [3.0]]),
                'logits_trans': torch.zeros((2, 1)),
                'logits_fracture': torch.zeros((2, 1)),
            },
            torch.zeros((2, 4)),
            torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
            is_fractured=torch.tensor([1.0, 0.0]),
        )
        self.assertGreater(float(mixed_a.item()), float(mixed_b.item()) * 2.0)
        self.assertGreater(float(loss_only_frac.item()), 0.0)
        self.assertGreater(float(loss_only_norm.item()), 0.0)

    def test_dualstream_state_dict_keys_and_tb_dropout(self):
        """Phase 5.2: tb_body_dropout adds zero state_dict keys and keeps checkpoint + ONNX compatibility."""
        net = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        self.assertTrue(hasattr(net, 'tb_body_dropout'))
        self.assertAlmostEqual(float(net.tb_body_dropout.p), 0.35, places=6)
        self.assertEqual(len(list(net.tb_body_dropout.parameters())), 0)

        sd_keys = list(net.state_dict().keys())
        self.assertFalse(any('tb_body_dropout' in k for k in sd_keys))
        expected_prefixes = (
            'body_encoder.', 'arch_encoder.',
            'head_pw.', 'head_ep2.', 'head_fracture.', 'head_tb.', 'head_trans.', 'head_ordinal.',
        )
        self.assertTrue(all(k.startswith(expected_prefixes) for k in sd_keys))

        # Round-trip reload and ONNX export
        reloaded = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
        reloaded.load_state_dict(net.state_dict(), strict=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "phase52_check.onnx"
            export_to_onnx(reloaded.eval(), onnx_path, batch_size=2)
            self.assertTrue(onnx_path.is_file())

    def test_posterior_arch_roi_default_fov_115mm(self):
        """Phase 5.2: extract_posterior_arch_roi_25d defaults to DEFAULT_ARCH_PHYSICAL_FOV_MM = 115.0."""
        import inspect
        from spinal_ct.aospine_dataset import (
            DEFAULT_ARCH_PHYSICAL_FOV_MM,
            DEFAULT_PHYSICAL_FOV_MM,
            extract_posterior_arch_roi_25d,
        )

        self.assertEqual(DEFAULT_PHYSICAL_FOV_MM, 80.0)
        self.assertEqual(DEFAULT_ARCH_PHYSICAL_FOV_MM, 115.0)
        sig = inspect.signature(extract_posterior_arch_roi_25d)
        self.assertEqual(sig.parameters['fov_mm'].default, 115.0)

        vol = np.full((120, 140, 20), -200.0, dtype=np.float32)
        vol[40:80, 70:110, 5:15] = 400.0
        arch_mask = np.zeros((120, 140), dtype=bool)
        arch_mask[40:80, 70:110] = True

        roi_default = extract_posterior_arch_roi_25d(vol, arch_mask, (1.0, 1.0, 1.0), slice_x_index=10)
        roi_115 = extract_posterior_arch_roi_25d(
            vol, arch_mask, (1.0, 1.0, 1.0), slice_x_index=10, fov_mm=115.0
        )
        roi_80 = extract_posterior_arch_roi_25d(
            vol, arch_mask, (1.0, 1.0, 1.0), slice_x_index=10, fov_mm=80.0
        )
        np.testing.assert_allclose(roi_default, roi_115, atol=1e-6)
        self.assertFalse(np.allclose(roi_default, roi_80))

    def test_stage3a_tb_arch_only_strict_invariance_and_onnx(self):
        """Stage 3A: tb_arch_only=True makes logits_tb strictly invariant to body_roi and exports clean ONNX."""
        torch.manual_seed(7)
        net = DualStreamAOSpineNet(in_channels=5, feature_dim=128, tb_arch_only=True)
        net.eval()

        arch_roi = torch.randn(3, 5, 128, 128)
        body_a = torch.zeros(3, 5, 128, 128)
        body_b = torch.randn(3, 5, 128, 128) * 5.0 + 2.0

        with torch.no_grad():
            out_a = net(body_a, arch_roi)
            out_b = net(body_b, arch_roi)

        self.assertTrue(torch.allclose(out_a['logits_tb'], out_b['logits_tb'], atol=1e-6))
        self.assertFalse(torch.allclose(out_a['logits_pw'], out_b['logits_pw'], atol=1e-4))
        self.assertEqual(out_a['logits_ordinal'].shape, (3, 6))

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "stage3a_tb_arch.onnx"
            export_to_onnx(net, onnx_path, batch_size=2)
            self.assertTrue(onnx_path.is_file())
            onnx_model = onnx.load(str(onnx_path))
            self.assertEqual(
                [o.name for o in onnx_model.graph.output],
                ['logits_pw', 'logits_ep2', 'logits_fracture', 'logits_tb', 'logits_trans'],
            )

    def test_stage3a_load_checkpoint_backward_and_forward_compat(self):
        """Stage 3A: default DualStreamAOSpineNet().load_checkpoint loads both legacy and new checkpoints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 1. Legacy checkpoint (256-d head_tb, no head_ordinal)
            legacy = DualStreamAOSpineNet(tb_arch_only=False)
            legacy_sd = {k: v for k, v in legacy.state_dict().items() if not k.startswith('head_ordinal.')}
            legacy_pt = tmp / "legacy.pt"
            torch.save(legacy_sd, legacy_pt)

            # 2. New Stage 3A checkpoint (128-d head_tb, with head_ordinal)
            new_net = DualStreamAOSpineNet(tb_arch_only=True)
            new_pt = tmp / "stage3a.pt"
            torch.save(new_net.state_dict(), new_pt)

            loader_a = DualStreamAOSpineNet()
            loader_a.load_checkpoint(legacy_pt)
            self.assertFalse(loader_a.tb_arch_only)
            self.assertEqual(loader_a.head_tb[0].weight.shape[1], 256)
            self.assertTrue(loader_a.is_trained_checkpoint)

            loader_b = DualStreamAOSpineNet()
            loader_b.load_checkpoint(new_pt)
            self.assertTrue(loader_b.tb_arch_only)
            self.assertEqual(loader_b.head_tb[0].weight.shape[1], 128)
            self.assertTrue(loader_b.is_trained_checkpoint)

            b = torch.randn(2, 5, 128, 128)
            a = torch.randn(2, 5, 128, 128)
            self.assertEqual(len(loader_a.predict_concept_probabilities(b, a)), 2)
            self.assertEqual(len(loader_b.predict_concept_probabilities(b, a)), 2)

    def test_stage3a_asymmetric_emd_squared_loss_ratio_and_ignore(self):
        """Stage 3A: under-triage penalty is exactly 1.5x over-triage at equal distance, and y=-1 is ignored."""
        emd_fn = AsymmetricEMDSquaredLoss(under_triage_alpha=1.5)
        # Sharp prediction at class 2 vs true class 4 (under-triage by 2 steps)
        logits_under = torch.tensor([[-50.0, -50.0, 50.0, -50.0, -50.0, -50.0]])
        y_under = torch.tensor([4], dtype=torch.long)
        loss_under = float(emd_fn(logits_under, y_under).item())

        # Sharp prediction at class 4 vs true class 2 (over-triage by 2 steps)
        logits_over = torch.tensor([[-50.0, -50.0, -50.0, -50.0, 50.0, -50.0]])
        y_over = torch.tensor([2], dtype=torch.long)
        loss_over = float(emd_fn(logits_over, y_over).item())

        self.assertAlmostEqual(loss_under, 3.0, places=4)
        self.assertAlmostEqual(loss_over, 2.0, places=4)
        self.assertAlmostEqual(loss_under / loss_over, 1.5, places=4)

        # Ignored label (-1, e.g., B3) returns 0 without NaN
        loss_ignored = emd_fn(logits_under, torch.tensor([-1], dtype=torch.long))
        self.assertEqual(float(loss_ignored.item()), 0.0)
        self.assertFalse(bool(torch.isnan(loss_ignored)))

        # Normal class (y_ordinal == 0) down-weighted by normal_weight=0.50 relative to fractured (y > 0)
        emd_norm_w = AsymmetricEMDSquaredLoss(under_triage_alpha=1.5, normal_weight=0.50)
        logits_batch = torch.cat([logits_over, logits_under], dim=0)  # [y=0 over-triaged, y=4 under-triaged]
        y_batch = torch.tensor([0, 4], dtype=torch.long)
        loss_norm_only = float(emd_fn(logits_over, torch.tensor([0], dtype=torch.long)).item())
        expected_weighted = (0.50 * loss_norm_only + 1.0 * loss_under) / 1.50
        self.assertAlmostEqual(float(emd_norm_w(logits_batch, y_batch).item()), expected_weighted, places=4)

    def test_ensemble_cpu_inference_engine_exact_mean_and_latency(self):
        """Stage 3B: EnsembleCPUInferenceEngine averages member probabilities and runs B=8 < 1.0s."""
        with self.assertRaises(ValueError):
            EnsembleCPUInferenceEngine([])

        models = []
        for seed in (11, 22, 33):
            torch.manual_seed(seed)
            m = DualStreamAOSpineNet(in_channels=5, feature_dim=32)
            models.append(m)

        rng = np.random.default_rng(7)
        bodies = rng.normal(size=(8, 5, 128, 128)).astype(np.float32)
        arches = rng.normal(size=(8, 5, 128, 128)).astype(np.float32)

        member_outputs = [BatchedCPUInferenceEngine(m).predict_batch(bodies, arches)[0] for m in models]
        ens = EnsembleCPUInferenceEngine(models)
        self.assertTrue(ens.is_ensemble)
        self.assertEqual(ens.num_models, 3)

        ens_probs, latency = ens.predict_batch(bodies, arches)
        self.assertEqual(len(ens_probs), 8)
        self.assertLess(latency, 1.0, f"Ensemble B=8 CPU latency too high: {latency:.3f}s")

        for i in range(8):
            for key in CONCEPT_NAMES:
                expected_mean = round(
                    float(np.clip(sum(mo[i][key] for mo in member_outputs) / 3.0, 0.01, 0.99)),
                    4,
                )
                self.assertAlmostEqual(ens_probs[i][key], expected_mean, places=4)
                self.assertGreaterEqual(ens_probs[i][key], 0.01)
                self.assertLessEqual(ens_probs[i][key], 0.99)

    def test_get_aospine_inference_engine_ensemble_and_graceful_fallback(self):
        """Stage 3B: get_aospine_inference_engine loads 5-fold ensemble and falls back when a fold is missing."""
        import spinal_ct.morphometry as morph_mod

        prev_engine = morph_mod._INFERENCE_ENGINE
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                for k in range(5):
                    torch.manual_seed(100 + k)
                    net = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
                    torch.save(net.state_dict(), tmp / f'aospine_dualstream_fold{k}.pt')
                torch.manual_seed(200)
                best_net = DualStreamAOSpineNet(in_channels=5, feature_dim=128)
                torch.save(best_net.state_dict(), tmp / 'aospine_dualstream_best.pt')

                morph_mod._INFERENCE_ENGINE = None
                eng_ens = morph_mod.get_aospine_inference_engine(models_dir=tmp)
                self.assertIsInstance(eng_ens, EnsembleCPUInferenceEngine)
                self.assertTrue(eng_ens.is_ensemble)
                self.assertEqual(eng_ens.num_models, 5)

                # Remove one fold -> graceful fallback to single best checkpoint
                (tmp / 'aospine_dualstream_fold4.pt').unlink()
                morph_mod._INFERENCE_ENGINE = None
                eng_fb = morph_mod.get_aospine_inference_engine(models_dir=tmp)
                self.assertIsInstance(eng_fb, BatchedCPUInferenceEngine)
                self.assertFalse(getattr(eng_fb, 'is_ensemble', False))
        finally:
            morph_mod._INFERENCE_ENGINE = prev_engine

    def test_stage6_tristream_forward_probs_and_checkpoint_autodetect(self):
        """Stage 6: 3-branch forward, axial_roi=None fallback, p_split/p_process, and 2<->3 branch loading."""
        self.assertEqual(len(ORDINAL_CLASSES), 6)
        self.assertEqual(ORDINAL_CLASSES_8, ('Normal', 'A0', 'A1', 'A2', 'A3', 'A4', 'B2', 'C'))

        torch.manual_seed(13)
        net3 = DualStreamAOSpineNet(
            in_channels=5, feature_dim=32, tb_arch_only=False, num_ordinal_classes=8, use_wide_axial=True
        )
        net3.eval()
        b = torch.randn(3, 5, 128, 128)
        a = torch.randn(3, 5, 128, 128)
        ax = torch.randn(3, 5, 128, 128)

        with torch.no_grad():
            out3 = net3(b, a, ax)
            out3_none = net3(b, a, axial_roi=None)

        for k in ('logits_split', 'logits_process', 'f_axial'):
            self.assertIn(k, out3)
            self.assertIn(k, out3_none)
        self.assertEqual(out3['logits_split'].shape, (3, 1))
        self.assertEqual(out3['logits_process'].shape, (3, 1))
        self.assertEqual(out3['logits_ordinal'].shape, (3, 8))

        probs3 = net3.predict_concept_probabilities(b, a, ax)
        self.assertEqual(len(probs3), 3)
        for p in probs3:
            self.assertGreaterEqual(p['p_split'], 0.01)
            self.assertLessEqual(p['p_split'], 0.99)
            self.assertGreaterEqual(p['p_process'], 0.01)
            self.assertLessEqual(p['p_process'], 0.99)

        # 2-branch defaults p_split/p_process to 0.0
        net2 = DualStreamAOSpineNet(in_channels=5, feature_dim=32, num_ordinal_classes=6, use_wide_axial=False)
        probs2 = net2.predict_concept_probabilities(b, a)
        for p in probs2:
            self.assertEqual(p['p_split'], 0.0)
            self.assertEqual(p['p_process'], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pt3 = tmp / 'tri.pt'
            pt2 = tmp / 'dual.pt'
            torch.save(net3.state_dict(), pt3)
            torch.save(net2.state_dict(), pt2)

            # Load 3-branch checkpoint into default 2-branch instance
            loader3 = DualStreamAOSpineNet(in_channels=5, feature_dim=32)
            loader3.load_checkpoint(pt3)
            self.assertTrue(loader3.use_wide_axial)
            self.assertEqual(loader3.num_ordinal_classes, 8)
            self.assertEqual(loader3.head_ordinal[2].weight.shape[0], 8)

            # Load 2-branch checkpoint into 3-branch instance
            loader2 = DualStreamAOSpineNet(in_channels=5, feature_dim=32, num_ordinal_classes=8, use_wide_axial=True)
            loader2.load_checkpoint(pt2)
            self.assertFalse(loader2.use_wide_axial)
            self.assertEqual(loader2.num_ordinal_classes, 6)
            self.assertFalse(hasattr(loader2, 'axial_encoder'))

            # Batched and Ensemble engines propagate use_wide_axial and axial_rois
            eng_b = BatchedCPUInferenceEngine(loader3)
            self.assertTrue(eng_b.use_wide_axial)
            b_np, a_np, ax_np = b.numpy(), a.numpy(), ax.numpy()
            p_b, _ = eng_b.predict_batch(b_np, a_np, axial_rois=ax_np)
            self.assertEqual(len(p_b), 3)
            self.assertGreater(p_b[0]['p_split'], 0.0)

            ens3 = EnsembleCPUInferenceEngine([loader3, loader3])
            self.assertTrue(ens3.use_wide_axial)
            p_e, _ = ens3.predict_batch(b_np, a_np, axial_rois=ax_np)
            self.assertAlmostEqual(p_e[0]['p_split'], p_b[0]['p_split'], places=4)
            self.assertAlmostEqual(p_e[0]['p_process'], p_b[0]['p_process'], places=4)

    def test_stage6_frozen_backbone_invariance_after_aux_step(self):
        """Stage 6B: frozen backbone weights stay 100% identical while aux branch updates."""
        from scripts.train_aospine_mil_8class import (
            FROZEN_BACKBONE_MODULES,
            TRAINABLE_AUX_MODULES,
            _set_model_train_mode,
            compute_strong_aux_loss,
            compute_weak_aux_mil_loss,
            freeze_dualstream_backbone,
        )

        torch.manual_seed(99)
        model = DualStreamAOSpineNet(
            in_channels=5, feature_dim=32, tb_arch_only=False, num_ordinal_classes=6, use_wide_axial=True
        )
        freeze_dualstream_backbone(model)
        _set_model_train_mode(model, freeze_backbone=True)

        frozen_snap = {
            f'{m_name}.{p_name}': p.detach().clone()
            for m_name in FROZEN_BACKBONE_MODULES
            if getattr(model, m_name, None) is not None
            for p_name, p in getattr(model, m_name).named_parameters()
        }
        aux_snap = {
            f'{m_name}.{p_name}': p.detach().clone()
            for m_name in TRAINABLE_AUX_MODULES
            for p_name, p in getattr(model, m_name).named_parameters()
        }

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=1e-2)

        b = torch.randn(3, 5, 128, 128)
        a = torch.randn(3, 5, 128, 128)
        ax = torch.randn(3, 5, 128, 128)
        aux_mask = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)

        optimizer.zero_grad()
        out_s = model(b, a, ax)
        out_w = model(b, a, ax)
        loss = compute_strong_aux_loss(out_s, aux_mask) + 0.5 * compute_weak_aux_mil_loss(
            out_w, 'A0', tau=0.5, device=b.device
        )
        loss.backward()
        optimizer.step()

        # Verify class C yields exact zero loss and skipped gradient contribution
        loss_c = compute_weak_aux_mil_loss(out_w, 'C', tau=0.5, device=b.device)
        self.assertEqual(float(loss_c.item()), 0.0)

        for m_name in FROZEN_BACKBONE_MODULES:
            mod = getattr(model, m_name, None)
            if mod is None:
                continue
            self.assertFalse(mod.training)
            for p_name, p in mod.named_parameters():
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(p.detach(), frozen_snap[f'{m_name}.{p_name}']))

        any_aux_changed = any(
            not torch.equal(p.detach(), aux_snap[f'{m_name}.{p_name}'])
            for m_name in TRAINABLE_AUX_MODULES
            for p_name, p in getattr(model, m_name).named_parameters()
        )
        self.assertTrue(any_aux_changed)


if __name__ == '__main__':
    unittest.main()
