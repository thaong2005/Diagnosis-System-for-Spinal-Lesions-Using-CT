"""Unit tests for Phase 2 DualStreamAOSpineNet concept CNN, masked loss, and ONNX export."""
import time
import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnx
import torch

from spinal_ct.aospine_model import (
    DualStreamAOSpineNet,
    MaskedMultiConceptLoss,
    BatchedCPUInferenceEngine,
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
            'head_pw.', 'head_ep2.', 'head_fracture.', 'head_tb.', 'head_trans.',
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


if __name__ == '__main__':
    unittest.main()
