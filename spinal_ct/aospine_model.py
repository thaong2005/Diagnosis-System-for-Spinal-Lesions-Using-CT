"""Dual-Stream 2.5D Concept Network for AO Spine Classification (Phase 2 & 3).

Optimized for pure offline CPU execution on desktop/workstation environments.
Uses lightweight depthwise-separable convolutional blocks and GroupNorm
to extract anatomical features and predict multi-task concept probabilities
without any external weights or network calls.
"""
from __future__ import annotations

import time
from typing import Any, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONCEPT_NAMES = ['p_pw', 'p_ep2', 'p_post_tb', 'p_ant_tb', 'p_trans', 'p_fracture']
ORDINAL_CLASSES = ('Normal', 'A1', 'A3', 'A4', 'B2', 'C')
ORDINAL_CLASSES_8 = ('Normal', 'A0', 'A1', 'A2', 'A3', 'A4', 'B2', 'C')


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise-Separable Convolution with GroupNorm and GELU activation."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        # Use GroupNorm with max 8 groups (or divisor of out_channels)
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.gn = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.gn(x)
        return self.act(x)


class StreamEncoder25D(nn.Module):
    """Lightweight 2.5D ROI Encoder producing a 128-dimensional anatomical representation."""

    def __init__(self, in_channels: int = 5, feature_dim: int = 128):
        super().__init__()
        # Initial stem: (B, 5, 128, 128) -> (B, 32, 64, 64)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        # Stage 1: (B, 32, 64, 64) -> (B, 64, 32, 32)
        self.stage1 = DepthwiseSeparableConv2d(32, 64, stride=2)
        # Stage 2: (B, 64, 32, 32) -> (B, 96, 16, 16)
        self.stage2 = DepthwiseSeparableConv2d(64, 96, stride=2)
        # Stage 3: (B, 96, 16, 16) -> (B, feature_dim, 8, 8)
        self.stage3 = DepthwiseSeparableConv2d(96, feature_dim, stride=2)

        # Global average pool + projector
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)


class DualStreamAOSpineNet(nn.Module):
    """Dual-Stream 2.5D Anatomical Concept Network.

    Streams:
    - body_encoder: processes body_canal_roi (5, 128, 128) -> f_body (128-d)
    - arch_encoder: processes posterior_arch_roi (5, 128, 128) -> f_arch (128-d)

    Heads:
    - head_pw(f_body) -> Logits for posterior wall compromise P_DL(pw)
    - head_ep2(f_body) -> Logits for both endplates comminution P_DL(ep2)
    - head_fracture(f_body) -> Logits for vertebral body fracture P_DL(fracture)
    - head_tb(cat([f_body, f_arch])) -> Logits for tension band disruption P_DL(tb)
    - head_trans(cat([f_body, f_arch])) -> Logits for translation / dislocation P_DL(trans)
    """

    def __init__(
        self,
        in_channels: int = 5,
        feature_dim: int = 128,
        tb_arch_only: bool = False,
        num_ordinal_classes: int = 6,
        use_wide_axial: bool = False,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.feature_dim = feature_dim
        self.tb_arch_only = bool(tb_arch_only)
        self.num_ordinal_classes = int(num_ordinal_classes)
        self.use_wide_axial = bool(use_wide_axial)
        self.body_encoder = StreamEncoder25D(in_channels=self.in_channels, feature_dim=feature_dim)
        self.arch_encoder = StreamEncoder25D(in_channels=self.in_channels, feature_dim=feature_dim)

        # Concept Heads
        self.head_pw = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.head_ep2 = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.head_fracture = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        tb_in_dim = feature_dim if self.tb_arch_only else feature_dim * 2
        self.head_tb = nn.Sequential(
            nn.Linear(tb_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.tb_body_dropout = nn.Dropout(p=0.35)
        self.tb_arch_dropout = nn.Dropout(p=0.20)
        self.head_trans = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.head_ordinal = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, self.num_ordinal_classes),
        )
        if self.use_wide_axial:
            self._init_wide_axial_modules()
        self.is_trained_checkpoint: bool = False

    def _init_wide_axial_modules(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize the optional 3rd wide-axial branch and its A2/A0 heads."""
        self.axial_encoder = StreamEncoder25D(in_channels=self.in_channels, feature_dim=self.feature_dim)
        self.head_split = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.head_process = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        if device is not None or dtype is not None:
            self.axial_encoder.to(device=device, dtype=dtype)
            self.head_split.to(device=device, dtype=dtype)
            self.head_process.to(device=device, dtype=dtype)
        self.use_wide_axial = True

    def _rebuild_head_ordinal(self, num_ordinal_classes: int) -> None:
        """Rebuild head_ordinal output layer to match checkpoint class count (e.g. 6 vs 8)."""
        ref_param = next(self.head_ordinal.parameters())
        self.num_ordinal_classes = int(num_ordinal_classes)
        self.head_ordinal = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, self.num_ordinal_classes),
        ).to(device=ref_param.device, dtype=ref_param.dtype)

    def _rebuild_head_tb(self, tb_arch_only: bool) -> None:
        """Rebuild head_tb input layer to match checkpoint architecture (128-d vs 256-d)."""
        ref_param = next(self.head_tb.parameters())
        tb_in_dim = self.feature_dim if tb_arch_only else self.feature_dim * 2
        self.head_tb = nn.Sequential(
            nn.Linear(tb_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device=ref_param.device, dtype=ref_param.dtype)
        self.tb_arch_only = tb_arch_only

    def load_checkpoint(self, checkpoint_path: str | Path, map_location: str = 'cpu') -> None:
        """Load model state_dict from a trained checkpoint file with 2-branch/3-branch compatibility."""
        ckpt = torch.load(checkpoint_path, map_location=map_location)
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt

        tb_w = state_dict.get('head_tb.0.weight')
        if tb_w is not None:
            in_dim = int(tb_w.shape[1])
            if in_dim == self.feature_dim and not self.tb_arch_only:
                self._rebuild_head_tb(True)
            elif in_dim == self.feature_dim * 2 and self.tb_arch_only:
                self._rebuild_head_tb(False)

        ord_w = state_dict.get('head_ordinal.2.weight')
        if ord_w is not None and int(ord_w.shape[0]) != self.num_ordinal_classes:
            self._rebuild_head_ordinal(int(ord_w.shape[0]))

        has_axial = 'axial_encoder.stem.0.weight' in state_dict
        if has_axial and not self.use_wide_axial:
            ref_param = next(self.body_encoder.parameters())
            self._init_wide_axial_modules(device=ref_param.device, dtype=ref_param.dtype)
        elif (not has_axial) and self.use_wide_axial:
            for attr in ('axial_encoder', 'head_split', 'head_process'):
                if hasattr(self, attr):
                    delattr(self, attr)
            self.use_wide_axial = False

        if 'head_ordinal.0.weight' in state_dict:
            self.load_state_dict(state_dict, strict=True)
        else:
            incompat = self.load_state_dict(state_dict, strict=False)
            non_ord_missing = [k for k in incompat.missing_keys if not k.startswith('head_ordinal.')]
            if non_ord_missing or incompat.unexpected_keys:
                raise RuntimeError(
                    f"Checkpoint mismatch in {checkpoint_path}: "
                    f"missing={non_ord_missing}, unexpected={incompat.unexpected_keys}"
                )
        self.is_trained_checkpoint = True

    def forward(
        self,
        body_roi: torch.Tensor,
        arch_roi: torch.Tensor,
        axial_roi: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass extracting anatomical features and concept logits.

        Parameters
        ----------
        body_roi : torch.Tensor
            Batch of Body & Canal 2.5D ROIs of shape (B, 5, 128, 128).
        arch_roi : torch.Tensor
            Batch of Posterior Arch 2.5D ROIs of shape (B, 5, 128, 128).
        axial_roi : torch.Tensor, optional
            Batch of Wide-Axial 2.5D ROIs of shape (B, 5, 128, 128) when use_wide_axial=True.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing feature vectors and raw logits.
        """
        f_body = self.body_encoder(body_roi)
        f_arch = self.arch_encoder(arch_roi)
        f_joint = torch.cat([f_body, f_arch], dim=-1)

        logits_pw = self.head_pw(f_body)
        logits_ep2 = self.head_ep2(f_body)
        logits_fracture = self.head_fracture(f_body)
        if self.tb_arch_only:
            logits_tb = self.head_tb(self.tb_arch_dropout(f_arch))
        else:
            f_tb_joint = torch.cat([self.tb_body_dropout(f_body), f_arch], dim=-1)
            logits_tb = self.head_tb(f_tb_joint)
        logits_trans = self.head_trans(f_joint)
        logits_ordinal = self.head_ordinal(f_joint)

        out = {
            'logits_pw': logits_pw,
            'logits_ep2': logits_ep2,
            'logits_fracture': logits_fracture,
            'logits_tb': logits_tb,
            'logits_trans': logits_trans,
            'logits_ordinal': logits_ordinal,
            'f_body': f_body,
            'f_arch': f_arch,
        }
        if self.use_wide_axial:
            ax_in = torch.zeros_like(body_roi) if axial_roi is None else axial_roi
            f_axial = self.axial_encoder(ax_in)
            out['f_axial'] = f_axial
            out['logits_split'] = self.head_split(torch.cat([f_body, f_axial], dim=-1))
            out['logits_process'] = self.head_process(torch.cat([f_arch, f_axial], dim=-1))
        return out

    @torch.no_grad()
    def predict_concept_probabilities(
        self,
        body_roi: torch.Tensor | np.ndarray,
        arch_roi: torch.Tensor | np.ndarray,
        axial_roi: torch.Tensor | np.ndarray | None = None,
    ) -> list[dict[str, float]] | dict[str, float]:
        """Predict calibrated anatomical concept probabilities clipped to [0.01, 0.99].

        Accepts either torch Tensors or numpy arrays of shape (5, 128, 128) or (B, 5, 128, 128).
        """
        self.eval()

        was_single = False
        if isinstance(body_roi, np.ndarray):
            b_t = torch.from_numpy(body_roi.astype(np.float32))
        else:
            b_t = body_roi.float()

        if isinstance(arch_roi, np.ndarray):
            a_t = torch.from_numpy(arch_roi.astype(np.float32))
        else:
            a_t = arch_roi.float()

        if b_t.ndim == 3:
            b_t = b_t.unsqueeze(0)
            a_t = a_t.unsqueeze(0)
            was_single = True

        device = next(self.parameters()).device
        b_t = b_t.to(device)
        a_t = a_t.to(device)

        ax_t: torch.Tensor | None = None
        if axial_roi is not None:
            if isinstance(axial_roi, np.ndarray):
                ax_t = torch.from_numpy(axial_roi.astype(np.float32))
            else:
                ax_t = axial_roi.float()
            if ax_t.ndim == 3:
                ax_t = ax_t.unsqueeze(0)
            ax_t = ax_t.to(device)

        out = self.forward(b_t, a_t, axial_roi=ax_t) if self.use_wide_axial else self.forward(b_t, a_t)

        p_pw = torch.clamp(torch.sigmoid(out['logits_pw']).squeeze(-1), 0.01, 0.99).cpu().numpy()
        p_ep2 = torch.clamp(torch.sigmoid(out['logits_ep2']).squeeze(-1), 0.01, 0.99).cpu().numpy()
        p_frac = torch.clamp(torch.sigmoid(out['logits_fracture']).squeeze(-1), 0.01, 0.99).cpu().numpy()
        p_tb = torch.clamp(torch.sigmoid(out['logits_tb']).squeeze(-1), 0.01, 0.99).cpu().numpy()
        p_trans = torch.clamp(torch.sigmoid(out['logits_trans']).squeeze(-1), 0.01, 0.99).cpu().numpy()

        # Handle batch or single
        b_size = b_t.shape[0]
        p_pw = np.atleast_1d(p_pw)
        p_ep2 = np.atleast_1d(p_ep2)
        p_frac = np.atleast_1d(p_frac)
        p_tb = np.atleast_1d(p_tb)
        p_trans = np.atleast_1d(p_trans)

        if self.use_wide_axial and 'logits_split' in out and 'logits_process' in out:
            p_split_arr = np.atleast_1d(
                torch.clamp(torch.sigmoid(out['logits_split']).squeeze(-1), 0.01, 0.99).cpu().numpy()
            )
            p_proc_arr = np.atleast_1d(
                torch.clamp(torch.sigmoid(out['logits_process']).squeeze(-1), 0.01, 0.99).cpu().numpy()
            )
        else:
            p_split_arr = np.zeros(b_size, dtype=np.float32)
            p_proc_arr = np.zeros(b_size, dtype=np.float32)

        results = []
        for i in range(b_size):
            tb_val = float(round(float(p_tb[i]), 4))
            results.append({
                'p_pw': float(round(float(p_pw[i]), 4)),
                'p_ep2': float(round(float(p_ep2[i]), 4)),
                'p_post_tb': tb_val,
                'p_ant_tb': 0.01,  # Anterior tension band evaluated geometrically / secondary
                'p_trans': float(round(float(p_trans[i]), 4)),
                'p_fracture': float(round(float(p_frac[i]), 4)),
                'p_split': float(round(float(p_split_arr[i]), 4)),
                'p_process': float(round(float(p_proc_arr[i]), 4)),
            })

        if was_single:
            return results[0]
        return results


class AsymmetricEMDSquaredLoss(nn.Module):
    """Asymmetric Squared Earth Mover's Distance loss for ordinal AO Spine severity.

    Penalizes under-triage (predicting milder class than true severity) by
    `under_triage_alpha` relative to over-triage. Ignores targets outside [0, K-1] (e.g. -1).
    Supports optional `normal_weight` down-weighting for class 0 ('Normal').
    """

    def __init__(self, under_triage_alpha: float = 1.5, normal_weight: float = 1.0):
        super().__init__()
        self.under_triage_alpha = float(under_triage_alpha)
        self.normal_weight = float(normal_weight)

    def forward(self, logits_ordinal: torch.Tensor, y_ordinal: torch.Tensor) -> torch.Tensor:
        num_classes = logits_ordinal.shape[-1]
        y_ord = y_ordinal.view(-1)
        valid = (y_ord >= 0) & (y_ord < num_classes)
        if not bool(valid.any()):
            return logits_ordinal.sum() * 0.0

        y_valid = y_ord[valid].long()
        p = F.softmax(logits_ordinal[valid], dim=-1)
        cdf_pred = torch.cumsum(p, dim=-1)
        cdf_true = torch.cumsum(
            F.one_hot(y_valid, num_classes=num_classes).float(),
            dim=-1,
        )
        diff = cdf_pred - cdf_true
        w_dir = torch.where(diff > 0, self.under_triage_alpha, 1.0)
        sample_losses = (w_dir * (diff ** 2)).sum(dim=-1)
        if self.normal_weight != 1.0:
            w_sample = torch.where(y_valid == 0, self.normal_weight, 1.0)
            return (w_sample * sample_losses).sum() / w_sample.sum().clamp_min(1e-6)
        return sample_losses.mean()


class MaskedMultiConceptLoss(nn.Module):
    """Multi-task binary loss masked by anatomical concept supervision validity.

    Supervises:
    - [p_pw, p_ep2, p_tb, p_trans] using concept_mask [m_pw, m_ep2, m_tb, m_trans]
    - Optional is_fractured supervision for head_fracture.
    - Optional auxiliary ordinal severity supervision via AsymmetricEMDSquaredLoss.

    Elements where concept_mask == 0 produce 0 loss and receive no gradient backpropagation.
    Supports optional positive class weighting for class imbalance.
    """

    def __init__(
        self,
        fracture_weight: float = 0.5,
        pos_weight_concepts: torch.Tensor | None = None,
        pos_weight_frac: float | torch.Tensor | None = None,
        hard_negative_weight: float = 1.0,
        normal_concept_weight: float = 1.0,
        ordinal_weight: float = 0.0,
        ordinal_under_triage_alpha: float = 1.5,
    ):
        super().__init__()
        self.fracture_weight = fracture_weight
        self.hard_negative_weight = float(hard_negative_weight)
        self.normal_concept_weight = float(normal_concept_weight)
        self.ordinal_weight = float(ordinal_weight)
        self.ordinal_under_triage_alpha = float(ordinal_under_triage_alpha)
        self.ordinal_loss_fn = AsymmetricEMDSquaredLoss(
            under_triage_alpha=self.ordinal_under_triage_alpha,
            normal_weight=self.normal_concept_weight,
        )
        if pos_weight_concepts is not None:
            self.register_buffer('pos_weight_concepts', pos_weight_concepts.clone().detach().float())
        else:
            self.pos_weight_concepts = None

        if pos_weight_frac is not None:
            if isinstance(pos_weight_frac, (int, float)):
                t_pw = torch.tensor([float(pos_weight_frac)], dtype=torch.float32)
            else:
                t_pw = pos_weight_frac.clone().detach().float()
            self.register_buffer('pos_weight_frac', t_pw)
        else:
            self.pos_weight_frac = None

    def forward(
        self,
        logits_dict: dict[str, torch.Tensor],
        y_concepts: torch.Tensor,
        concept_mask: torch.Tensor,
        is_fractured: torch.Tensor | None = None,
        y_ordinal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked multi-concept cross entropy.

        Parameters
        ----------
        logits_dict : dict
            Model outputs containing 'logits_pw', 'logits_ep2', 'logits_tb', 'logits_trans', 'logits_fracture'.
        y_concepts : torch.Tensor
            Binary targets of shape (B, 4) corresponding to [pw, ep2, tb, trans].
        concept_mask : torch.Tensor
            Binary validity mask of shape (B, 4).
        is_fractured : torch.Tensor, optional
            Binary target of shape (B,) or (B, 1) indicating fracture presence.

        Returns
        -------
        torch.Tensor
            Scalar loss tensor.
        """
        # Stack logits: (B, 4)
        logits_stack = torch.cat([
            logits_dict['logits_pw'],
            logits_dict['logits_ep2'],
            logits_dict['logits_tb'],
            logits_dict['logits_trans'],
        ], dim=-1)

        y_float = y_concepts.float()
        mask_float = concept_mask.float()

        # BCE with logits: (B, 4)
        pw_c = self.pos_weight_concepts.to(logits_stack.device) if self.pos_weight_concepts is not None else None
        bce = F.binary_cross_entropy_with_logits(logits_stack, y_float, pos_weight=pw_c, reduction='none')

        if is_fractured is not None and (self.hard_negative_weight != 1.0 or self.normal_concept_weight != 1.0):
            frac_col = is_fractured.float().view(-1, 1)
            is_normal = frac_col < 0.5
            is_hard_neg = (~is_normal) & (y_float < 0.5)
            w_elem = torch.ones_like(y_float)
            w_elem = torch.where(is_normal.expand_as(y_float), self.normal_concept_weight, w_elem)
            w_elem = torch.where(is_hard_neg, self.hard_negative_weight, w_elem)
            eff_mask = mask_float * w_elem
        else:
            eff_mask = mask_float

        eff_sum = eff_mask.sum()
        if eff_sum > 0:
            loss_concepts = (bce * eff_mask).sum() / eff_sum.clamp_min(1e-6)
        else:
            loss_concepts = torch.tensor(0.0, device=logits_stack.device, requires_grad=True)

        total_loss = loss_concepts
        if is_fractured is not None:
            frac_target = is_fractured.float()
            if frac_target.ndim == 1:
                frac_target = frac_target.unsqueeze(-1)
            pw_f = self.pos_weight_frac.to(logits_stack.device) if self.pos_weight_frac is not None else None
            loss_frac = F.binary_cross_entropy_with_logits(
                logits_dict['logits_fracture'],
                frac_target,
                pos_weight=pw_f,
            )
            total_loss = total_loss + self.fracture_weight * loss_frac

        if self.ordinal_weight > 0.0 and y_ordinal is not None and 'logits_ordinal' in logits_dict:
            loss_ord = self.ordinal_loss_fn(logits_dict['logits_ordinal'], y_ordinal.to(logits_stack.device))
            total_loss = total_loss + self.ordinal_weight * loss_ord

        return total_loss


class BatchedCPUInferenceEngine:
    """High-throughput inference engine optimized for batched spine CT scans on CPU."""

    def __init__(self, model: DualStreamAOSpineNet | None = None):
        if model is None:
            model = DualStreamAOSpineNet()
        self.model = model
        self.model.eval()

    @property
    def use_wide_axial(self) -> bool:
        return bool(getattr(self.model, 'use_wide_axial', False))

    def predict_batch(
        self,
        body_rois: Sequence[np.ndarray] | np.ndarray,
        arch_rois: Sequence[np.ndarray] | np.ndarray,
        axial_rois: Sequence[np.ndarray] | np.ndarray | None = None,
    ) -> tuple[list[dict[str, float]], float]:
        """Run batched inference across all vertebrae in session (e.g. B=8 for T10-L5).

        Returns
        -------
        list of dict, float
            List of concept probability dicts and execution latency in seconds.
        """
        t0 = time.perf_counter()

        if isinstance(body_rois, (list, tuple)):
            body_batch = np.stack(body_rois, axis=0)
        else:
            body_batch = body_rois

        if isinstance(arch_rois, (list, tuple)):
            arch_batch = np.stack(arch_rois, axis=0)
        else:
            arch_batch = arch_rois

        axial_batch = None
        if axial_rois is not None:
            axial_batch = np.stack(axial_rois, axis=0) if isinstance(axial_rois, (list, tuple)) else axial_rois

        probs = self.model.predict_concept_probabilities(body_batch, arch_batch, axial_roi=axial_batch)
        if isinstance(probs, dict):
            probs = [probs]

        latency = time.perf_counter() - t0
        return probs, latency


class EnsembleCPUInferenceEngine:
    """5-Fold Ensemble inference engine averaging concept probabilities across models."""

    def __init__(self, models: Sequence[DualStreamAOSpineNet]) -> None:
        model_list = list(models)
        if not model_list:
            raise ValueError("EnsembleCPUInferenceEngine requires at least one model.")
        for m in model_list:
            m.eval()
        self.models = model_list
        self.is_ensemble = True
        self.num_models = len(model_list)
        self._engines = [BatchedCPUInferenceEngine(m) for m in model_list]

    @property
    def use_wide_axial(self) -> bool:
        return any(bool(getattr(m, 'use_wide_axial', False)) for m in self.models)

    def predict_batch(
        self,
        body_rois: Sequence[np.ndarray] | np.ndarray,
        arch_rois: Sequence[np.ndarray] | np.ndarray,
        axial_rois: Sequence[np.ndarray] | np.ndarray | None = None,
    ) -> tuple[list[dict[str, float]], float]:
        """Run batched ensemble inference and return mean clipped probabilities."""
        if len(body_rois) == 0:
            return [], 0.0

        t0 = time.perf_counter()
        all_member_probs: list[list[dict[str, float]]] = []
        for eng in self._engines:
            m_probs, _ = eng.predict_batch(body_rois, arch_rois, axial_rois=axial_rois)
            all_member_probs.append(m_probs)

        n_items = len(all_member_probs[0])
        has_axial = self.use_wide_axial
        averaged_probs: list[dict[str, float]] = []
        for idx in range(n_items):
            item_probs: dict[str, float] = {}
            for key in CONCEPT_NAMES:
                mean_val = sum(m_probs[idx][key] for m_probs in all_member_probs) / self.num_models
                item_probs[key] = round(float(np.clip(mean_val, 0.01, 0.99)), 4)
            if has_axial:
                for key in ('p_split', 'p_process'):
                    mean_val = sum(float(m_probs[idx].get(key, 0.0)) for m_probs in all_member_probs) / self.num_models
                    item_probs[key] = round(float(np.clip(mean_val, 0.01, 0.99)), 4)
            else:
                item_probs['p_split'] = 0.0
                item_probs['p_process'] = 0.0
            averaged_probs.append(item_probs)

        total_latency_sec = time.perf_counter() - t0
        return averaged_probs, total_latency_sec


class _ONNXExportWrapper(nn.Module):
    """Wrapper that exposes only the 5 concept logits as a clean tuple for ONNX export."""

    def __init__(self, model: DualStreamAOSpineNet):
        super().__init__()
        self.model = model

    def forward(
        self,
        body_roi: torch.Tensor,
        arch_roi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(body_roi, arch_roi)
        return (
            out['logits_pw'],
            out['logits_ep2'],
            out['logits_fracture'],
            out['logits_tb'],
            out['logits_trans'],
        )


def export_to_onnx(
    model: DualStreamAOSpineNet,
    onnx_path: str | Path,
    batch_size: int = 8,
) -> Path:
    """Export DualStreamAOSpineNet to ONNX format with dynamic batch dimensions.

    Parameters
    ----------
    model : DualStreamAOSpineNet
        Trained or initialized PyTorch model.
    onnx_path : str or Path
        Target filepath for .onnx file.
    batch_size : int
        Sample batch size for tracing.

    Returns
    -------
    Path
        Path to exported ONNX model.
    """
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = _ONNXExportWrapper(model)
    wrapper.eval()
    dummy_body = torch.randn(batch_size, 5, 128, 128, dtype=torch.float32)
    dummy_arch = torch.randn(batch_size, 5, 128, 128, dtype=torch.float32)

    input_names = ['body_roi', 'arch_roi']
    output_names = ['logits_pw', 'logits_ep2', 'logits_fracture', 'logits_tb', 'logits_trans']

    dynamic_axes = {
        'body_roi': {0: 'batch_size'},
        'arch_roi': {0: 'batch_size'},
        'logits_pw': {0: 'batch_size'},
        'logits_ep2': {0: 'batch_size'},
        'logits_fracture': {0: 'batch_size'},
        'logits_tb': {0: 'batch_size'},
        'logits_trans': {0: 'batch_size'},
    }

    torch.onnx.export(
        wrapper,
        (dummy_body, dummy_arch),
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=14,
        dynamo=False,
    )
    return out_path
