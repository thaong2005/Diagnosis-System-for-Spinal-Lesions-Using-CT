"""Two-stage spine sequence context refiner (Option 4).

Stage 4A extracts intra-patient normalized and neighbor-differential features
across classifiable vertebrae (C3-L5) ordered cranio-caudally.
Stage 4B runs a lightweight residual 1-layer Bi-GRU (< 30k params, < 10 ms CPU)
to refine localization scores (mitigating C3-T9 regional_2pillar false peaks)
and intervertebral AO Spine class probabilities while preserving Normal vertebrae.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spinal_ct.localization import (
    ANATOMICAL_REFERENCE_LEVELS,
    AOSPINE_CLASSIFIABLE_LEVELS,
    LEVELS,
    SUBAXIAL_CERVICAL_LEVELS,
    UPPER_MID_THORACIC_LEVELS,
)

SEQ_CLASSES = ('Normal', 'A1', 'A3', 'A4', 'B2', 'B3', 'C')
SEQ_CLASS_TO_IDX = {c: i for i, c in enumerate(SEQ_CLASSES)}
FEATURE_DIM = 34
NUM_FOLDS = 5

THORACOLUMBAR_JUNCTION_LEVELS = ('T10', 'T11', 'T12', 'L1', 'L2')
LOWER_LUMBAR_LEVELS = ('L3', 'L4', 'L5')

_EXCLUDED_CLASSES = frozenset({
    'Ngoài vùng khảo sát (Chạm biên CT)',
    'S1 (Tham chiếu)',
    'C1 (Cổ trên · Tham chiếu)',
    'C2 (Cổ trên · Tham chiếu)',
    'Chưa đặt đủ 6 mốc',
})

_SEVERITY_WEIGHTS = {
    'C': 1.00,
    'B3': 0.90,
    'B2': 0.85,
    'A4': 0.70,
    'A3': 0.55,
    'A2': 0.45,
    'A1': 0.35,
    'A0': 0.15,
    'Normal': 0.02,
}

_SEQUENCE_CONTEXT_ENGINE: SequenceContextInferenceEngine | None = None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _is_valid_sequence_vertebra(ev: dict[str, Any]) -> bool:
    lvl = str(ev.get('level', '')).strip().upper()
    cls = str(ev.get('predicted_class', '')).strip()
    if lvl not in AOSPINE_CLASSIFIABLE_LEVELS:
        return False
    if lvl in ANATOMICAL_REFERENCE_LEVELS or ev.get('ai_mode') == 'anatomical_reference':
        return False
    if ev.get('is_fov_truncated', False) or cls in _EXCLUDED_CLASSES:
        return False
    return True


def _neighbor_avg(arr: np.ndarray, idx: int) -> float:
    nbrs = []
    if idx > 0:
        nbrs.append(float(arr[idx - 1]))
    if idx + 1 < len(arr):
        nbrs.append(float(arr[idx + 1]))
    if not nbrs:
        return float(arr[idx])
    return float(sum(nbrs) / len(nbrs))


def extract_spine_sequence_features(
    ranked_vertebrae: Sequence[dict[str, Any]],
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Extract Stage-4A cranio-caudal sequence features for classifiable vertebrae (C3-L5).

    Returns
    -------
    tuple
        (valid_indices, features[L, 34], base_loc[L], base_probs_7[L, 7])
    """
    valid_pairs: list[tuple[int, int, dict[str, Any]]] = []
    for orig_idx, ev in enumerate(ranked_vertebrae):
        if not _is_valid_sequence_vertebra(ev):
            continue
        lvl = str(ev.get('level', '')).strip().upper()
        anat_idx = LEVELS.index(lvl) if lvl in LEVELS else 999
        valid_pairs.append((anat_idx, orig_idx, ev))

    if not valid_pairs:
        return (
            [],
            np.zeros((0, FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, len(SEQ_CLASSES)), dtype=np.float32),
        )

    valid_pairs.sort(key=lambda x: x[0])
    valid_indices = [p[1] for p in valid_pairs]
    evs = [p[2] for p in valid_pairs]
    seq_len = len(evs)

    ha = np.zeros(seq_len, dtype=np.float32)
    hm = np.zeros(seq_len, dtype=np.float32)
    rc = np.zeros(seq_len, dtype=np.float32)
    dp = np.zeros(seq_len, dtype=np.float32)
    isp = np.zeros(seq_len, dtype=np.float32)
    tr = np.zeros(seq_len, dtype=np.float32)
    ang = np.zeros(seq_len, dtype=np.float32)
    q_seg = np.zeros(seq_len, dtype=np.float32)

    p_frac = np.zeros(seq_len, dtype=np.float32)
    p_pw = np.zeros(seq_len, dtype=np.float32)
    p_ep2 = np.zeros(seq_len, dtype=np.float32)
    p_ptb = np.zeros(seq_len, dtype=np.float32)
    p_atb = np.zeros(seq_len, dtype=np.float32)
    p_tr = np.zeros(seq_len, dtype=np.float32)
    p_anom = np.zeros(seq_len, dtype=np.float32)
    has_anom = np.zeros(seq_len, dtype=np.float32)
    p_anom_eff = np.zeros(seq_len, dtype=np.float32)
    base_loc = np.zeros(seq_len, dtype=np.float32)
    base_sev = np.zeros(seq_len, dtype=np.float32)
    is_full3p = np.zeros(seq_len, dtype=np.float32)

    base_probs_7 = np.zeros((seq_len, len(SEQ_CLASSES)), dtype=np.float32)

    for i, ev in enumerate(evs):
        rm = ev.get('raw_metrics') or {}
        cp = ev.get('concept_probs') or {}
        fd = ev.get('fusion_diagnostics') or {}

        ha[i] = _safe_float(rm.get('ha_hp_ratio'), 1.0)
        hm[i] = _safe_float(rm.get('hm_hp_ratio'), 1.0)
        rc[i] = _safe_float(rm.get('relative_collapse_ratio', cp.get('relative_collapse_ratio')), 1.0)
        dp[i] = _safe_float(rm.get('delta_posterior_mm', cp.get('delta_posterior_mm')), 0.0)
        isp[i] = _safe_float(rm.get('isp_ratio', cp.get('isp_ratio')), 1.0)
        tr[i] = _safe_float(rm.get('translation_mm', cp.get('translation_mm')), 0.0)
        ang[i] = _safe_float(rm.get('anterior_disc_angle_deg'), 0.0)
        q_seg[i] = _safe_float(fd.get('q_seg'), 1.0)

        p_frac[i] = _safe_float(cp.get('p_fracture'), 0.0)
        p_pw[i] = _safe_float(cp.get('p_pw'), 0.0)
        p_ep2[i] = _safe_float(cp.get('p_ep2'), 0.0)
        p_ptb[i] = _safe_float(cp.get('p_post_tb'), 0.0)
        p_atb[i] = _safe_float(cp.get('p_ant_tb'), 0.0)
        p_tr[i] = _safe_float(cp.get('p_trans'), 0.0)

        anom_raw = cp.get('p_anomaly')
        if anom_raw is None:
            anom_raw = (fd.get('prototype_result') or {}).get('p_anomaly')
        if anom_raw is not None:
            p_anom[i] = _safe_float(anom_raw, 0.0)
            has_anom[i] = 1.0
            p_anom_eff[i] = p_anom[i]
        else:
            p_anom[i] = 0.0
            has_anom[i] = 0.0
            p_anom_eff[i] = 0.5

        base_loc[i] = float(np.clip(_safe_float(ev.get('localization_score'), 0.0), 0.0, 1.0))
        base_sev[i] = float(np.clip(_safe_float(ev.get('lesion_severity_score'), 0.0), 0.0, 1.0))
        is_full3p[i] = 1.0 if str(ev.get('ai_mode', '')).strip() == 'full_3pillar' else 0.0

        c_probs = ev.get('class_probabilities') or {}
        vec = np.array([max(_safe_float(c_probs.get(c), 0.0), 1e-4) for c in SEQ_CLASSES], dtype=np.float32)
        vec_sum = float(vec.sum())
        base_probs_7[i] = vec / vec_sum if vec_sum > 0 else (1.0 / len(SEQ_CLASSES))

    loc_mean = float(base_loc.mean())
    loc_std = float(base_loc.std())
    anom_mean = float(p_anom_eff.mean())
    anom_std = float(p_anom_eff.std())

    full3p_locs = base_loc[is_full3p > 0.5]
    max_full3p_loc = float(full3p_locs.max()) if len(full3p_locs) > 0 else 0.0

    feats = np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    for i, ev in enumerate(evs):
        lvl = str(ev.get('level', '')).strip().upper()
        # 1. Normalized morphometry (8)
        feats[i, 0] = np.clip((ha[i] - 1.0) / 0.35, -3.0, 3.0)
        feats[i, 1] = np.clip((hm[i] - 1.0) / 0.35, -3.0, 3.0)
        feats[i, 2] = np.clip((rc[i] - 1.0) / 0.30, -3.0, 3.0)
        feats[i, 3] = np.clip(dp[i] / 5.0, -1.0, 3.0)
        feats[i, 4] = np.clip((isp[i] - 1.0) / 0.60, -2.0, 4.0)
        feats[i, 5] = np.clip(tr[i] / 5.0, 0.0, 3.0)
        feats[i, 6] = np.clip(ang[i] / 25.0, 0.0, 3.0)
        feats[i, 7] = np.clip(q_seg[i], 0.0, 1.0)

        # 2. Fused concept probs & base scores (10)
        feats[i, 8] = np.clip(p_frac[i], 0.0, 1.0)
        feats[i, 9] = np.clip(p_pw[i], 0.0, 1.0)
        feats[i, 10] = np.clip(p_ep2[i], 0.0, 1.0)
        feats[i, 11] = np.clip(p_ptb[i], 0.0, 1.0)
        feats[i, 12] = np.clip(p_atb[i], 0.0, 1.0)
        feats[i, 13] = np.clip(p_tr[i], 0.0, 1.0)
        feats[i, 14] = np.clip(p_anom[i], 0.0, 1.0)
        feats[i, 15] = has_anom[i]
        feats[i, 16] = base_loc[i]
        feats[i, 17] = base_sev[i]

        # 3. Neighbor differentials (i-1, i, i+1) & intra-patient normalization (11)
        nbr_rc = _neighbor_avg(rc, i)
        nbr_ha = _neighbor_avg(ha, i)
        nbr_dp = _neighbor_avg(dp, i)
        nbr_tr = _neighbor_avg(tr, i)
        nbr_isp = _neighbor_avg(isp, i)
        nbr_anom = _neighbor_avg(p_anom_eff, i)
        nbr_loc = _neighbor_avg(base_loc, i)

        feats[i, 18] = np.clip((nbr_rc - rc[i]) / 0.30, -3.0, 3.0)
        feats[i, 19] = np.clip((nbr_ha - ha[i]) / 0.35, -3.0, 3.0)
        feats[i, 20] = np.clip((dp[i] - nbr_dp) / 5.0, -3.0, 3.0)
        feats[i, 21] = np.clip((tr[i] - nbr_tr) / 5.0, -3.0, 3.0)
        feats[i, 22] = np.clip((isp[i] - nbr_isp) / 0.60, -3.0, 3.0)
        feats[i, 23] = np.clip(p_anom_eff[i] - nbr_anom, -1.0, 1.0)
        feats[i, 24] = np.clip(base_loc[i] - nbr_loc, -1.0, 1.0)
        feats[i, 25] = np.clip((base_loc[i] - loc_mean) / (loc_std + 0.05), -3.0, 3.0)
        feats[i, 26] = np.clip((p_anom_eff[i] - anom_mean) / (anom_std + 0.05), -3.0, 3.0)

        left_loc = float(base_loc[i - 1]) if i > 0 else -1.0
        right_loc = float(base_loc[i + 1]) if i + 1 < seq_len else -1.0
        feats[i, 27] = 1.0 if (base_loc[i] > 0.0 and base_loc[i] >= left_loc and base_loc[i] >= right_loc) else 0.0
        feats[i, 28] = max_full3p_loc

        # 4. Anatomical region one-hot + 3-pillar flag (5)
        feats[i, 29] = 1.0 if lvl in SUBAXIAL_CERVICAL_LEVELS else 0.0
        feats[i, 30] = 1.0 if lvl in UPPER_MID_THORACIC_LEVELS else 0.0
        feats[i, 31] = 1.0 if lvl in THORACOLUMBAR_JUNCTION_LEVELS else 0.0
        feats[i, 32] = 1.0 if lvl in LOWER_LUMBAR_LEVELS else 0.0
        feats[i, 33] = is_full3p[i]

    feats = np.nan_to_num(feats, nan=0.0, posinf=3.0, neginf=-3.0).astype(np.float32)
    return valid_indices, feats, base_loc, base_probs_7


class SpineSequenceContextRefiner(nn.Module):
    """Lightweight residual 1-layer Bi-GRU refiner (< 30k params) for spine sequences."""

    def __init__(
        self,
        in_features: int = FEATURE_DIM,
        proj_dim: int = 32,
        hidden_dim: int = 32,
        num_classes: int = len(SEQ_CLASSES),
        dropout: float = 0.25,
        init_gate_logit: float = -3.0,
        mode: str = 'loc_only',
        refine_classification: bool | None = None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.mode = str(mode or 'loc_only')
        self.refine_classification = (
            (self.mode == 'joint')
            if refine_classification is None
            else bool(refine_classification)
        )

        self.in_norm = nn.LayerNorm(self.in_features)
        self.in_proj = nn.Sequential(
            nn.Linear(self.in_features, self.proj_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim * 2)
        self.out_drop = nn.Dropout(p=dropout)

        self.head_loc = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, 32),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(32, 1),
        )
        self.head_cls = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, 32),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(32, self.num_classes),
        )

        # Near-zero residual initialization so initial behavior preserves 3-pillar baseline
        nn.init.zeros_(self.head_loc[-1].weight)
        nn.init.zeros_(self.head_loc[-1].bias)
        nn.init.zeros_(self.head_cls[-1].weight)
        nn.init.zeros_(self.head_cls[-1].bias)

        self.raw_gate_loc = nn.Parameter(torch.tensor(float(init_gate_logit)))
        self.raw_gate_cls = nn.Parameter(torch.tensor(float(init_gate_logit)))
        self.register_buffer('class_update_mask', torch.ones(self.num_classes, dtype=torch.float32))

        self.trained_patient_ids: list[str] = []
        self.is_trained_checkpoint: bool = False

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        features: torch.Tensor,
        base_loc: torch.Tensor,
        base_probs_7: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Refine localization scores and AO Spine class probabilities for a sequence.

        Accepts shapes (L, F) or (B, L, F).
        """
        was_unbatched = (features.ndim == 2)
        if was_unbatched:
            features = features.unsqueeze(0)
            base_loc = base_loc.unsqueeze(0)
            base_probs_7 = base_probs_7.unsqueeze(0)

        h = self.in_proj(self.in_norm(features))
        h, _ = self.gru(h)
        h = self.out_drop(self.out_norm(h))

        raw_delta_loc = self.head_loc(h).squeeze(-1)
        raw_delta_cls = self.head_cls(h)

        gate_loc = torch.sigmoid(self.raw_gate_loc)
        gate_cls = torch.sigmoid(self.raw_gate_cls)

        delta_loc = 2.0 * torch.tanh(raw_delta_loc)
        delta_cls = 1.5 * torch.tanh(raw_delta_cls) * self.class_update_mask.view(1, 1, -1)

        base_loc_c = torch.clamp(base_loc.float(), 0.01, 0.99)
        z_loc_base = torch.log(base_loc_c / (1.0 - base_loc_c))
        z_loc_ref = z_loc_base + gate_loc * delta_loc
        loc_ref = torch.sigmoid(z_loc_ref)

        base_p_c = torch.clamp(base_probs_7.float(), 1e-4, 1.0)
        logits_cls_base = torch.log(base_p_c)
        logits_cls_ref = logits_cls_base + gate_cls * delta_cls
        probs_cls_ref = F.softmax(logits_cls_ref, dim=-1)

        if was_unbatched:
            loc_ref = loc_ref.squeeze(0)
            z_loc_ref = z_loc_ref.squeeze(0)
            probs_cls_ref = probs_cls_ref.squeeze(0)
            logits_cls_ref = logits_cls_ref.squeeze(0)
            delta_loc = delta_loc.squeeze(0)
            delta_cls = delta_cls.squeeze(0)

        return {
            'loc_probs': loc_ref,
            'loc_logits': z_loc_ref,
            'cls_probs': probs_cls_ref,
            'cls_logits': logits_cls_ref,
            'delta_loc': delta_loc,
            'delta_cls': delta_cls,
            'gate_loc': gate_loc,
            'gate_cls': gate_cls,
        }

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        trained_patient_ids: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'model_state_dict': self.state_dict(),
            'config': {
                'in_features': self.in_features,
                'proj_dim': self.proj_dim,
                'hidden_dim': self.hidden_dim,
                'num_classes': self.num_classes,
                'mode': self.mode,
                'refine_classification': bool(self.refine_classification),
            },
            'trained_patient_ids': list(trained_patient_ids or self.trained_patient_ids),
            'metadata': metadata or {},
        }
        torch.save(payload, str(path))
        return path

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str = 'cpu',
    ) -> SpineSequenceContextRefiner:
        ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            cfg = ckpt.get('config') or {}
            mode_val = str(cfg.get('mode', 'loc_only'))
            refine_cls_val = cfg.get('refine_classification')
            if refine_cls_val is None:
                refine_cls_val = (mode_val == 'joint')
            model = cls(
                in_features=int(cfg.get('in_features', FEATURE_DIM)),
                proj_dim=int(cfg.get('proj_dim', 32)),
                hidden_dim=int(cfg.get('hidden_dim', 32)),
                num_classes=int(cfg.get('num_classes', len(SEQ_CLASSES))),
                mode=mode_val,
                refine_classification=bool(refine_cls_val),
            )
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            model.trained_patient_ids = list(ckpt.get('trained_patient_ids') or [])
        else:
            model = cls()
            model.load_state_dict(ckpt, strict=True)
        model.is_trained_checkpoint = True
        model.eval()
        return model


class SequenceContextInferenceEngine:
    """CPU inference wrapper supporting single-fold or 5-fold ensemble."""

    def __init__(self, models: Sequence[SpineSequenceContextRefiner]):
        if not models:
            raise ValueError('SequenceContextInferenceEngine requires at least one model.')
        self.models = list(models)
        for m in self.models:
            m.eval()
        self.is_ensemble = len(self.models) > 1
        self.trained_patient_ids = list(self.models[0].trained_patient_ids)
        self.mode = str(getattr(self.models[0], 'mode', 'loc_only'))
        self.refine_classification = bool(getattr(self.models[0], 'refine_classification', False))

    @torch.no_grad()
    def predict(
        self,
        features: np.ndarray,
        base_loc: np.ndarray,
        base_probs_7: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        f_t = torch.from_numpy(features.astype(np.float32))
        l_t = torch.from_numpy(base_loc.astype(np.float32))
        p_t = torch.from_numpy(base_probs_7.astype(np.float32))

        loc_sum = np.zeros_like(base_loc, dtype=np.float32)
        cls_sum = np.zeros_like(base_probs_7, dtype=np.float32)
        for m in self.models:
            out = m(f_t, l_t, p_t)
            loc_sum += out['loc_probs'].cpu().numpy()
            cls_sum += out['cls_probs'].cpu().numpy()

        n = float(len(self.models))
        loc_avg = loc_sum / n
        cls_avg = cls_sum / n
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return loc_avg, cls_avg, float(elapsed_ms)


def reset_sequence_context_engine() -> None:
    global _SEQUENCE_CONTEXT_ENGINE
    _SEQUENCE_CONTEXT_ENGINE = None


def get_sequence_context_engine(
    model_path: str | Path | None = None,
    *,
    use_ensemble: bool = True,
    models_dir: str | Path = 'models',
) -> SequenceContextInferenceEngine | None:
    """Lazy-load 5-fold ensemble or single-fold SequenceContextInferenceEngine.

    Returns None gracefully when trained checkpoint files are absent.
    """
    global _SEQUENCE_CONTEXT_ENGINE
    if model_path is None and _SEQUENCE_CONTEXT_ENGINE is not None:
        return _SEQUENCE_CONTEXT_ENGINE

    if model_path is not None:
        mp = Path(model_path)
        if not mp.is_file():
            return None
        model = SpineSequenceContextRefiner.load_from_checkpoint(mp, map_location='cpu')
        return SequenceContextInferenceEngine([model])

    base_dir = Path(models_dir)
    if use_ensemble:
        fold_paths = [base_dir / f'seq_context_fold_{k}.pt' for k in range(NUM_FOLDS)]
        if all(p.is_file() for p in fold_paths):
            loaded = [
                SpineSequenceContextRefiner.load_from_checkpoint(fp, map_location='cpu')
                for fp in fold_paths
            ]
            _SEQUENCE_CONTEXT_ENGINE = SequenceContextInferenceEngine(loaded)
            return _SEQUENCE_CONTEXT_ENGINE

    best_path = base_dir / 'seq_context_best.pt'
    if best_path.is_file():
        loaded = [SpineSequenceContextRefiner.load_from_checkpoint(best_path, map_location='cpu')]
        _SEQUENCE_CONTEXT_ENGINE = SequenceContextInferenceEngine(loaded)
        return _SEQUENCE_CONTEXT_ENGINE

    return None


def _rank_sort_key(ev: dict[str, Any]):
    cls = ev.get('predicted_class', '')
    lvl = str(ev.get('level', '')).upper()
    is_excluded = (
        cls in _EXCLUDED_CLASSES
        or lvl in ANATOMICAL_REFERENCE_LEVELS
        or ev.get('is_fov_truncated', False)
        or ev.get('is_indeterminate', False)
        or ev.get('ai_mode') == 'anatomical_reference'
    )
    lvl_idx = LEVELS.index(lvl) if lvl in LEVELS else 999
    p_abn_tie = 1.0 - float((ev.get('class_probabilities') or {}).get('Normal', 1.0))
    p_anom_tie = float((ev.get('concept_probs') or {}).get('p_anomaly', 0.0))
    return (
        1 if is_excluded else 0,
        -float(ev.get('localization_score', ev.get('lesion_severity_score', 0.0))),
        -float(ev.get('lesion_severity_score', 0.0)),
        -round(p_abn_tie, 4),
        -round(p_anom_tie, 4),
        lvl_idx,
    )


def apply_sequence_context_refinement(
    result: dict[str, Any],
    *,
    enable_sequence_context: bool = True,
    sequence_context_engine: SequenceContextInferenceEngine | None = None,
    models_dir: str | Path = 'models',
    autoload: bool = False,
    refine_classification: bool = False,
) -> dict[str, Any]:
    """Refine per-vertebra localization and AO Spine class probabilities using spine sequence context.

    Preserves the exact baseline result when `enable_sequence_context=False` or when no
    trained sequence context engine is available. Never turns a Normal vertebra into a
    fracture prediction, keeping 100% specificity on unfractured spines.
    """
    ranked = result.get('ranked_vertebrae')
    if not enable_sequence_context or not ranked:
        return result

    engine = sequence_context_engine
    if engine is None and autoload:
        engine = get_sequence_context_engine(models_dir=models_dir, use_ensemble=True)
    if engine is None:
        return result

    valid_indices, features, base_loc, base_probs_7 = extract_spine_sequence_features(ranked)
    if len(valid_indices) < 2:
        return result

    has_active_candidate = any(
        float(base_loc[seq_i]) > 0.0
        and str(ranked[rank_idx].get('predicted_class', 'Normal')) not in ('Normal', 'A0')
        and not bool(ranked[rank_idx].get('is_indeterminate', False))
        for seq_i, rank_idx in enumerate(valid_indices)
    )
    if has_active_candidate:
        loc_ref, cls_ref, elapsed_ms = engine.predict(features, base_loc, base_probs_7)
    else:
        loc_ref = base_loc.copy()
        cls_ref = base_probs_7.copy()
        elapsed_ms = 0.0

    for seq_i, rank_idx in enumerate(valid_indices):
        ev = ranked[rank_idx]
        base_cls = str(ev.get('predicted_class', 'Normal'))
        base_loc_val = float(ev.get('localization_score', 0.0))
        fd = dict(ev.get('fusion_diagnostics') or {})

        mode_tag = 'joint' if refine_classification else 'loc_only'

        # Strict Normal preservation for healthy / A0 / indeterminate vertebrae
        if base_cls in ('Normal', 'A0') or ev.get('is_indeterminate', False) or base_loc_val <= 0.0:
            ev['localization_score'] = 0.0 if base_cls in ('Normal', 'A0') else round(base_loc_val, 4)
            fd['sequence_context'] = {
                'applied': True,
                'mode': mode_tag,
                'refine_classification': bool(refine_classification),
                'preserved_normal': True,
                'base_loc': round(base_loc_val, 4),
                'refined_loc': float(ev['localization_score']),
                'base_class': base_cls,
                'refined_class': base_cls,
                'latency_ms': round(elapsed_ms, 3),
                'is_ensemble': bool(engine.is_ensemble),
            }
            ev['fusion_diagnostics'] = fd
            continue

        new_loc = float(np.clip(loc_ref[seq_i], 0.01, 1.0))
        ev['localization_score'] = round(new_loc, 4)

        if not refine_classification:
            fd['sequence_context'] = {
                'applied': True,
                'mode': 'loc_only',
                'refine_classification': False,
                'preserved_normal': False,
                'base_loc': round(base_loc_val, 4),
                'refined_loc': round(new_loc, 4),
                'base_class': base_cls,
                'refined_class': base_cls,
                'latency_ms': round(elapsed_ms, 3),
                'is_ensemble': bool(engine.is_ensemble),
            }
            ev['fusion_diagnostics'] = fd
            continue

        # Preserve fracture detection: keep Normal prob <= base Normal prob
        c_probs = dict(ev.get('class_probabilities') or {})
        base_norm_p = float(c_probs.get('Normal', 0.0))
        ref_vec = np.array(cls_ref[seq_i], dtype=np.float64)
        if ref_vec[0] > base_norm_p:
            excess = ref_vec[0] - base_norm_p
            ref_vec[0] = base_norm_p
            fx_sum = float(ref_vec[1:].sum())
            if fx_sum > 1e-8:
                ref_vec[1:] += excess * (ref_vec[1:] / fx_sum)
            else:
                ref_vec[1:] += excess / float(len(SEQ_CLASSES) - 1)
        ref_vec = ref_vec / max(float(ref_vec.sum()), 1e-8)

        for idx_c, cls_name in enumerate(SEQ_CLASSES):
            c_probs[cls_name] = round(float(ref_vec[idx_c]), 4)

        fx_candidates = {c: float(c_probs.get(c, 0.0)) for c in SEQ_CLASSES if c != 'Normal'}
        if base_cls in c_probs and base_cls not in fx_candidates and base_cls != 'Normal':
            fx_candidates[base_cls] = float(c_probs[base_cls])

        new_cls = max(fx_candidates, key=fx_candidates.get)
        new_conf = float(fx_candidates[new_cls])

        if new_cls != base_cls:
            ev['predicted_class'] = new_cls
            ev['confidence'] = round(new_conf, 4)
            if new_cls != 'B2':
                ev['secondary_subtype'] = None
            raw_m = ev.get('raw_metrics') or {}
            isp_val = _safe_float(raw_m.get('isp_ratio'), 1.0)
            m1 = bool(isp_val > 1.15 and new_cls not in ('B2', 'C', 'Normal'))
            ev['modifier_m1'] = m1
            mods = [m for m in (ev.get('modifiers') or []) if not str(m).startswith('M1:')]
            if m1:
                mods.insert(0, 'M1: Nghi ngờ tổn thương dải căng sau trên CT (ISP ratio > 1.15)')
            ev['modifiers'] = mods
            base_w = _SEVERITY_WEIGHTS.get(new_cls, 0.35)
            p_abn = 1.0 - float(c_probs.get('Normal', 0.0))
            ev['lesion_severity_score'] = round(float(np.clip(base_w * p_abn * (0.50 + 0.50 * new_conf), 0.0, 1.0)), 4)
            rationale = str(ev.get('clinical_rationale_vi', ''))
            if '(Tinh chỉnh ngữ cảnh chuỗi' not in rationale:
                ev['clinical_rationale_vi'] = (
                    f"{rationale} (Tinh chỉnh ngữ cảnh chuỗi: {base_cls} -> {new_cls}, tin cậy {new_conf:.1%})."
                ).strip()
        else:
            ev['confidence'] = round(float(c_probs.get(base_cls, ev.get('confidence', 0.5))), 4)

        ev['class_probabilities'] = c_probs
        fd['sequence_context'] = {
            'applied': True,
            'mode': 'joint',
            'refine_classification': True,
            'preserved_normal': False,
            'base_loc': round(base_loc_val, 4),
            'refined_loc': round(new_loc, 4),
            'base_class': base_cls,
            'refined_class': ev['predicted_class'],
            'latency_ms': round(elapsed_ms, 3),
            'is_ensemble': bool(engine.is_ensemble),
        }
        ev['fusion_diagnostics'] = fd

    ranked_sorted = sorted(ranked, key=_rank_sort_key)
    tot = len(ranked_sorted)
    top1 = ranked_sorted[0]
    top2_levels = [v['level'] for v in ranked_sorted[:2]]
    patient_summary = dict(
        primary_lesion_level=top1['level'],
        primary_aospine_class=top1['predicted_class'],
        confidence=top1['confidence'],
        severity_score=top1.get('lesion_severity_score', 0.0),
        localization_score=top1.get('localization_score', top1.get('lesion_severity_score', 0.0)),
        secondary_subtype=top1.get('secondary_subtype'),
        top2_levels=top2_levels,
        has_surgical_instability=bool(top1['predicted_class'] in ('C', 'B3', 'B2', 'A4')),
        modifiers=top1.get('modifiers') or [],
        is_indeterminate=bool(top1.get('is_indeterminate', False)),
        clinical_rationale_vi=str(top1.get('clinical_rationale_vi', '')),
    )

    for r_idx, v in enumerate(ranked_sorted, 1):
        v['rank'] = r_idx
        v['total_ranked'] = tot
        v['patient_summary'] = patient_summary

    result['ranked_vertebrae'] = ranked_sorted
    result['patient_summary'] = patient_summary
    result['sequence_context_latency_ms'] = round(elapsed_ms, 3)
    return result
