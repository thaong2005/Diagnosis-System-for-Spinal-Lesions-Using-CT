# Quy tắc nghiệp vụ, công thức tính và ví dụ số

Tài liệu tách từ `AGENTS.md`. Đọc tài liệu này trước khi sửa ngưỡng cơ sinh học, chốt bảo vệ (Biomechanical Guards), công thức hợp nhất 3 trụ cột, hiệu chỉnh xác suất hoặc xếp hạng đốt sống trong `spinal_ct/`.

Mọi số liệu và công thức trong tài liệu được trích xuất từ mã nguồn nhánh `main` tại commit `c705c4a`.

## 1. Phân vùng giải phẫu `C1–S1`

Toàn bộ ngưỡng theo tầng và vùng giải phẫu tập trung tại hàm `get_region_biomech_config(level)` trong `spinal_ct/localization.py`. Không sao chép hoặc hardcode ngưỡng riêng ở module khác.

| Vùng giải phẫu | Tầng | `ai_mode` | `trans_thresh_mm` | `disc_angle_thresh_deg` / `disc_opening_thresh` | `pw_thresh` / `pw_floor` / `pw_intact_max` / `canal_depth` (mm) | Ngưỡng FOV tối thiểu (`area` mm² / `height` mm) |
|---|---|---|---:|---:|---:|---:|
| Cổ trên (`upper_cervical`) | `C1, C2` | `anatomical_reference` | `3.8` | `20.0° / 1.9` | `1.5 / 2.2 / 0.8 / 12.0` | `60.0 / 4.0` |
| Cổ dưới (`subaxial_cervical`) | `C3–C7` | `regional_2pillar` | `3.8` | `20.0° / 1.9` | `1.5 / 2.2 / 0.8 / 12.0` | `110.0 / 6.0` |
| Ngực trên–giữa (`upper_mid_thoracic`) | `T1–T9` | `regional_2pillar` | `3.8` | `15.0° / 1.7` | `1.8 / 2.5 / 0.9 / 13.0` | `180.0 / 7.5` |
| Bản lề ngực–thắt lưng (`thoracolumbar`) | `T10–L1` | `full_3pillar` | `3.8` | `15.0° / 1.6` | `2.0 / 2.8 / 1.0 / 15.0` | `200.0 / 8.0` |
| Thắt lưng trên–giữa (`thoracolumbar`) | `L2` | `full_3pillar` | `3.8` | `23.0° / 2.0` | `2.0 / 2.8 / 1.0 / 15.0` | `200.0 / 8.0` |
| Thắt lưng giữa (`thoracolumbar`) | `L3` | `full_3pillar` | `4.5` | `23.0° / 2.0` | `2.0 / 2.8 / 1.0 / 15.0` | `200.0 / 8.0` |
| Thắt lưng dưới (`thoracolumbar`) | `L4, L5` | `full_3pillar` | `5.5` | `23.0° / 2.0` | `2.0 / 2.8 / 1.0 / 15.0` | `200.0 / 8.0` |
| Xương cùng (`sacral`) | `S1` | `anatomical_reference` | `3.8` | `23.0° / 2.0` | `2.0 / 2.8 / 1.0 / 15.0` | `200.0 / 8.0` |

Ghi chú vận hành theo `ai_mode`:
- `anatomical_reference` (`C1, C2, S1`): chỉ dùng làm mốc giải phẫu tham chiếu, không phân loại AO Spine (`localization_score = 0.0`, `lesion_severity_score = 0.0`).
- `regional_2pillar` (`C3–T9`): chỉ dùng Luật hình thái + Prototype Bank khớp tầng, tắt CNN 2.5D (`alpha = 0.0`) để chống ngoại suy sai miền (OOD). Riêng `T5–T9` bật cờ `mid_thoracic_border_guard = True`.
- `full_3pillar` (`T10–L5`): dùng đủ 3 trụ cột (Luật hình thái + Prototype Bank + 5-Fold `DualStreamAOSpineNet`).

## 2. Công thức Trụ cột 1: Xác suất thuộc tính mờ (`spinal_ct/aospine_rules.py`)

Hàm `fuzzy_sigmoid(x, threshold, temperature, invert)` ánh xạ phép đo vật lý về xác suất trong đoạn `[0.01, 0.99]`:

```text
diff = (x - threshold) / temperature     (đảo dấu nếu invert = True)
p = clip(1 / (1 + exp(-clip(diff, -50, 50))), 0.01, 0.99)
```

Sáu thuộc tính giải phẫu và `p_split` tính trong `compute_anatomical_rule_probabilities(metrics)`:

| Thuộc tính | Ý nghĩa lâm sàng | Công thức / ngưỡng chính |
|---|---|---|
| `p_trans` | Trượt hoặc di lệch thân đốt (loại `C`) | `fuzzy_sigmoid(translation_mm, trans_thresh_mm, 0.8)`; ép `<= 0.05` nếu thân đốt nguyên vẹn và `translation_mm < trans_thresh_mm + 1.0` |
| `p_ant_tb` | Đứt dải căng trước / ưỡn quá mức (loại `B3`) | `0.01` nếu góc đĩa `< disc_angle_thresh_deg` hoặc tỷ số mở `< disc_opening_thresh`; ngược lại là trung bình nhân `sqrt(p_angle * p_open)` |
| `p_post_tb` | Đứt dải căng sau / phức hợp dây chằng sau PLC (loại `B2`) | `fuzzy_sigmoid(isp_ratio, 1.45, 0.08)` (`isp_ratio` là tỷ số giãn khoảng liên gai sau) |
| `p_pw` | Mảnh vỡ tường sau lồi vào ống sống (loại `A3/A4`) | `0.01` nếu thân đốt nguyên vẹn; ngược lại `fuzzy_sigmoid(delta_posterior_mm, pw_thresh_mm, 0.5)`; ép `<= 0.15` nếu `rel_coll >= 0.88`, `min(Ha/Hp, Hm/Hp) >= 0.82`, biến dạng mâm `< 2.0 mm` |
| `p_ep2` | Vỡ cả 2 mâm đốt / xẹp đối xứng (`A4` so với `A3/A1`) | Kết hợp `p_collapse = fuzzy_sigmoid(rel_coll, 0.78, 0.06, invert=True)` và trung bình nhân `sqrt(p_up * p_lo)` của hai mâm đốt |
| `p_split` | Đường nứt chẻ dọc thân đốt (loại `A2`) | Lấy `p_split` truyền vào hoặc `fuzzy_sigmoid(coronal_split_mm, 2.5, 0.5)` khi `coronal_split_mm > 2.0 mm`; mặc định `0.0` |
| `p_fracture` | Có gãy nén thân đốt | `max(p_genant, p_rel_frac, p_pw, p_split, p_ep_max)`; ép `>= 0.95` khi `Ha/Hp <= 0.80` hoặc `Hm/Hp <= 0.80` kèm `rel_coll >= 0.70` |

Tiêu chí nhận diện gãy lún chêm cổ điển `is_classic_wedge_fracture(metrics, s_ep2)` bảo vệ lớp `A1` khỏi báo động giả `A3/A4` hoặc `B2`: đòi hỏi đồng thời `ha_hp < 0.82`, `ha_hp <= hm_hp + 0.05`, `rel_coll >= 0.78`, `s_ep2 < 0.40`, `delta_pw < 1.5 mm`, `trans_mm < 1.5 mm`, `disc_deg < 15.0°`, và `lo_def < 1.5 mm`.

## 3. Công thức Hợp nhất thích nghi và 9 Biomechanical Guards (`spinal_ct/aospine_fusion.py`)

### 3.1. Trọng số động `alpha_k` theo chất lượng mask `q_seg`

Hàm `compute_adaptive_fusion_weights(q_seg, morph_metrics, dl_model_trained)`:
- Nếu `dl_model_trained = False` hoặc tầng thuộc `regional_2pillar`: `alpha_k = 0.0` (chỉ dùng luật và Prototype Bank).
- Nếu `q_seg >= 0.75`: `alpha_k = 0.35` (ưu tiên hình học chính xác).
- Nếu `q_seg <= 0.40`: `alpha_k = 0.80` (ưu tiên CNN khi mask vỡ nặng).
- Nếu `0.40 < q_seg < 0.75`: nội suy tuyến tính `0.80 - ((q_seg - 0.40) / 0.35) * 0.45`, kẹp vào `[0.15, 0.85]`.

Xác suất hợp nhất ban đầu cho từng thuộc tính `k`:

```text
S_k = alpha_k * P_DL(k) + (1 - alpha_k) * P_Rule(k)
```

Riêng `p_ant_tb` (lớp `B3`), nếu `P_DL(ant_tb) <= 0.02` và `P_Rule(ant_tb) > 0.10` thì giữ `S_ant_tb = P_Rule(ant_tb)` để không triệt tiêu dấu hiệu ưỡn quá mức.

### 3.2. Danh sách 9 nhóm Biomechanical Guards

| STT | Tên Guard | Điều kiện kích hoạt chính | Tác động lên `S_k` |
|---:|---|---|---|
| 1 | `Intact Wall Guard` / `Visual Burst Support` | `q_seg >= 0.70`, `delta_pw < pw_intact_max_mm`, `P_Rule(pw) < 0.15` (trừ `severe_visual_burst`) | Ép `S_pw <= 0.35` (hoặc `<= 0.05` nếu `is_classic_wedge_fracture`). Ngược lại, nếu `severe_visual_burst`, nâng `S_pw >= 0.55`, `S_frac >= 0.65` |
| 2 | `Bone Fragment Floor Guard` | `delta_pw >= pw_floor_mm` và không thuộc `is_normal_consensus` | Nâng `S_pw >= 0.65`, `S_frac >= 0.70` |
| 3 | `Distraction Floor` / `Burst vs B2 Consensus` / `Thoracic Spinous Obliquity` | So sánh `isp_ratio`, `is_proto_b2`, `is_true_dl_distraction` và trạng thái thân đốt | Xác nhận `B2` nâng `S_post_tb >= 0.65`, `S_frac >= 0.65`; thân đốt vỡ rõ nhưng thiếu đồng thuận `B2` ép `S_post_tb <= 0.25`; vùng `C3–T9` chưa xác nhận ép `S_post_tb <= 0.35` |
| 4 | `Translation Floor Guard` (tỷ lệ) / `Lower Lumbar Slip` / `Burst Collapse` | `trans_mm >= effective_trans_thresh` (`L4–L5` nguyên vẹn nâng ngưỡng lên `7.5 mm`; `is_burst_collapse` kèm bằng chứng burst cộng `+1.5 mm`) | `trans_floor = min(0.90, 0.65 + 0.08 * (trans_mm - effective_trans_thresh))`; nâng `S_trans >= trans_floor`, `S_frac >= trans_floor`. Nếu dưới ngưỡng ở nhánh slip/burst collapse thì ép `S_trans <= 0.45` |
| 5 | `Anterior Tension Band Floor` / `Burst Kyphosis B3 Suppression` | Gãy burst/xẹp nặng (trừ `disc_deg >= 25.0°` và `delta_pw < 2.0 mm`) hoặc mở góc đĩa trước vượt ngưỡng | Gãy burst nặng ép `S_ant_tb <= 0.25`; mở góc trước rõ nâng `S_ant_tb >= 0.65` |
| 6 | `Intact Tension Band Guard` | `q_seg >= 0.75`, `isp_ratio < 1.12`, `P_Rule(post_tb) < 0.15`, không có `is_proto_b2` | Ép `S_post_tb <= 0.35` |
| 7 | `Normal Consensus` / `Prototype Anomaly Gating` | Đồng thuận đa phương thức bình thường (`is_multimodal_normal` hoặc `is_regional_normal`) hoặc `p_anomaly < 0.35` kèm biến dạng thấp | Kẹp trần các xác suất tổn thương (`<= 0.20` đến `<= 0.35`) để chặn dương tính giả |
| 8 | `Prototype B2 Support` / `Prototype Burst Support` | `is_proto_b2` hoặc (`proto_cls` thuộc `A3/A4` / `p_burst >= 0.50` kèm `p_anomaly >= 0.50`, `delta_pw >= pw_thresh`) | `B2` nâng `S_post_tb >= 0.70`, `S_frac >= 0.65`; Burst nâng `S_pw >= 0.60`, `S_frac >= 0.65` |
| 9 | `Mid-Thoracic Regional Borderline Guard` | Tầng `T5–T9` ở chế độ `regional_2pillar` (tắt CNN), `rel_coll >= 0.82`, `0.80 <= Ha/Hp <= 1.35`, `delta_pw <= 2.3 mm`, `trans_mm < effective_trans_thresh`, `isp_ratio < 1.55` | Ép `S_pw <= 0.25`, `S_frac <= 0.35` |

## 4. Cây quyết định, hậu xử lý và hiệu chỉnh xác suất

### 4.1. Định tuyến phân cấp (`evaluate_aospine_decision_tree`)

Thứ tự ưu tiên: `C > B3 > B2 > A4/A3/A2/A1 > A0/Normal`.

- `s_c = s_trans` nếu `s_trans >= 0.50`, ngược lại `0.0`.
- `b2_blocked_by_burst = True` nếu `s_pw >= 0.50` và (`s_post_tb < 0.45` hoặc (`isp_ratio < 1.45` và `s_post_tb < 0.55`)). Khi đó `s_b2_eff = 0.0`.
- Khi `s_c >= 0.65` (thứ bậc `C > B3 > B2 > A`): phần dư cho nhóm `A` là `(1 - s_c) * (1 - s_ant_tb) * (1 - s_b2_eff)` để không pha loãng xác suất `C` bởi `B3`/`B2`.
- Chống thiên lệch chia nhánh (Probability Splitting Bias): nếu `argmax` rơi vào `A1`/`A2` nhưng `P(A3) + P(A4) > P(A1) + P(A2)`, định tuyến sang `A4` (nếu `P(A4) >= P(A3)`) hoặc `A3`, với `confidence = P(A3) + P(A4)`.
- Luật `B2` kết hợp: khi `B2` đủ ngưỡng ưu tiên (`not b2_blocked_by_burst`, `s_trans < 0.50`, `s_frac >= 0.40`, và `s_post_tb >= 0.68` hoặc `(s_post_tb >= 0.65 và isp_ratio >= 1.45)`), đặt nhãn chính `B2` và xuất `secondary_subtype` (`A4`, `A3`, `A2` hoặc `A1`).
- Cờ cảnh báo: `M1` bật khi `isp_ratio > 1.15` và nhãn khác `B2/C/Normal`; `M2` bật khi nhãn là `B3` hoặc `modifier_m2=True`.
- Trạng thái `is_indeterminate = True` khi `q_seg < 0.40`, hoặc đồng thời `confidence < 0.45` và `p_abnormal < 0.70`.

### 4.2. Temperature Scaling (`models/confidence_calibration.json`)

Áp dụng sau `is_indeterminate`, chỉ cho các đốt dự đoán khác `Normal` và `A0`, và chỉ trên các lớp có xác suất `> 0`:

```text
logits_i = log(clip(p_i, 1e-6, 1.0)) / T
p_cal_i  = exp(logits_i - max(logits)) / sum_j exp(logits_j - max(logits))
```

Phép biến đổi bảo toàn `predicted_class`, bảo toàn các lớp có xác suất cấu trúc `0.0` (`A2` khi không có đường chẻ, `C` khi `s_trans < 0.50`), và bảo toàn tổng xác suất bằng `1.0`. Cấu hình Production hiện hành trong `models/confidence_calibration.json`: `enabled = true`, `temperature = 1.4788` (trung vị 5 fold `[1.3400, 1.4484, 1.4788, 1.4947, 1.5673]`). Khi chạy `--oof`, script tự nạp `fold_temperatures[fold_id]`.

### 4.3. Điểm định vị (`localization_score`), mức nặng (`lesion_severity_score`) và Option 4B

Trong `rank_and_classify_spine()`:
- `lesion_severity_score` dùng trọng số `SEVERITY_WEIGHTS` (`C=1.00, B3=0.90, B2=0.85, A4=0.70, A3=0.55, A2=0.45, A1=0.35, A0=0.15, Normal=0.02`) cộng thưởng mảnh vỡ lồi ống sống (`<= 0.15`), thưởng xẹp lún (`<= 0.25`) và thưởng `p_anomaly` (`<= 0.20`).
- `localization_score = clip(0.35 * visual_ev + 0.30 * body_deform_ev + 0.15 * pw_ev + 0.10 * disloc_ev + ao_prior * p_abnormal * (0.50 + 0.50 * conf), 0.0, 1.0)`.
- Sau đó, Option 4B (`spinal_ct/sequence_context.py`, `SpineSequenceContextRefiner`, Bi-GRU residual 1 tầng, đầu vào 34 chiều trên chuỗi `C3–L5`, `enable_sequence_context = True`) chỉ điều chỉnh `localization_score` để giảm đỉnh giả vùng `C3–T9`, giữ nguyên `100%` `predicted_class` và `class_probabilities`. Khi cả cột sống không có đốt ứng viên tổn thương, fast-path bỏ qua Bi-GRU (`latency_ms = 0.0`).

## 5. Hai ví dụ số đã kiểm chứng bằng mã nguồn

Cả hai ví dụ được kiểm chứng trực tiếp bằng `fuse_vertebra_concept_probabilities()` và `evaluate_aospine_decision_tree()` trong repository (không truyền `prototype_result`).

### Ví dụ 1: Đốt `L1` gãy vỡ nhiều mảnh hoàn toàn (`A4`, chế độ `full_3pillar`)

Đầu vào hình thái: `q_seg = 0.80`, `Ha/Hp = 0.65`, `Hm/Hp = 0.68`, `rel_coll = 0.66`, `upper_endplate_deformity_mm = 2.8`, `lower_endplate_deformity_mm = 2.6`, `delta_posterior_mm = 3.2 mm`, `isp_ratio = 1.05`, `translation_mm = 1.2 mm`, `anterior_disc_angle_deg = 6.0°`, `disc_opening_ratio = 1.1`.
Xác suất CNN giả định: `p_pw = 0.80`, `p_ep2 = 0.72`, `p_post_tb = 0.15`, `p_ant_tb = 0.02`, `p_trans = 0.10`, `p_fracture = 0.90`.

1. Trọng số thích nghi: vì `q_seg = 0.80 >= 0.75`, nên `alpha = 0.35`, `1 - alpha = 0.65`.
2. Xác suất luật thô (`P_Rule`): `p_trans = 0.0373`, `p_ant_tb = 0.01`, `p_post_tb = 0.01`, `p_pw = 0.9168`, `p_ep2 = 0.8808`, `p_fracture = 0.9734`.
3. Hợp nhất tuyến tính và áp Guard:
   - `S_pw = 0.35 * 0.80 + 0.65 * 0.9168 = 0.8759` (kích hoạt `Bone Fragment Floor Guard` vì `3.2 mm >= 2.8 mm`, giữ `0.8759 >= 0.65`).
   - `S_ep2 = 0.35 * 0.72 + 0.65 * 0.8808 = 0.8245`.
   - `S_frac = 0.35 * 0.90 + 0.65 * 0.9734 = 0.9477`.
   - `S_trans = 0.0592` (`Burst Collapse Guard` chặn `<= 0.45`); `S_ant_tb = 0.0135` (`Burst Kyphosis B3 Suppression` chặn `<= 0.25`); `S_post_tb = 0.0590`.
4. Kết quả trước Temperature Scaling (`T = 1.0`): **`A4`**, `confidence = 0.6750` (`A4: 0.6750`, `A3: 0.1437`, `A1: 0.1160`, `Normal: 0.0492`, `B3: 0.0135`, `A0: 0.0026`, `B2/A2/C: 0.0`).
5. Sau Temperature Scaling (`T = 1.4788`): giữ nguyên **`A4`**, `confidence = 0.5210` (`A4: 0.5210`, `A3: 0.1830`, `A1: 0.1583`, `Normal: 0.0887`, `B3: 0.0370`, `A0: 0.0121`, `B2/A2/C: 0.0`).

### Ví dụ 2: Đốt `T12` gãy trật (`C`, sàn trượt tỷ lệ + thứ bậc `C > B3 > B2 > A`)

Đầu vào hình thái: `q_seg = 0.80`, `Ha/Hp = 0.72`, `Hm/Hp = 0.75`, `rel_coll = 0.76`, `upper_endplate_deformity_mm = 2.2`, `lower_endplate_deformity_mm = 1.0`, `delta_posterior_mm = 2.4 mm`, `isp_ratio = 1.10`, `translation_mm = 6.3 mm`, `anterior_disc_angle_deg = 8.0°`, `disc_opening_ratio = 1.2`.
Xác suất CNN giả định: `p_pw = 0.60`, `p_ep2 = 0.40`, `p_post_tb = 0.20`, `p_ant_tb = 0.05`, `p_trans = 0.50`, `p_fracture = 0.85`.

1. Ngưỡng trượt tại `T12`: `effective_trans_thresh = 3.8 mm`. Độ vượt ngưỡng: `excess_mm = 6.3 - 3.8 = 2.5 mm`.
2. Sàn trượt tỷ lệ (Hướng 1): `trans_floor = min(0.90, 0.65 + 0.08 * 2.5) = 0.85`.
3. Xác suất luật thô (`P_Rule`): `p_trans = 0.9579`, `p_ant_tb = 0.01`, `p_post_tb = 0.0124`, `p_pw = 0.69`, `p_ep2 = 0.25`, `p_fracture = 0.95`.
4. Hợp nhất và áp Guard (`alpha = 0.35`):
   - `S_trans` trước Guard = `0.35 * 0.50 + 0.65 * 0.9579 = 0.7976` → `Translation Floor Guard` nâng lên **`0.85`**.
   - `S_frac = 0.35 * 0.85 + 0.65 * 0.95 = 0.9150` (cao hơn `0.85`).
5. Kết quả trước Temperature Scaling (`T = 1.0`): **`C`**, `confidence = 0.8503` (`C: 0.8503`, `A3: 0.0615`, `A1: 0.0458`, `A4: 0.0267`, `Normal: 0.0115`, `B3: 0.0036`, `A0: 0.0006`, `B2/A2: 0.0`).
6. Sau Temperature Scaling (`T = 1.4788`): giữ nguyên **`C`**, `confidence = 0.6706` (`C: 0.6706`, `A3: 0.1136`, `A1: 0.0930`, `A4: 0.0646`, `Normal: 0.0365`, `B3: 0.0167`, `A0: 0.0051`, `B2/A2: 0.0`).
