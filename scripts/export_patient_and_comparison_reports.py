#!/usr/bin/env python3
"""Generate per-patient AO Spine diagnostic reports and a Markdown CSV comparison report.

Produces:
1. For every patient in batch diagnosis results:
   - data/output/<slug>/patient_report.md
   - data/output/<slug>/patient_report.html
2. Comprehensive Markdown comparison report against data ngay 27.09.2026.csv:
   - docs/reports/2026-11-29-full-cohort-diagnosis-comparison-report.md (or --report-out)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_batch_diagnosis import (
    AOSPINE_6CLASSES,
    AOSPINE_GROUPS,
    DEFAULT_RAW_CATEGORIES,
    compute_binary_triage_metrics,
    compute_evaluation_metrics,
    normalize_class_name,
    normalize_level_name,
    parse_levels,
    strip_accents,
    to_group,
)


def _format_pct(val: Any) -> str:
    try:
        return f"{float(val) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def _format_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _find_patient_mpr_image(patient_dir: Path) -> Path | None:
    """Locate an existing annotated MPR preview image inside the patient output folder."""
    for candidate_name in ('comparison_mpr.png', 'mpr_preview.png'):
        cand = patient_dir / candidate_name
        if cand.is_file():
            return cand
    dvcs = patient_dir / 'dinh_vi_cot_song'
    if dvcs.is_dir():
        mprs = sorted(dvcs.glob('**/levels_mpr.png'), key=lambda p: p.stat().st_mtime, reverse=True)
        if mprs:
            return mprs[0]
    return None


def _extract_vertebra_row(v: dict[str, Any]) -> dict[str, str]:
    raw_m = v.get('raw_metrics') or {}
    c_probs = v.get('concept_probs') or {}
    fd = v.get('fusion_diagnostics') or {}
    proto = fd.get('prototype_result') or {}
    dl = fd.get('raw_p_dl') or fd.get('dl_probs') or {}
    guards = fd.get('triggered_guards') or []

    cls_name = str(v.get('predicted_class', 'Normal'))
    sec = v.get('secondary_subtype')
    cls_disp = f"{cls_name} (kèm {sec})" if sec else cls_name

    ai_mode = v.get('ai_mode') or fd.get('ai_mode')
    p_anom = proto.get('p_anomaly')
    proto_cls = proto.get('predicted_class')
    if p_anom is not None:
        proto_str = f"{float(p_anom):.2f} ({proto_cls})"
    elif ai_mode == 'anatomical_reference':
        proto_str = "Tham chiếu"
    elif ai_mode == 'regional_2pillar':
        proto_str = "Chưa khớp mẫu"
    else:
        proto_str = "Fallback"

    if dl:
        dl_str = (
            f"frac={float(dl.get('p_fracture', 0)):.2f}, "
            f"pw={float(dl.get('p_pw', 0)):.2f}, "
            f"tb={float(dl.get('p_post_tb', 0)):.2f}, "
            f"tr={float(dl.get('p_trans', 0)):.2f}"
        )
    elif ai_mode == 'regional_2pillar':
        dl_str = "2 Trụ cột (Chỉ Rules+Proto; CNN chỉ T10–L5)"
    elif ai_mode == 'anatomical_reference':
        dl_str = "Tham chiếu giải phẫu"
    else:
        dl_str = "Fallback"

    return {
        'rank': f"#{v.get('rank', '-')}",
        'level': str(v.get('level', '-')),
        'cls': cls_disp,
        'conf': _format_pct(v.get('confidence')),
        'sev': _format_num(v.get('lesion_severity_score'), 3),
        'dp': _format_num(raw_m.get('delta_posterior_mm', c_probs.get('delta_posterior_mm')), 2),
        'isp': _format_num(raw_m.get('isp_ratio', c_probs.get('isp_ratio')), 2),
        'trans': _format_num(raw_m.get('translation_mm', c_probs.get('translation_mm')), 2),
        'rel_coll': _format_num(raw_m.get('relative_collapse_ratio', c_probs.get('relative_collapse_ratio')), 2),
        'ha_hp': _format_num(raw_m.get('ha_hp_ratio'), 2),
        'hm_hp': _format_num(raw_m.get('hm_hp_ratio'), 2),
        'proto': proto_str,
        'dl': dl_str,
        'guards': "; ".join(guards) if guards else "Không",
        'rationale': str(v.get('clinical_rationale_vi', '')),
        'modifiers': "; ".join(v.get('modifiers') or []),
    }


def export_patient_report(
    diag_payload: dict[str, Any],
    patient_dir: Path,
) -> tuple[Path, Path]:
    """Export per-patient Markdown and HTML diagnosis reports inside patient_dir."""
    patient_dir.mkdir(parents=True, exist_ok=True)
    p_name = str(diag_payload.get('patient_id', patient_dir.name))
    slug = str(diag_payload.get('slug', patient_dir.name))
    cat = str(diag_payload.get('category', 'Unknown'))
    series_uid = str(diag_payload.get('series_uid', 'N/A'))
    slices = diag_payload.get('slices', 'N/A')
    mask_path = str(diag_payload.get('mask_path', 'N/A'))
    eval_mode = str(diag_payload.get('evaluation_mode', 'production'))
    created_at = str(diag_payload.get('created_at', datetime.now().strftime('%Y-%m-%d %H:%M:%S')))

    summary = diag_payload.get('patient_summary') or {}
    top1_lvl = str(diag_payload.get('top1_level', summary.get('primary_lesion_level', 'N/A')))
    top1_cls = str(diag_payload.get('top1_class', summary.get('primary_aospine_class', 'N/A')))
    sec_sub = summary.get('secondary_subtype')
    cls_full = f"{top1_cls} (kèm {sec_sub})" if sec_sub else top1_cls
    conf_str = _format_pct(diag_payload.get('top1_confidence', summary.get('confidence')))
    sev_str = _format_num(summary.get('severity_score'), 4)
    top2 = ", ".join(diag_payload.get('top2_levels') or summary.get('top2_levels') or [top1_lvl])
    has_surg = bool(summary.get('has_surgical_instability', False))
    surg_label = "CÓ — Mất vững cần đánh giá can thiệp phẫu thuật (C/B3/B2/A4)" if has_surg else "KHÔNG — Tổn thương ổn định hoặc không gãy (A1/A3/Normal)"
    is_indet = bool(summary.get('is_indeterminate', False))
    modifiers = summary.get('modifiers') or []
    rationale = str(summary.get('clinical_rationale_vi', ''))
    doc_confirmed = diag_payload.get('doctor_confirmed_class')
    doc_note = str(diag_payload.get('doctor_note') or '').strip()
    confirmed_at = str(diag_payload.get('confirmed_at') or '').strip()

    ranked = diag_payload.get('ranked_vertebrae') or []
    rows = [_extract_vertebra_row(v) for v in ranked]
    mpr_img = _find_patient_mpr_image(patient_dir)
    mpr_rel = mpr_img.relative_to(patient_dir).as_posix() if (mpr_img and mpr_img.is_relative_to(patient_dir)) else None

    md_lines = [
        f"# Báo cáo Chẩn đoán Tổn thương Cột sống — {p_name}",
        "",
        "## 1. Thông tin Phiên Chẩn đoán",
        f"- **Bệnh nhân (thư mục):** `{p_name}` (`{slug}`)",
        f"- **Phân nhóm thư mục nguồn:** `{cat}`",
        f"- **Series CT được chọn:** `{series_uid}` (`{slices}` lát cắt)",
        f"- **Tệp Mask định vị:** `{mask_path}`",
        f"- **Chế độ suy luận AI:** `{eval_mode}` (Production 3-Pillar AI Fusion, Zero Label Leakage)",
        f"- **Thời điểm chẩn đoán:** `{created_at}`",
        "",
        "## 2. Kết luận Chẩn đoán Tổng hợp (Vị trí & Mức độ Tổn thương)",
        "| Hạng mục | Kết quả AI |",
        "|---|---|",
        f"| **Vị trí tổn thương chính (Top-1)** | **{top1_lvl}** |",
        f"| **Top-2 đốt sống nghi ngờ nhất** | `{top2}` |",
        f"| **Mức độ / Phân loại AO Spine** | **{cls_full}** |",
        f"| **Độ tin cậy dự đoán** | {conf_str} |",
        f"| **Điểm mức độ nặng (Severity Score)** | `{sev_str}` |",
        f"| **Cảnh báo mất vững phẫu thuật** | {surg_label} |",
        f"| **Trạng thái không chắc chắn (`Indeterminate`)** | {'Có' if is_indet else 'Không'} |",
        f"| **Modifiers (M1/M2)** | {', '.join(modifiers) if modifiers else 'Không có'} |",
        *(
            [f"| **Bác sĩ xác nhận (Override)** | **{doc_confirmed}**"
             + (f" ({confirmed_at})" if confirmed_at else "")
             + (f" — {doc_note}" if doc_note else "")
             + " |"]
            if doc_confirmed else []
        ),
        "",
        f"**Biện giải lâm sàng chính:** {rationale}",
        "",
        "## 3. Phân tầng Chi tiết Từng Đốt sống Khảo sát (C1–S1)",
        "",
        "| Hạng | Đốt | Phân loại AI | Tin cậy | Severity | Δ_post (mm) | ISP | Trượt (mm) | Rel.Coll | Ha/Hp | Hm/Hp | Prototype (p_anom) | CNN (frac/pw/tb/tr) | Chốt bảo vệ |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['rank']} | **{r['level']}** | **{r['cls']}** | {r['conf']} | {r['sev']} | "
            f"{r['dp']} | {r['isp']} | {r['trans']} | {r['rel_coll']} | {r['ha_hp']} | {r['hm_hp']} | "
            f"{r['proto']} | `{r['dl']}` | {r['guards']} |"
        )

    md_lines.extend(["", "## 4. Lý giải Lâm sàng Theo Từng Đốt sống"])
    for r in rows:
        mod_note = f" *(Modifiers: {r['modifiers']})*" if r['modifiers'] else ""
        md_lines.append(f"- **{r['rank']} {r['level']} [{r['cls']} · {r['conf']}]:** {r['rationale']}{mod_note}")

    if mpr_rel:
        md_lines.extend([
            "",
            "## 5. Hình ảnh Mặt cắt Sagittal Định vị Cột sống",
            f"![MPR Spine Overlay]({mpr_rel})",
        ])

    md_path = patient_dir / 'patient_report.md'
    md_path.write_text("\n".join(md_lines) + "\n", encoding='utf-8')

    # HTML counterpart
    html_rows = []
    for r in rows:
        cls_badge = '#c0392b' if any(x in r['cls'] for x in ('C', 'B3', 'B2', 'A4')) else (
            '#d35400' if 'A3' in r['cls'] or 'A2' in r['cls'] else (
                '#d4a017' if 'A1' in r['cls'] else '#27ae60'
            )
        )
        html_rows.append(
            "<tr>"
            f"<td>{html.escape(r['rank'])}</td>"
            f"<td><strong>{html.escape(r['level'])}</strong></td>"
            f"<td><span style='background:{cls_badge};color:#fff;padding:2px 8px;border-radius:4px;font-weight:bold'>{html.escape(r['cls'])}</span></td>"
            f"<td>{html.escape(r['conf'])}</td>"
            f"<td>{html.escape(r['sev'])}</td>"
            f"<td>{html.escape(r['dp'])}</td>"
            f"<td>{html.escape(r['isp'])}</td>"
            f"<td>{html.escape(r['trans'])}</td>"
            f"<td>{html.escape(r['rel_coll'])}</td>"
            f"<td>{html.escape(r['ha_hp'])}</td>"
            f"<td>{html.escape(r['hm_hp'])}</td>"
            f"<td>{html.escape(r['proto'])}</td>"
            f"<td><small>{html.escape(r['dl'])}</small></td>"
            f"<td><small>{html.escape(r['guards'])}</small></td>"
            "</tr>"
        )
    rationale_items = "".join(
        f"<li><strong>{html.escape(r['rank'])} {html.escape(r['level'])} [{html.escape(r['cls'])} · {html.escape(r['conf'])}]:</strong> "
        f"{html.escape(r['rationale'])}"
        + (f" <em>(Modifiers: {html.escape(r['modifiers'])})</em>" if r['modifiers'] else "")
        + "</li>"
        for r in rows
    )
    img_block = f'<h2>5. Hình ảnh Mặt cắt Sagittal Định vị</h2><img src="{html.escape(mpr_rel)}" alt="MPR Spine Overlay" style="max-width:100%;border-radius:6px">' if mpr_rel else ""
    doc_block = ""
    if doc_confirmed:
        time_html = f" <small>({html.escape(confirmed_at)})</small>" if confirmed_at else ""
        note_html = f" — Ghi chú: {html.escape(doc_note)}" if doc_note else ""
        doc_block = (
            "<br><strong>Bác sĩ xác nhận:</strong> "
            f"<span style='background:#0f4c5c;color:#fff;padding:2px 8px;border-radius:4px;font-weight:bold'>{html.escape(str(doc_confirmed))}</span>"
            f"{time_html}{note_html}"
        )

    html_doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Báo cáo Bệnh nhân — {html.escape(p_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1280px; margin: 28px auto; padding: 0 20px; color: #1e293b; background: #f8fafc; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  h1 {{ color: #0f172a; margin-top: 0; }}
  h2 {{ color: #0f4c5c; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .alert-surg {{ background: {'#fef2f2' if has_surg else '#f0fdf4'}; border-left: 4px solid {'#dc2626' if has_surg else '#16a34a'}; padding: 12px 16px; border-radius: 4px; margin-top: 10px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Báo cáo Chẩn đoán Tổn thương Cột sống — {html.escape(p_name)}</h1>
    <p><strong>Slug:</strong> <code>{html.escape(slug)}</code> · <strong>Thư mục nguồn:</strong> <code>{html.escape(cat)}</code> · <strong>Series CT:</strong> <code>{html.escape(series_uid)}</code> ({html.escape(str(slices))} lát) · <strong>Thời điểm:</strong> {html.escape(created_at)}</p>
    <div class="alert-surg">
      <strong>Kết luận chính:</strong> Tổn thương tại <strong>{html.escape(top1_lvl)}</strong> · Phân loại AO Spine <strong>{html.escape(cls_full)}</strong> (Độ tin cậy: <strong>{html.escape(conf_str)}</strong>, Severity: <code>{html.escape(sev_str)}</code>, Top-2: <code>{html.escape(top2)}</code>)<br>
      <strong>Đánh giá mất vững phẫu thuật:</strong> {html.escape(surg_label)}<br>
      <strong>Biện giải lâm sàng:</strong> {html.escape(rationale)}{doc_block}
    </div>
  </div>
  <div class="card">
    <h2>Bảng Phân tầng Đốt sống (C1–S1)</h2>
    <table>
      <thead>
        <tr><th>Hạng</th><th>Đốt</th><th>Phân loại AI</th><th>Tin cậy</th><th>Severity</th><th>Δ_post (mm)</th><th>ISP</th><th>Trượt (mm)</th><th>Rel.Coll</th><th>Ha/Hp</th><th>Hm/Hp</th><th>Prototype</th><th>CNN</th><th>Chốt bảo vệ</th></tr>
      </thead>
      <tbody>{"".join(html_rows)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Lý giải Lâm sàng Theo Từng Đốt sống</h2>
    <ul>{rationale_items}</ul>
  </div>
  {f'<div class="card">{img_block}</div>' if img_block else ''}
</body>
</html>
"""
    html_path = patient_dir / 'patient_report.html'
    html_path.write_text(html_doc, encoding='utf-8')
    return md_path, html_path


def _load_all_csv_rows(gt_csv_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with gt_csv_path.open('r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            clean = {k: re.sub(r'\s+', ' ', str(v or '').replace('\xa0', ' ')).strip() for k, v in r.items()}
            rows.append({
                'stt': clean.get('STT', ''),
                'name': clean.get('Tên', ''),
                'birth_year': clean.get('Năm sinh', ''),
                'raw_level': clean.get('Đốt gãy', ''),
                'true_level': normalize_level_name(clean.get('Đốt gãy', '')),
                'true_levels': parse_levels(clean.get('Đốt gãy', '')),
                'patient_id': clean.get('ID', ''),
                'true_class': normalize_class_name(clean.get('phân loại', '')),
                'true_group': to_group(clean.get('phân loại', '')),
                'notes': clean.get('kèm theo', ''),
            })
    return rows


def generate_comparison_markdown_report(
    batch_summary: dict[str, Any],
    gt_csv_path: Path,
    report_md_path: Path,
    *,
    output_root: Path = ROOT / 'data/output',
    changelog_note: str | None = None,
) -> Path:
    """Create comprehensive Markdown comparison report against clinical ground-truth CSV."""
    csv_rows = _load_all_csv_rows(gt_csv_path)
    results = batch_summary.get('results') or []

    # Collect per-patient diagnosis records
    diag_records: list[dict[str, Any]] = []
    matched_csv_stts: set[str] = set()
    matched_csv_pids: set[str] = set()
    for r in results:
        diag = r.get('diagnosis')
        if not diag:
            continue
        gt = diag.get('ground_truth')
        if gt:
            if gt.get('stt'):
                matched_csv_stts.add(str(gt['stt']))
            if gt.get('patient_id'):
                matched_csv_pids.add(str(gt['patient_id']))
        diag_records.append(diag)

    # Identify CSV rows with no matching DICOM folder in data/raw/
    missing_csv_rows = [
        row for row in csv_rows
        if (row['stt'] not in matched_csv_stts) and (row['patient_id'] not in matched_csv_pids)
    ]

    evaluable = [d for d in diag_records if d.get('ground_truth')]
    non_csv_cases = [d for d in diag_records if not d.get('ground_truth')]

    n_eval = len(evaluable)
    loc1_hits = sum(1 for d in evaluable if d.get('evaluation', {}).get('loc_top1_match'))
    loc2_hits = sum(1 for d in evaluable if d.get('evaluation', {}).get('loc_top2_match'))

    y_true_cls = [d['ground_truth']['true_class'] for d in evaluable]
    y_pred_cls = [d['top1_class'] for d in evaluable]
    y_true_grp = [d['ground_truth']['true_group'] for d in evaluable]
    y_pred_grp = [to_group(d['top1_class']) for d in evaluable]

    m_6cls = compute_evaluation_metrics(y_true_cls, y_pred_cls, AOSPINE_6CLASSES)
    m_grp = compute_evaluation_metrics(y_true_grp, y_pred_grp, AOSPINE_GROUPS)

    instability_classes = ('C', 'B3', 'B2', 'A4')
    triage_instab = compute_binary_triage_metrics(
        [c in instability_classes for c in y_true_cls],
        [normalize_class_name(p) in instability_classes for p in y_pred_cls],
    )
    triage_non_a1 = compute_binary_triage_metrics(
        [c != 'A1' for c in y_true_cls],
        [normalize_class_name(p) != 'A1' for p in y_pred_cls],
    )

    # Count category distribution across raw folders
    cat_counts: dict[str, int] = {}
    for d in diag_records:
        c = str(d.get('category', 'Unknown'))
        cat_counts[c] = cat_counts.get(c, 0) + 1
    cat_summary_str = ", ".join(f"`{c}`: {cat_counts[c]}" for c in DEFAULT_RAW_CATEGORIES if c in cat_counts)

    # Extended 6x7 confusion matrix (6 true classes vs 6 fracture classes + Normal)
    pred_cols = list(AOSPINE_6CLASSES) + ['Normal']
    ext_cm_rows = []
    normal_misses: list[str] = []
    for d in evaluable:
        if d['top1_class'] not in AOSPINE_6CLASSES:
            normal_misses.append(f"`{d['slug']}` (GT: {d['ground_truth']['true_level']} · {d['ground_truth']['true_class']} -> AI: {d['top1_level']} · {d['top1_class']})")

    for t_cls in AOSPINE_6CLASSES:
        counts = [sum(1 for t, p in zip(y_true_cls, y_pred_cls) if t == t_cls and p == p_cls) for p_cls in pred_cols]
        supp = sum(1 for t in y_true_cls if t == t_cls)
        ext_cm_rows.append(f"| **{t_cls}** (`n={supp}`) | " + " | ".join(f"**{c}**" if (c > 0 and p == t_cls) else str(c) for p, c in zip(pred_cols, counts)) + " |")

    # Group confusion matrix including Normal column
    grp_cols = ['A', 'B', 'C', 'Normal']
    grp_cm_rows = []
    for t_g in AOSPINE_GROUPS:
        counts = [sum(1 for t, p in zip(y_true_grp, y_pred_grp) if t == t_g and p == p_g) for p_g in grp_cols]
        supp = sum(1 for t in y_true_grp if t == t_g)
        grp_cm_rows.append(f"| **Nhóm {t_g}** (`n={supp}`) | " + " | ".join(str(c) for c in counts) + " |")

    # Build relative link helper from report_md_path.parent to output_root
    def _rel_link(target: Path) -> str:
        from urllib.parse import quote
        try:
            rel = target.relative_to(report_md_path.parent).as_posix()
        except ValueError:
            import os
            rel = Path(os.path.relpath(target, report_md_path.parent)).as_posix()
        return quote(rel, safe='/')

    gt_rel = _rel_link(gt_csv_path)

    non_csv_list_str = ", ".join(f"`{d['category']}/{d['patient_id']}`" for d in non_csv_cases) or "Không có"

    # Detect dynamic identity/category observations without hardcoding patient names
    identity_notes: list[str] = []
    csv_by_name_slug = {strip_accents(r['name']): r for r in csv_rows if r.get('name')}
    for d in non_csv_cases:
        s_key = strip_accents(d.get('patient_id', ''))
        if s_key in csv_by_name_slug:
            r_csv = csv_by_name_slug[s_key]
            identity_notes.append(
                f"> - Thư mục `{d['category']}/{d['patient_id']}` trùng tên nhưng khác DICOM `PatientID` với dòng CSV `STT {r_csv['stt']}` "
                f"(năm sinh `{r_csv['birth_year']}`), nên được tách thành ca ngoài CSV theo chuẩn Zero Label Leakage."
            )
    for d in evaluable:
        gt = d.get('ground_truth') or {}
        if d.get('category') in AOSPINE_6CLASSES and gt.get('true_class') and d['category'] != gt['true_class']:
            identity_notes.append(
                f"> - Ca `{d['patient_id']}` (`{d['slug']}`) có thư mục đặt trong `data/raw/{d['category']}/`, "
                f"nhưng nhãn chuẩn trong CSV (`STT {gt.get('stt', '-')}`) ghi nhận `{gt.get('true_level', '-')}` · **`{gt['true_class']}`**."
            )
    notes_block = (["", "> **Lưu ý đối chiếu danh tính & phân nhóm thư mục:**", *identity_notes] if identity_notes else [])

    lines = [
        "# Báo cáo Chẩn đoán Toàn bộ Tập Bệnh nhân & Đối chiếu Dữ liệu Mẫu (`data ngay 27.09.2026.csv`)",
        "",
        f"- **Thời điểm tạo báo cáo:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Chế độ suy luận:** Production Three-Pillar AI Fusion (Rules + Prototype Bank `w=0.3` + Dual-Stream 2.5D CNN + 8 Biomechanical Guards)",
        f"- **Tệp dữ liệu đối chứng:** [data ngay 27.09.2026.csv]({gt_rel}) (`{len(csv_rows)}` ca chuẩn lâm sàng)",
        f"- **Phạm vi thư mục quét (`data/raw/`):** `{len(diag_records)}` bệnh nhân thành công / `{batch_summary.get('total_cases', len(diag_records))}` tổng (`{batch_summary.get('failure_count', 0)}` lỗi) phân bố: {cat_summary_str}",
        "",
        "---",
        "",
        "## 1. Tóm tắt Kiểm kê Tập Dữ liệu & Đối chiếu Danh tính (Zero Label Leakage)",
        "",
        "| Hạng mục | Số lượng | Chi tiết |",
        "|---|---:|---|",
        f"| Tổng bệnh nhân trong {len(DEFAULT_RAW_CATEGORIES)} thư mục (`A0..C`, `No fracture`) | **{len(diag_records)}** | {cat_summary_str} |",
        f"| Số bệnh nhân khớp đối chứng với CSV (theo DICOM `PatientID` / Tên) | **{n_eval}** | Đánh giá định lượng toàn diện trên `N = {n_eval}` ca có nhãn chuẩn |",
        f"| Số ca nằm ngoài danh sách CSV (tách riêng, không tính vào metrics CSV) | **{len(non_csv_cases)}** | {non_csv_list_str} |",
        f"| Số ca có trong CSV nhưng chưa có thư mục DICOM trong `data/raw/` | **{len(missing_csv_rows)}** | Đã liệt kê chi tiết theo STT & ID bên dưới |",
        *notes_block,
        "",
        "---",
        "",
        f"## 2. Chỉ số Định lượng Trên Tập Khớp Ground Truth CSV (`N = {n_eval}`)",
        "",
        "### 2.1. Tổng hợp Chỉ số Chính",
        "",
        "| Chỉ số Đánh giá | Giá trị | Diễn giải |",
        "|---|---:|---|",
        f"| **Định vị Tổn thương Top-1** | **{loc1_hits}/{n_eval} ({loc1_hits / max(n_eval, 1):.1%})** | Tỷ lệ đốt xếp hạng #1 của AI trùng khớp đốt gãy trong CSV |",
        f"| **Định vị Tổn thương Top-2** | **{loc2_hits}/{n_eval} ({loc2_hits / max(n_eval, 1):.1%})** | Tỷ lệ đốt gãy nằm trong 2 đốt nghi ngờ cao nhất của AI |",
        f"| **Độ chính xác 6 Lớp (`A1, A3, A4, B2, B3, C`)** | **{m_6cls['accuracy']:.1%}** | Balanced Accuracy: **{m_6cls['balanced_accuracy']:.1%}** · Macro-F1: **{m_6cls['macro_f1']:.4f}** · Weighted-F1: **{m_6cls['weighted_f1']:.4f}** |",
        f"| **Quadratic Weighted Cohen's Kappa ($\\kappa_w$)** | **{m_6cls['quadratic_weighted_kappa']:.4f}** | Mức độ đồng thuận theo thang nặng dần `A1 → C` |",
        f"| **Độ chính xác Cấp Nhóm (`A vs B vs C`)** | **{m_grp['accuracy']:.1%}** | Balanced Accuracy: **{m_grp['balanced_accuracy']:.1%}** · Macro-F1: **{m_grp['macro_f1']:.4f}** · Kappa: **{m_grp['quadratic_weighted_kappa']:.4f}** |",
        f"| **Sàng lọc Mất vững Phẫu thuật (`C/B3/B2/A4`)** | **{triage_instab['accuracy']:.1%}** | Sensitivity: **{triage_instab['sensitivity']:.1%}** · Specificity: **{triage_instab['specificity']:.1%}** · F1: **{triage_instab['f1']:.4f}** (`TP={triage_instab['tp']}, FP={triage_instab['fp']}, TN={triage_instab['tn']}, FN={triage_instab['fn']}`) |",
        f"| **Sàng lọc Can thiệp ngoài `A1` (`!= A1`)** | **{triage_non_a1['accuracy']:.1%}** | Sensitivity: **{triage_non_a1['sensitivity']:.1%}** · F1: **{triage_non_a1['f1']:.4f}** (`TP={triage_non_a1['tp']}, FN={triage_non_a1['fn']}`) |",
        "",
        "### 2.2. Hiệu năng Theo Từng Lớp AO Spine (`A1–C`)",
        "",
        "| Lớp GT | Support | Precision | Recall | F1-Score |",
        "|:---:|---:|---:|---:|---:|",
    ]

    for c in AOSPINE_6CLASSES:
        pc = m_6cls['per_class'].get(c, {})
        lines.append(
            f"| **{c}** | {pc.get('support', 0)} | {pc.get('precision', 0.0):.1%} | {pc.get('recall', 0.0):.1%} | {pc.get('f1', 0.0):.4f} |"
        )

    lines.extend([
        "",
        "### 2.3. Ma trận Nhầm lẫn 6 Lớp (Hàng = Ground Truth, Cột = Dự đoán AI)",
        "",
        "| GT \\ Pred | " + " | ".join(pred_cols) + " |",
        "|---|" + "|".join([":---:"] * len(pred_cols)) + "|",
        *ext_cm_rows,
        "",
    ])
    if normal_misses:
        lines.append(f"*(Ghi chú: Có `{len(normal_misses)}` ca gãy trong CSV bị AI xếp hạng #1 là `Normal`: " + "; ".join(normal_misses) + ".)*")
        lines.append("")

    lines.extend([
        "### 2.4. Ma trận Nhầm lẫn Cấp Nhóm (`A / B / C`)",
        "",
        "| GT \\ Pred | Nhóm A | Nhóm B | Nhóm C | Normal |",
        "|---|:---:|:---:|:---:|:---:|",
        *grp_cm_rows,
        "",
        "---",
        "",
        f"## 3. Kết quả Các Ca Ngoài Danh sách CSV (Bao gồm `No fracture`, `N = {len(non_csv_cases)}`)",
        "",
        "| Nhóm Raw | Bệnh nhân (`slug`) | Vị trí AI (Top-1) | Top-2 | Phân loại AI | Độ tin cậy | Biện giải Lâm sàng AI | File Report |",
        "|---|---|---|---|---|---:|---|---|",
    ])

    for d in non_csv_cases:
        slug = d['slug']
        rep_md = _rel_link(output_root / slug / 'patient_report.md')
        rep_html = _rel_link(output_root / slug / 'patient_report.html')
        rationale = str((d.get('patient_summary') or {}).get('clinical_rationale_vi', ''))
        lines.append(
            f"| `{d['category']}` | `{d['patient_id']}` (`{slug}`) | **{d['top1_level']}** | `{', '.join(d.get('top2_levels', []))}` | "
            f"**{d['top1_class']}** | {d['top1_confidence']:.1%} | {rationale} | [MD]({rep_md}) · [HTML]({rep_html}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        f"## 4. Bảng Đối chiếu Chi tiết Toàn bộ {len(diag_records)} Bệnh nhân",
        "",
        "| STT CSV | Nhóm Raw | Bệnh nhân | Vị trí GT | Phân loại GT | Vị trí AI (Top-1) | Top-2 | Phân loại AI | Tin cậy | Khớp Vị trí | Khớp Nhóm | Khớp Lớp | File Report |",
        "|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|---:|:---:|:---:|:---:|---|",
    ])

    # Sort evaluable by integer STT when numeric, then non-CSV cases
    def _stt_key(d: dict[str, Any]) -> tuple[int, int, str]:
        gt = d.get('ground_truth')
        if gt and str(gt.get('stt', '')).isdigit():
            return (0, int(gt['stt']), d['slug'])
        return (1, 9999, d['slug'])

    for d in sorted(diag_records, key=_stt_key):
        gt = d.get('ground_truth')
        slug = d['slug']
        rep_md = _rel_link(output_root / slug / 'patient_report.md')
        rep_html = _rel_link(output_root / slug / 'patient_report.html')
        top2_str = ", ".join(d.get('top2_levels', []))
        if gt:
            ev = d.get('evaluation') or {}
            loc_str = "✅ Top-1" if ev.get('loc_top1_match') else ("⚠️ Top-2" if ev.get('loc_top2_match') else "❌")
            grp_str = "✅" if ev.get('grp_match') else "❌"
            cls_str = "✅" if ev.get('cls_match') else "❌"
            stt_s = str(gt.get('stt', '-'))
            gt_lvl = str(gt.get('true_level', '-'))
            gt_cls = str(gt.get('true_class', '-'))
        else:
            stt_s = "Ngoài CSV"
            gt_lvl = "—"
            gt_cls = "No fracture" if d['category'] == 'No fracture' else "—"
            loc_str = "—"
            grp_str = "✅ (Normal)" if (d['category'] == 'No fracture' and d['top1_class'] == 'Normal') else ("❌ (FP)" if d['category'] == 'No fracture' else "—")
            cls_str = grp_str

        lines.append(
            f"| {stt_s} | `{d['category']}` | {d['patient_id']} (`{slug}`) | {gt_lvl} | **{gt_cls}** | "
            f"**{d['top1_level']}** | {top2_str} | **{d['top1_class']}** | {d['top1_confidence']:.1%} | "
            f"{loc_str} | {grp_str} | {cls_str} | [MD]({rep_md}) · [HTML]({rep_html}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        f"## 5. Danh sách {len(missing_csv_rows)} Ca Trong CSV Chưa Có Dữ liệu DICOM Tại `data/raw/`",
        "",
        "| STT | Họ tên | Năm sinh | Đốt gãy | Mã ID | Phân loại | Ghi chú |",
        "|:---:|---|:---:|:---:|---|:---:|---|",
    ])
    for row in missing_csv_rows:
        lines.append(
            f"| {row['stt']} | {row['name']} | {row['birth_year']} | {row['raw_level']} | `{row['patient_id']}` | **{row['true_class']}** | {row['notes']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Phân tích Sai lệch & Nhận xét Chuyên sâu",
        "",
        "### 6.1. Kết quả trên nhóm ngoài CSV (bao gồm nhóm đối chứng `No fracture`)",
    ])
    for d in non_csv_cases:
        rationale = str((d.get('patient_summary') or {}).get('clinical_rationale_vi', ''))
        lines.append(
            f"- **`{d['slug']}`** (Thư mục `{d['category']}`): AI dự đoán **`{d['top1_level']} · {d['top1_class']}`** "
            f"(Tin cậy {d['top1_confidence']:.1%}, Top-2: `{', '.join(d.get('top2_levels', []))}`). {rationale}"
        )

    lines.extend([
        "",
        "### 6.2. Các ca lệch định vị hoặc phân loại trên tập đối chứng CSV",
    ])
    err_items = [
        d for d in sorted(evaluable, key=_stt_key)
        if not (d.get('evaluation', {}).get('loc_top1_match') and d.get('evaluation', {}).get('cls_match'))
    ]
    lines.append(f"- Tổng số ca chưa khớp đồng thời Top-1 vị trí + đúng phân loại 6 lớp: **`{len(err_items)}/{n_eval}`**.")
    for d in err_items:
        gt = d['ground_truth']
        ev = d['evaluation']
        top1_v = (d.get('ranked_vertebrae') or [{}])[0]
        raw_m = top1_v.get('raw_metrics') or {}
        loc_tag = "Top-1 ✅" if ev.get('loc_top1_match') else ("Top-2 ⚠️" if ev.get('loc_top2_match') else "Lệch tầng ❌")
        cls_tag = "Đúng lớp ✅" if ev.get('cls_match') else ("Đúng nhóm ⚠️" if ev.get('grp_match') else "Lệch lớp ❌")
        lines.append(
            f"  - `STT {gt['stt']}` **{d['patient_id']}** (GT: `{gt['true_level']} · {gt['true_class']}`): "
            f"AI = **`{d['top1_level']} · {d['top1_class']}`** ({d['top1_confidence']:.1%}, Top-2: `{', '.join(d.get('top2_levels', []))}`) "
            f"[{loc_tag} | {cls_tag}] — "
            f"`Δ_post={_format_num(raw_m.get('delta_posterior_mm'), 1)}mm, ISP={_format_num(raw_m.get('isp_ratio'), 2)}, "
            f"Trans={_format_num(raw_m.get('translation_mm'), 1)}mm, RelColl={_format_num(raw_m.get('relative_collapse_ratio'), 2)}`"
        )

    if changelog_note:
        lines.extend(["", "---", "", changelog_note.strip()])

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text("\n".join(lines) + "\n", encoding='utf-8')
    return report_md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--batch-json',
        type=Path,
        default=ROOT / 'data/output/aospine_batch_run/batch_run_results_3pillar.json',
        help='Path to batch diagnosis results JSON.',
    )
    parser.add_argument(
        '--ground-truth',
        type=Path,
        default=ROOT / 'data/raw/data ngay 27.09.2026.csv',
        help='Path to clinical ground truth CSV.',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=ROOT / 'data/output',
        help='Root directory for per-patient reports.',
    )
    parser.add_argument(
        '--report-out',
        type=Path,
        default=ROOT / 'docs/reports/2026-11-29-full-cohort-diagnosis-comparison-report.md',
        help='Output Markdown comparison report path.',
    )
    parser.add_argument(
        '--changelog-file',
        type=Path,
        default=None,
        help='Optional Markdown file appended as Implementation & File Change Log.',
    )
    args = parser.parse_args()

    batch_summary = json.loads(args.batch_json.read_text(encoding='utf-8'))
    exported_count = 0
    for r in batch_summary.get('results') or []:
        diag = r.get('diagnosis')
        if not diag:
            continue
        p_dir = args.output_root / diag['slug']
        export_patient_report(diag, p_dir)
        exported_count += 1

    changelog_text = args.changelog_file.read_text(encoding='utf-8') if (args.changelog_file and args.changelog_file.is_file()) else None
    out_md = generate_comparison_markdown_report(
        batch_summary,
        args.ground_truth,
        args.report_out,
        output_root=args.output_root,
        changelog_note=changelog_text,
    )
    print(f"Exported {exported_count} patient reports (MD + HTML) under {args.output_root}")
    print(f"Comparison Markdown report written to: {out_md}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
