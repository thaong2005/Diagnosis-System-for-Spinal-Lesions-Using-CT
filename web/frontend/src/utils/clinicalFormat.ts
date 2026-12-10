export type MetricTone = 'danger' | 'warn' | 'ok' | 'neutral';

export interface MetricEvaluation {
  tone: MetricTone;
  hint: string;
}

const INT_FMT = new Intl.NumberFormat('en-US', {
  maximumFractionDigits: 0,
});

export function formatInteger(val: number | undefined | null): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return INT_FMT.format(Math.round(Number(val)));
}

export function formatDecimal(val: number | undefined | null, digits = 2): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return Number(val).toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatScoreWithFallback(
  primary: number | undefined | null,
  fallback: number | undefined | null,
  digits = 3,
): string {
  const isValid = (v: number | undefined | null): v is number =>
    typeof v === 'number' && !Number.isNaN(v) && Number.isFinite(v);
  if (isValid(primary)) return formatDecimal(primary, digits);
  if (isValid(fallback)) return formatDecimal(fallback, digits);
  return 'N/A';
}

export type SpineRegion =
  | 'upper_cervical'
  | 'subaxial_cervical'
  | 'upper_mid_thoracic'
  | 'thoracolumbar'
  | 'sacral';

export function getSpineRegion(level?: string): SpineRegion {
  const lvl = (level || '').trim().toUpperCase();
  if (lvl === 'C1' || lvl === 'C2') return 'upper_cervical';
  if (/^C[3-7]$/.test(lvl)) return 'subaxial_cervical';
  if (/^T[1-9]$/.test(lvl)) return 'upper_mid_thoracic';
  if (lvl === 'S1') return 'sacral';
  return 'thoracolumbar';
}

export function getTranslationThresholdMm(level?: string): number {
  const lvl = (level || '').trim().toUpperCase();
  if (lvl === 'L4' || lvl === 'L5') return 5.5;
  if (lvl === 'L3') return 4.5;
  return 3.8;
}

export function getPosteriorWallThresholdMm(level?: string): number {
  const region = getSpineRegion(level);
  if (region === 'upper_cervical' || region === 'subaxial_cervical') return 1.5;
  if (region === 'upper_mid_thoracic') return 1.8;
  return 2.0;
}

export function getDiscAngleThresholdDeg(level?: string): number {
  const lvl = (level || '').trim().toUpperCase();
  const region = getSpineRegion(lvl);
  if (region === 'upper_cervical' || region === 'subaxial_cervical') return 20.0;
  if (region === 'upper_mid_thoracic') return 15.0;
  if (lvl === 'L2' || lvl === 'L3' || lvl === 'L4' || lvl === 'L5') return 23.0;
  return 15.0;
}

export function formatAiMode(aiMode?: string | null, level?: string): string {
  const region = getSpineRegion(level);
  const mode =
    aiMode ||
    (region === 'upper_cervical' || region === 'sacral'
      ? 'anatomical_reference'
      : region === 'thoracolumbar'
      ? 'full_3pillar'
      : 'regional_2pillar');
  if (mode === 'anatomical_reference') {
    return 'Tham chiếu giải phẫu (C1–C2 / S1)';
  }
  if (mode === 'regional_2pillar') {
    return region === 'subaxial_cervical'
      ? '2 Trụ cột (Cổ dưới C3–C7)'
      : '2 Trụ cột (Ngực trên T1–T9)';
  }
  return '3 Trụ cột đầy đủ (T10–L5)';
}

export function getMetricTone(
  key: string,
  value: number | undefined | null,
  level?: string,
): MetricEvaluation {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return { tone: 'neutral', hint: 'Chưa đo' };
  }
  const v = Number(value);

  switch (key) {
    case 'delta_posterior_mm': {
      const pwThresh = getPosteriorWallThresholdMm(level);
      return v > pwThresh
        ? { tone: 'danger', hint: `Ngưỡng > ${pwThresh.toFixed(1)} mm` }
        : { tone: 'ok', hint: `Bình thường ≤ ${pwThresh.toFixed(1)} mm` };
    }
    case 'isp_ratio':
      if (v >= 1.45) return { tone: 'danger', hint: 'Toác ≥ 1.45' };
      if (v > 1.15) return { tone: 'warn', hint: 'Nghi ngờ M1 (> 1.15)' };
      return { tone: 'ok', hint: 'Bình thường ≤ 1.15' };
    case 'translation_mm': {
      const thresh = getTranslationThresholdMm(level);
      return v >= thresh
        ? { tone: 'danger', hint: `Mất vững ≥ ${thresh} mm` }
        : { tone: 'ok', hint: `Trong giới hạn < ${thresh} mm` };
    }
    case 'relative_collapse_ratio':
      if (v <= 0.78) return { tone: 'danger', hint: 'Xẹp nặng ≤ 0.78' };
      if (v <= 0.85) return { tone: 'warn', hint: 'Giảm nhẹ (≤ 0.85)' };
      return { tone: 'ok', hint: 'Bảo tồn > 0.85' };
    case 'ha_hp_ratio':
    case 'hm_hp_ratio':
      return v < 0.8
        ? { tone: 'danger', hint: 'Giảm < 0.80' }
        : { tone: 'ok', hint: 'Bình thường ≥ 0.80' };
    case 'anterior_disc_angle_deg': {
      const angThresh = getDiscAngleThresholdDeg(level);
      return v >= angThresh
        ? { tone: 'warn', hint: `Mở góc ≥ ${angThresh.toFixed(0)}°` }
        : { tone: 'neutral', hint: `Bình thường < ${angThresh.toFixed(0)}°` };
    }
    case 'q_seg':
      if (v < 0.4) return { tone: 'danger', hint: 'Mask vỡ < 0.40' };
      if (v < 0.7) return { tone: 'warn', hint: 'Độ rõ vừa < 0.70' };
      return { tone: 'ok', hint: 'Mask tốt ≥ 0.70' };
    default:
      return { tone: 'neutral', hint: '' };
  }
}

export function getToneClasses(tone: MetricTone): {
  box: string;
  value: string;
  hint: string;
} {
  switch (tone) {
    case 'danger':
      return {
        box: 'border-rose-300 bg-rose-50/85',
        value: 'text-rose-800',
        hint: 'text-rose-700',
      };
    case 'warn':
      return {
        box: 'border-amber-300 bg-amber-50/85',
        value: 'text-amber-900',
        hint: 'text-amber-700',
      };
    case 'ok':
      return {
        box: 'border-emerald-200 bg-emerald-50/60',
        value: 'text-emerald-900',
        hint: 'text-emerald-700',
      };
    default:
      return {
        box: 'border-slate-200 bg-slate-50',
        value: 'text-slate-900',
        hint: 'text-slate-500',
      };
  }
}

const GUARD_TRANSLATIONS: Array<[string, string]> = [
  ['Distraction Floor Guard', 'Cảnh báo giãn dải căng sau (ISP cao)'],
  ['Bone Fragment Floor Guard', 'Bảo toàn dấu hiệu mảnh xương lồi ống sống'],
  ['Translation Floor Guard', 'Cảnh báo trượt/di lệch thân đốt (Type C)'],
  ['Anterior Tension Band Floor Guard', 'Cảnh báo toác đĩa đệm trước (B3)'],
  ['Burst Kyphosis B3 Suppression', 'Chống nhầm vỡ xẹp nặng thành B3'],
  ['Burst Collapse Guard', 'Chống nhầm vỡ xẹp thân đốt thành Type C'],
  ['Burst vs B2 Consensus Guard', 'Ưu tiên gãy vỡ thân đốt theo đồng thuận'],
  ['Intact Wall Guard', 'Bảo vệ tường sau nguyên vẹn'],
  ['Intact Tension Band Guard', 'Xác nhận dải căng sau nguyên vẹn'],
  ['Classic A1 Wedge Guard', 'Bảo vệ gãy lún chêm A1 điển hình'],
  ['Lower Lumbar Degenerative Slip Guard', 'Chống nhầm trượt thoái hóa L4–L5'],
  ['Multimodal Normal Consensus', 'Đồng thuận đa phương thức: đốt sống lành'],
  ['Regional Normal Consensus', 'Đồng thuận 2 Trụ cột vùng cổ–ngực: đốt sống lành'],
  ['Thoracic Spinous Obliquity Guard', 'Lọc nhiễu độ nghiêng mỏm gai vùng cổ–ngực'],
  ['Prototype Anomaly Gating', 'Giảm nhiễu theo Ngân hàng mẫu chuẩn'],
  ['Prototype B2 Support', 'Ngân hàng mẫu gợi ý tổn thương B2'],
  ['Prototype Burst Support', 'Ngân hàng mẫu củng cố vỡ tường sau'],
];

export function translateGuardLabel(rawGuard: string): { shortVi: string; raw: string } {
  const raw = String(rawGuard || '').trim();
  const matched = GUARD_TRANSLATIONS.find(([prefix]) =>
    raw.toLowerCase().startsWith(prefix.toLowerCase()),
  );
  if (!matched) {
    return { shortVi: raw, raw };
  }

  let baseVi = matched[1];
  const parenMatch = raw.match(/\(([^)]+)\)/);
  if (parenMatch) {
    const inside = parenMatch[1];
    const keyVals: string[] = [];
    const patterns = [
      /delta_pw=([0-9.]+mm)/i,
      /isp(?:_ratio)?=([0-9.]+)/i,
      /trans(?:lation|_mm)?=([0-9.]+mm)/i,
      /angle=([0-9.]+(?:deg|°))/i,
      /q_seg=([0-9.]+)/i,
    ];
    for (const pat of patterns) {
      const m = inside.match(pat);
      if (m) {
        keyVals.push(m[1].replace(/deg$/i, '°'));
        if (keyVals.length >= 2) break;
      }
    }
    if (keyVals.length > 0) {
      baseVi = `${baseVi} (${keyVals.join(', ')})`;
    }
  }
  return { shortVi: baseVi, raw };
}

export function formatSegmentationMode(mode?: string | null): string {
  switch (mode) {
    case 'fast_3mm':
      return 'Nhanh (3 mm)';
    case 'detailed_1.5mm':
      return 'Chi tiết (1.5 mm)';
    case 'precomputed':
      return 'Mask có sẵn';
    default:
      return mode || 'Mặc định';
  }
}

export function formatProgressMessage(msg?: string | null): string {
  const raw = String(msg || '').trim();
  if (!raw) return 'Đang xử lý...';
  const lower = raw.toLowerCase();
  if (lower.includes('baseline_preview') || lower.includes('dựng ảnh baseline')) {
    return 'Đang dựng ảnh 3D cột sống...';
  }
  if (lower.includes('baseline_prepare')) {
    return 'Đang chuẩn bị dữ liệu phân đoạn 3D...';
  }
  if (lower.includes('baseline_inference')) {
    return 'Đang chạy mô hình AI phân đoạn đốt sống 3D...';
  }
  if (lower.includes('baseline_postprocess')) {
    return 'Đang hoàn thiện nhãn định vị C1–S1...';
  }
  if (lower.includes('load_ct')) {
    return 'Đang nạp và kiểm tra chuỗi CT 3D...';
  }
  if (lower.includes('fingerprint')) {
    return 'Đang lập chữ ký hình học CT...';
  }
  if (lower.includes('backend_version')) {
    return 'Đang khởi tạo bộ phân đoạn cột sống...';
  }
  return raw;
}

export function formatThicknessMm(raw?: string | number | null): string {
  if (raw === undefined || raw === null || raw === '') return '?';
  const n = Number(raw);
  if (Number.isNaN(n)) return `${raw} mm`;
  return `${Number(n.toFixed(2))} mm`;
}

export function formatKernelHint(kernel?: string | null): { label: string; badge: string } {
  const raw = String(kernel || 'Unknown').trim();
  const up = raw.toUpperCase();
  if (up.includes('BONE') || up.includes('SHARP') || up.includes('EDGE') || up.includes('SPINE')) {
    return { label: raw, badge: 'Rõ xương' };
  }
  if (up.includes('STANDARD') || up.includes('SOFT') || up.includes('DETAIL') || up.includes('SMOOTH')) {
    return { label: raw, badge: 'Cân bằng mô mềm' };
  }
  return { label: raw, badge: '' };
}

export function shortenSeriesUid(uid?: string | null): string {
  const clean = String(uid || '').trim();
  if (clean.length <= 18) return clean;
  return `${clean.slice(0, 8)}...${clean.slice(-8)}`;
}
