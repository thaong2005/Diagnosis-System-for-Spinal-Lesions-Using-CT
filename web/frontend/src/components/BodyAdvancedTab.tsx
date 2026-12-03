import { useEffect, useState } from 'react';
import type {
  BodyBlobDetection,
  BodyMcResult,
  BodySessionPayload,
} from '../types/diagnosis';
import { formatDecimal, formatInteger } from '../utils/clinicalFormat';

interface BodyAdvancedTabProps {
  session: BodySessionPayload;
  mcResult: BodyMcResult | null;
  mcBusy: boolean;
  blobsBusy: boolean;
  showMcPoints: boolean;
  showBlobCircles: boolean;
  selectedBlobIdx: number;
  onToggleShowMcPoints: (val: boolean) => void;
  onToggleShowBlobCircles: (val: boolean) => void;
  onSelectBlobIdx: (idx: number) => void;
  onSwitchToEditTab?: () => void;
  onRunMc: (samples: number, seed: number) => void;
  onRunBlobs: (params: {
    min_sigma_mm: number;
    max_sigma_mm: number;
    threshold: number;
  }) => void;
}

function fmt(val: number | undefined | null, digits = 2, suffix = ''): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return `${formatDecimal(val, digits)}${suffix}`;
}

function McConvergenceSvg({ mcResult }: { mcResult: BodyMcResult }) {
  const mc = mcResult.monte_carlo_area;
  const curve = mc.convergence || [];
  if (curve.length === 0) {
    return (
      <div className="h-[240px] flex items-center justify-center text-xs text-slate-400">
        Chưa có dữ liệu đường cong hội tụ.
      </div>
    );
  }

  const W = 560;
  const H = 250;
  const padL = 56;
  const padR = 20;
  const padT = 22;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const logVals = curve.map((c) => Math.log10(Math.max(1, c.samples)));
  const minX = Math.min(...logVals);
  const maxX = Math.max(minX + 0.5, Math.max(...logVals));

  const yVals = [
    mc.reference_pixel_area_mm2,
    ...curve.map((c) => c.area_mm2),
    ...curve.map((c) => c.sampling_interval95_mm2[0]),
    ...curve.map((c) => c.sampling_interval95_mm2[1]),
  ];
  const minYRaw = Math.min(...yVals);
  const maxYRaw = Math.max(...yVals);
  const ySpan = Math.max(1.0, maxYRaw - minYRaw);
  const minY = minYRaw - ySpan * 0.1;
  const maxY = maxYRaw + ySpan * 0.1;

  const toX = (samples: number) =>
    padL + ((Math.log10(Math.max(1, samples)) - minX) / (maxX - minX)) * plotW;
  const toY = (area: number) =>
    padT + (1 - (area - minY) / (maxY - minY)) * plotH;

  const linePts = curve
    .map((c) => `${toX(c.samples).toFixed(1)},${toY(c.area_mm2).toFixed(1)}`)
    .join(' ');

  const upperCi = curve.map(
    (c) => `${toX(c.samples).toFixed(1)},${toY(c.sampling_interval95_mm2[1]).toFixed(1)}`,
  );
  const lowerCi = [...curve]
    .reverse()
    .map(
      (c) => `${toX(c.samples).toFixed(1)},${toY(c.sampling_interval95_mm2[0]).toFixed(1)}`,
    );
  const ciPolygon = [...upperCi, ...lowerCi].join(' ');

  const refY = toY(mc.reference_pixel_area_mm2);
  const elbow = mc.elbow;
  const ex = elbow ? toX(elbow.samples) : 0;
  const ey = elbow ? toY(elbow.area_mm2) : 0;

  const xTicks = [100, 1000, 10000, 100000, 1000000, 10000000].filter(
    (t) => Math.log10(t) >= minX - 0.01 && Math.log10(t) <= maxX + 0.01,
  );
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + f * (maxY - minY));

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto bg-slate-950 rounded-lg border border-slate-800">
      {yTicks.map((val, idx) => {
        const y = toY(val);
        return (
          <g key={idx}>
            <line
              x1={padL}
              y1={y}
              x2={W - padR}
              y2={y}
              stroke="#1e293b"
              strokeDasharray="3 3"
            />
            <text
              x={padL - 6}
              y={y + 3}
              textAnchor="end"
              fill="#94a3b8"
              fontSize="10"
              fontFamily="monospace"
            >
              {val.toFixed(0)}
            </text>
          </g>
        );
      })}

      {xTicks.map((t) => {
        const x = toX(t);
        const label =
          t >= 1_000_000
            ? `${t / 1_000_000}M`
            : t >= 1000
            ? `${t / 1000}k`
            : String(t);
        return (
          <g key={t}>
            <line x1={x} y1={padT} x2={x} y2={H - padB} stroke="#1e293b" strokeDasharray="3 3" />
            <text
              x={x}
              y={H - padB + 14}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="10"
              fontFamily="monospace"
            >
              {label}
            </text>
          </g>
        );
      })}

      {/* 95% Wilson CI band */}
      <polygon points={ciPolygon} fill="rgba(59, 244, 176, 0.14)" />

      {/* Reference Pixel Area line */}
      <line
        x1={padL}
        y1={refY}
        x2={W - padR}
        y2={refY}
        stroke="#fb923c"
        strokeWidth="1.5"
        strokeDasharray="5 4"
      />

      {/* MC Area curve */}
      <polyline fill="none" stroke="#3bf4b0" strokeWidth="2" points={linePts} />
      {curve.map((c) => (
        <circle
          key={c.samples}
          cx={toX(c.samples)}
          cy={toY(c.area_mm2)}
          r="2.6"
          fill="#3bf4b0"
        />
      ))}

      {/* Elbow highlight */}
      {elbow && (
        <g>
          <circle
            cx={ex}
            cy={ey}
            r="5.5"
            fill="#ef4444"
            stroke="#ffffff"
            strokeWidth="1.5"
          />
          <text
            x={Math.min(W - padR - 60, Math.max(padL + 40, ex))}
            y={ey > padT + 42 ? ey - 12 : ey + 20}
            textAnchor="middle"
            fill="#fca5a5"
            fontSize="10"
            fontWeight="bold"
          >
            Elbow N={formatInteger(elbow.samples)} ({formatDecimal(elbow.area_mm2, 1)} mm²)
          </text>
        </g>
      )}

      <text x={W / 2} y={H - 6} textAnchor="middle" fill="#cbd5e1" fontSize="10">
        Số điểm lấy mẫu (thang log10)
      </text>
      <text
        x={14}
        y={H / 2}
        textAnchor="middle"
        fill="#cbd5e1"
        fontSize="10"
        transform={`rotate(-90 14 ${H / 2})`}
      >
        Diện tích (mm²)
      </text>
    </svg>
  );
}

export function BodyAdvancedTab({
  session,
  mcResult,
  mcBusy,
  blobsBusy,
  showMcPoints,
  showBlobCircles,
  selectedBlobIdx,
  onToggleShowMcPoints,
  onToggleShowBlobCircles,
  onSelectBlobIdx,
  onSwitchToEditTab,
  onRunMc,
  onRunBlobs,
}: BodyAdvancedTabProps) {
  const [samples, setSamples] = useState<number>(session.sampling_config?.samples || 100_000);
  const [seed, setSeed] = useState<number>(session.sampling_config?.seed ?? 42);
  const [zoomNormalizedOpen, setZoomNormalizedOpen] = useState(false);

  useEffect(() => {
    if (!zoomNormalizedOpen) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomNormalizedOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [zoomNormalizedOpen]);

  const floorMm = Math.max(0.1, session.min_sigma_floor_mm || 0.5);
  const [minSigma, setMinSigma] = useState<number>(
    Math.max(floorMm, session.candidates?.config?.min_sigma_mm ?? Math.max(2.0, floorMm)),
  );
  const [maxSigma, setMaxSigma] = useState<number>(
    session.candidates?.config?.max_sigma_mm ?? 12.0,
  );
  const [threshold, setThreshold] = useState<number>(
    session.candidates?.config?.threshold ?? 0.03,
  );

  const features = mcResult?.features || session.features;
  const mc = mcResult?.monte_carlo_area;
  const detection: BodyBlobDetection | null = session.candidates;
  const candidates = detection?.candidates || [];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Monte Carlo Area & Convergence */}
        <section className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                Đo diện tích Monte Carlo & Đường cong Hội tụ (Elbow)
              </h3>
              <p className="text-xs text-slate-500">
                Lấy mẫu đồng đều trong hộp định hướng để kiểm chứng sai số rời rạc hóa trên mask.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-1.5 text-xs font-medium text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showMcPoints}
                  disabled={!mcResult}
                  onChange={(e) => onToggleShowMcPoints(e.target.checked)}
                  className="accent-cyan-700"
                />
                <span>Hiện tối đa 1,000 điểm MC trên canvas</span>
              </label>
              {mcResult && onSwitchToEditTab && (
                <button
                  type="button"
                  onClick={onSwitchToEditTab}
                  className="text-xs font-semibold text-cyan-700 hover:text-cyan-900 underline underline-offset-2 cursor-pointer"
                >
                  Xem lớp phủ trên mặt cắt (Tab 1) →
                </button>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Số điểm mẫu (100 – 10.000.000)
              </label>
              <input
                type="number"
                min={100}
                max={10_000_000}
                step={10000}
                value={samples}
                onChange={(e) => setSamples(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Seed ngẫu nhiên (≥ 0)
              </label>
              <input
                type="number"
                min={0}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono"
              />
            </div>
            <button
              type="button"
              disabled={mcBusy}
              onClick={() => onRunMc(samples, seed)}
              className="rounded-lg bg-cyan-700 hover:bg-cyan-600 disabled:bg-slate-300 px-4 py-2 text-xs font-semibold text-white cursor-pointer"
            >
              {mcBusy ? 'Đang lấy mẫu MC...' : 'Tính MC diện tích & chuẩn hóa'}
            </button>
          </div>

          {mcResult ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-[11px] text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block w-3 h-0.5 bg-[#3bf4b0]" />
                  <span>Diện tích MC</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block w-3 h-2.5 rounded-xs bg-[#3bf4b0]/25 border border-[#3bf4b0]/40" />
                  <span>Khoảng tin cậy 95%</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block w-3 border-t-2 border-dashed border-[#fb923c]" />
                  <span>Diện tích pixel chuẩn</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block w-2.5 h-2.5 rounded-full bg-red-500 border border-white" />
                  <span>Điểm Cùi chỏ (Elbow)</span>
                </span>
              </div>
              <McConvergenceSvg mcResult={mcResult} />
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[11px] text-slate-500">Diện tích MC</div>
                  <div className="font-mono font-bold text-slate-900">
                    {fmt(mc?.area_mm2, 2, ' mm²')}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[11px] text-slate-500">Khoảng tin cậy 95%</div>
                  <div className="font-mono font-bold text-slate-900">
                    {mc
                      ? `[${formatDecimal(mc.sampling_interval95_mm2[0], 1)}, ${formatDecimal(mc.sampling_interval95_mm2[1], 1)}]`
                      : 'N/A'}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[11px] text-slate-500">Điểm Cùi chỏ (Elbow)</div>
                  <div className="font-mono font-bold text-rose-700">
                    {mc?.elbow
                      ? `${formatDecimal(mc.elbow.area_mm2, 1)} mm² (N=${formatInteger(mc.elbow.samples)})`
                      : 'N/A'}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[11px] text-slate-500">Đếm Pixel chuẩn</div>
                  <div className="font-mono font-bold text-slate-900">
                    {fmt(mc?.reference_pixel_area_mm2, 2, ' mm²')}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-xs text-slate-500">
              Bấm <strong>Tính MC diện tích & chuẩn hóa</strong> để dựng đường cong hội tụ và ảnh chuẩn hóa 256×256.
            </div>
          )}
        </section>

        {/* Normalized 256x256 Preview + Experimental LoG */}
        <section className="lg:col-span-5 space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-slate-900">
                Vùng Thân đốt Chuẩn hóa 256×256
              </h3>
              {mcResult?.normalized_png_b64 && (
                <button
                  type="button"
                  onClick={() => setZoomNormalizedOpen(true)}
                  className="rounded border border-slate-200 bg-slate-50 hover:bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-cyan-800 cursor-pointer"
                >
                  Phóng to
                </button>
              )}
            </div>
            {mcResult?.normalized_png_b64 ? (
              <div
                onClick={() => setZoomNormalizedOpen(true)}
                title="Nhấp để phóng to ảnh chuẩn hóa 256×256"
                className="rounded-lg bg-slate-950 p-3 flex justify-center cursor-zoom-in hover:ring-2 hover:ring-cyan-500 transition"
              >
                <img
                  src={`data:image/png;base64,${mcResult.normalized_png_b64}`}
                  alt={`Chuẩn hóa 256x256 ${session.level}`}
                  className="max-h-[270px] w-auto rounded object-contain"
                />
              </div>
            ) : (
              <div className="rounded-lg bg-slate-950 text-slate-400 text-xs py-14 text-center">
                Chạy "Tính MC diện tích & chuẩn hóa" để tạo ảnh 256×256.
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Thử nghiệm Dò ứng viên LoG (Bright Blobs)
                </h3>
                <p className="text-[11px] text-slate-500">
                  Sàn min_sigma = {formatDecimal(floorMm, 2)} mm (= max khoảng cách pixel mặt phẳng).
                </p>
              </div>
              <div className="flex items-center gap-2.5">
                <label className="flex items-center gap-1.5 text-xs font-medium text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showBlobCircles}
                    disabled={candidates.length === 0}
                    onChange={(e) => onToggleShowBlobCircles(e.target.checked)}
                    className="accent-cyan-700"
                  />
                  <span>Hiện vòng LoG</span>
                </label>
                {candidates.length > 0 && onSwitchToEditTab && (
                  <button
                    type="button"
                    onClick={onSwitchToEditTab}
                    className="text-xs font-semibold text-cyan-700 hover:text-cyan-900 underline underline-offset-2 cursor-pointer"
                  >
                    Xem lớp phủ (Tab 1) →
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[11px] font-medium text-slate-700 mb-1">
                  Min sigma (mm)
                </label>
                <input
                  type="number"
                  min={floorMm}
                  max={50}
                  step={0.1}
                  value={minSigma}
                  onChange={(e) => setMinSigma(Math.max(floorMm, Number(e.target.value)))}
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-700 mb-1">
                  Max sigma (mm)
                </label>
                <input
                  type="number"
                  min={minSigma}
                  max={100}
                  step={0.5}
                  value={maxSigma}
                  onChange={(e) => setMaxSigma(Number(e.target.value))}
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-700 mb-1">
                  Ngưỡng (0–1)
                </label>
                <input
                  type="number"
                  min={0.005}
                  max={1}
                  step={0.005}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs font-mono"
                />
              </div>
            </div>

            <button
              type="button"
              disabled={blobsBusy}
              onClick={() =>
                onRunBlobs({
                  min_sigma_mm: Math.max(floorMm, minSigma),
                  max_sigma_mm: Math.max(minSigma, maxSigma),
                  threshold,
                })
              }
              className="w-full rounded-lg bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 px-3 py-2 text-xs font-semibold text-white cursor-pointer"
            >
              {blobsBusy ? 'Đang dò ứng viên LoG...' : 'Tìm ứng viên LoG'}
            </button>

            {candidates.length > 0 ? (
              <div>
                <label className="block text-[11px] font-medium text-slate-700 mb-1">
                  Ứng viên tìm thấy ({candidates.length})
                </label>
                <select
                  value={selectedBlobIdx}
                  onChange={(e) => onSelectBlobIdx(Number(e.target.value))}
                  className="w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono"
                >
                  {candidates.map((c, idx) => (
                    <option key={idx} value={idx}>
                      #{idx + 1} · r={c.display_radius_mm.toFixed(1)}mm · (
                      {c.centre_xy_mm[0].toFixed(1)}, {c.centre_xy_mm[1].toFixed(1)}) · resp=
                      {c.response.toFixed(3)}
                    </option>
                  ))}
                </select>
              </div>
            ) : detection ? (
              <div className="text-xs text-slate-500">
                Không tìm thấy ứng viên nào đạt ngưỡng trên mặt phẳng hiện tại.
              </div>
            ) : null}
          </div>
        </section>
      </div>

      {/* Full Geometric Feature Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-bold text-slate-900">
          Bảng Đặc trưng Hình thái Hình học trên Vùng Gốc ({session.level})
        </h3>
        {features ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5 text-xs">
            {[
              { k: 'Diện tích mask', v: fmt(features.area_mm2, 2, ' mm²') },
              { k: 'Số pixel', v: formatInteger(features.pixel_count) },
              { k: 'Thành phần liên thông', v: formatInteger(features.component_count) },
              { k: 'Fill ratio', v: fmt(features.fill_ratio, 3) },
              { k: 'Solidity', v: fmt(features.solidity, 3) },
              { k: 'Tỷ lệ Cao / Rộng', v: fmt(features.height_width_ratio, 3) },
              { k: 'Trục lớn Ellipse', v: fmt(features.ellipse?.major_length_mm, 2, ' mm') },
              { k: 'Trục nhỏ Ellipse', v: fmt(features.ellipse?.minor_length_mm, 2, ' mm') },
              { k: 'Tỷ lệ trục Ellipse', v: fmt(features.ellipse?.axis_ratio, 2) },
              { k: 'Góc Ellipse', v: fmt(features.ellipse?.angle_deg, 1, '°') },
              {
                k: 'Tâm khối (x, y)',
                v: `${formatDecimal(features.centroid_xy_mm[0], 1)}, ${formatDecimal(features.centroid_xy_mm[1], 1)} mm`,
              },
              {
                k: 'Cảnh báo vùng',
                v: features.warnings.length > 0 ? features.warnings.join(', ') : 'Không có',
              },
            ].map((item) => (
              <div
                key={item.k}
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2"
              >
                <div className="text-[11px] text-slate-500">{item.k}</div>
                <div className="font-mono font-bold text-slate-900 mt-0.5 break-words">
                  {item.v}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-500">Chưa có vùng mask thân đốt hợp lệ.</div>
        )}
      </section>

      {zoomNormalizedOpen && mcResult?.normalized_png_b64 && (
        <div
          onClick={() => setZoomNormalizedOpen(false)}
          className="fixed inset-0 z-50 bg-slate-950/90 flex flex-col items-center justify-center p-4"
        >
          <div className="w-full max-w-2xl flex justify-between items-center mb-2 text-white">
            <span className="text-xs font-semibold">
              Vùng thân đốt chuẩn hóa 256×256 · {session.level}
            </span>
            <button
              type="button"
              onClick={() => setZoomNormalizedOpen(false)}
              className="rounded-lg bg-slate-800 hover:bg-slate-700 px-3 py-1.5 text-xs font-semibold text-white cursor-pointer"
            >
              Đóng (Esc)
            </button>
          </div>
          <img
            src={`data:image/png;base64,${mcResult.normalized_png_b64}`}
            alt={`Phóng to chuẩn hóa 256x256 ${session.level}`}
            onClick={(e) => e.stopPropagation()}
            className="max-h-[82vh] max-w-full object-contain rounded-lg border border-slate-700"
          />
        </div>
      )}
    </div>
  );
}
