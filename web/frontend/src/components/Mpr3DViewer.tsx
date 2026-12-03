import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ApiError, fetchMprMetadata, fetchMprSlice } from '../api/client';
import type {
  LocalizedVertebraInfo,
  MprAxis,
  MprMetadata,
  MprSliceData,
} from '../types/diagnosis';

export interface MprFocusTarget {
  level: string;
  indexZyx: [number, number, number];
  nonce: number;
}

interface Mpr3DViewerProps {
  jobId: string;
  initialFocusLevel?: string;
  activeLevel?: string | null;
  focusTarget?: MprFocusTarget | null;
  fallbackPreviewUrl?: string | null;
  onMetadataLoaded?: (metadata: MprMetadata) => void;
  onVertebraSelect?: (level: string) => void;
  onOpenStaticZoom?: () => void;
}

interface VertebraMarker {
  level: string;
  col: number;
  row: number;
  inPlane: boolean;
  indexZyx: [number, number, number];
  rgb: [number, number, number];
}

interface PositionedCallout {
  marker: VertebraMarker;
  anchorX: number;
  anchorY: number;
  labelY: number;
  edgeX: number;
  elbowX: number;
  side: 'left' | 'right';
}

function distributeVerticalPositions(
  anchorsY: number[],
  lower: number,
  upper: number,
  preferredGap = 16,
): number[] {
  if (anchorsY.length === 0) return [];
  const gap = Math.min(preferredGap, (upper - lower) / Math.max(anchorsY.length, 1));
  const low = lower + gap * 0.5;
  const high = Math.max(low, upper - gap * 0.5);
  const pos = anchorsY.map((y) => Math.max(low, Math.min(high, y)));
  for (let i = 1; i < pos.length; i += 1) {
    pos[i] = Math.max(pos[i], pos[i - 1] + gap);
  }
  if (pos[pos.length - 1] > high) {
    pos[pos.length - 1] = high;
    for (let i = pos.length - 2; i >= 0; i -= 1) {
      pos[i] = Math.min(pos[i], pos[i + 1] - gap);
    }
  }
  return pos;
}

export const VERTEBRA_TAB20_RGB: [number, number, number][] = [
  [31, 119, 180],
  [174, 199, 232],
  [255, 127, 14],
  [255, 187, 120],
  [44, 160, 44],
  [152, 223, 138],
  [214, 39, 40],
  [255, 152, 150],
  [148, 103, 189],
  [197, 176, 213],
  [140, 86, 75],
  [196, 156, 148],
  [227, 119, 194],
  [247, 182, 210],
  [127, 127, 127],
  [199, 199, 199],
  [188, 189, 34],
  [219, 219, 141],
  [23, 190, 207],
  [158, 218, 229],
];

const MAX_CACHED_SLICES = 96;

interface SliceViewportProps {
  axis: MprAxis;
  title: string;
  subtitle: string;
  slice: MprSliceData | null;
  sliceIndex: number;
  maxIndex: number;
  loading: boolean;
  crosshairCol: number;
  crosshairRow: number;
  wl: number;
  ww: number;
  showMask: boolean;
  maskOpacity: number;
  showNames?: boolean;
  labelSide?: 'left' | 'right';
  vertebraMarkers?: VertebraMarker[];
  activeLevel?: string | null;
  hoveredLevel?: string | null;
  onHoverLevel?: (level: string | null) => void;
  onSelectMarker?: (marker: VertebraMarker) => void;
  onIndexChange: (nextIndex: number) => void;
  onCanvasPick: (col: number, row: number) => void;
}

function SliceViewport({
  axis,
  title,
  subtitle,
  slice,
  sliceIndex,
  maxIndex,
  loading,
  crosshairCol,
  crosshairRow,
  wl,
  ww,
  showMask,
  maskOpacity,
  showNames = false,
  labelSide = 'right',
  vertebraMarkers = [],
  activeLevel = null,
  hoveredLevel = null,
  onHoverLevel,
  onSelectMarker,
  onIndexChange,
  onCanvasPick,
}: SliceViewportProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const wheelAccumRef = useRef(0);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 320, h: 300 });

  useEffect(() => {
    const el = stageRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 0 && rect.height > 0) {
        setStageSize({ w: rect.width, h: rect.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return undefined;
    const onWheelNative = (e: WheelEvent) => {
      e.preventDefault();
      wheelAccumRef.current += e.deltaY;
      if (Math.abs(wheelAccumRef.current) < 25) return;
      const step = wheelAccumRef.current > 0 ? 1 : -1;
      wheelAccumRef.current = 0;
      const next = Math.max(0, Math.min(maxIndex, sliceIndex + step));
      if (next !== sliceIndex) onIndexChange(next);
    };
    el.addEventListener('wheel', onWheelNative, { passive: false });
    return () => el.removeEventListener('wheel', onWheelNative);
  }, [maxIndex, sliceIndex, onIndexChange]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !slice) return;
    if (canvas.width !== slice.width || canvas.height !== slice.height) {
      canvas.width = slice.width;
      canvas.height = slice.height;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(slice.width, slice.height);
    const out = imgData.data;
    const { ctHu, mask } = slice;
    const nPixels = slice.width * slice.height;
    const safeWw = Math.max(1, ww);
    const minHu = wl - safeWw * 0.5;
    const invWw = 255 / safeWw;
    const alpha = Math.max(0, Math.min(1, maskOpacity));
    const invAlpha = 1 - alpha;

    for (let i = 0; i < nPixels; i += 1) {
      const hu = ctHu[i];
      let g = (hu - minHu) * invWw;
      if (g < 0) g = 0;
      else if (g > 255) g = 255;
      const gray = g | 0;

      const p = i * 4;
      const labelId = showMask && mask ? mask[i] : 0;
      if (labelId > 0) {
        const rgb = VERTEBRA_TAB20_RGB[(labelId - 1) % VERTEBRA_TAB20_RGB.length];
        out[p] = (gray * invAlpha + rgb[0] * alpha) | 0;
        out[p + 1] = (gray * invAlpha + rgb[1] * alpha) | 0;
        out[p + 2] = (gray * invAlpha + rgb[2] * alpha) | 0;
      } else {
        out[p] = gray;
        out[p + 1] = gray;
        out[p + 2] = gray;
      }
      out[p + 3] = 255;
    }

    ctx.putImageData(imgData, 0, 0);
  }, [slice, wl, ww, showMask, maskOpacity]);

  const handlePointer = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!slice) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const col = Math.max(
      0,
      Math.min(
        slice.width - 1,
        Math.round(((e.clientX - rect.left) / rect.width) * (slice.width - 1)),
      ),
    );
    const row = Math.max(
      0,
      Math.min(
        slice.height - 1,
        Math.round(((e.clientY - rect.top) / rect.height) * (slice.height - 1)),
      ),
    );
    onCanvasPick(col, row);
  };

  const hasSideLabels = showNames && axis !== 'axial' && vertebraMarkers.length > 0;
  const gutterPx = hasSideLabels ? Math.min(54, Math.max(40, Math.round(stageSize.w * 0.16))) : 0;
  const padX = 8;
  const padY = 8;
  const reserveLeft = hasSideLabels && labelSide === 'left' ? gutterPx : padX;
  const reserveRight = hasSideLabels && labelSide === 'right' ? gutterPx : padX;

  const availW = Math.max(40, stageSize.w - reserveLeft - reserveRight);
  const availH = Math.max(40, stageSize.h - padY * 2);

  let boxWidth = availW;
  let boxHeight = availH;
  if (slice && slice.width > 0 && slice.height > 0 && slice.spacingYMm > 0) {
    const physRatio = (slice.width * slice.spacingXMm) / (slice.height * slice.spacingYMm);
    if (availW / Math.max(1, availH) > physRatio) {
      boxHeight = availH;
      boxWidth = Math.max(1, Math.round(boxHeight * physRatio));
    } else {
      boxWidth = availW;
      boxHeight = Math.max(1, Math.round(boxWidth / physRatio));
    }
  }

  const offsetX = reserveLeft + Math.max(0, Math.round((availW - boxWidth) * 0.5));
  const offsetY = padY + Math.max(0, Math.round((availH - boxHeight) * 0.5));

  const safeW = slice?.width || 1;
  const safeH = slice?.height || 1;
  const clampedCol = Math.max(0, Math.min(safeW - 1, crosshairCol));
  const clampedRow = Math.max(0, Math.min(safeH - 1, crosshairRow));

  const orientLabels =
    axis === 'sagittal'
      ? { top: 'S', bottom: 'I', left: 'A', right: 'P' }
      : axis === 'coronal'
      ? { top: 'S', bottom: 'I', left: 'R', right: 'L' }
      : { top: 'A', bottom: 'P', left: 'R', right: 'L' };

  const callouts = useMemo<PositionedCallout[]>(() => {
    if (!hasSideLabels || !slice) return [];
    const sorted = vertebraMarkers
      .map((marker) => ({
        marker,
        anchorX: offsetX + (marker.col / Math.max(1, safeW - 1)) * boxWidth,
        anchorY: offsetY + (marker.row / Math.max(1, safeH - 1)) * boxHeight,
      }))
      .sort((a, b) => a.anchorY - b.anchorY);

    const distributedY = distributeVerticalPositions(
      sorted.map((item) => item.anchorY),
      12,
      Math.max(24, stageSize.h - 12),
      16,
    );

    const labelGap = 12;
    return sorted.map((item, idx) => {
      const labelY = distributedY[idx];
      if (labelSide === 'right') {
        const edgeX = Math.min(stageSize.w - 34, offsetX + boxWidth + labelGap);
        const elbowX = Math.max(offsetX + boxWidth + 3, edgeX - 5);
        return {
          ...item,
          labelY,
          edgeX,
          elbowX,
          side: 'right',
        };
      }
      const edgeX = Math.max(34, offsetX - labelGap);
      const elbowX = Math.min(offsetX - 3, edgeX + 5);
      return {
        ...item,
        labelY,
        edgeX,
        elbowX,
        side: 'left',
      };
    });
  }, [
    hasSideLabels,
    slice,
    vertebraMarkers,
    offsetX,
    offsetY,
    boxWidth,
    boxHeight,
    safeW,
    safeH,
    stageSize.w,
    stageSize.h,
    labelSide,
  ]);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 flex flex-col overflow-hidden">
      <div className="flex items-center justify-between px-3 py-2 border-b border-slate-800 bg-slate-900/90 text-xs">
        <div>
          <span className="font-semibold text-white">{title}</span>
          <span className="ml-2 text-[11px] text-slate-400">{subtitle}</span>
        </div>
        <span className="font-mono text-[11px] text-cyan-300">
          {sliceIndex + 1} / {maxIndex + 1}
        </span>
      </div>

      <div
        ref={stageRef}
        className="relative h-[300px] bg-black select-none overflow-hidden"
      >
        {slice ? (
          <>
            <div
              onClick={handlePointer}
              onMouseMove={(e) => {
                if (e.buttons === 1) handlePointer(e);
              }}
              style={{
                left: `${offsetX}px`,
                top: `${offsetY}px`,
                width: `${boxWidth}px`,
                height: `${boxHeight}px`,
              }}
              className="absolute cursor-crosshair"
            >
              <canvas
                ref={canvasRef}
                className="w-full h-full block rounded-xs"
              />
              <svg
                viewBox={`0 0 ${safeW} ${safeH}`}
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 w-full h-full"
              >
                <line
                  x1={clampedCol + 0.5}
                  y1={0}
                  x2={clampedCol + 0.5}
                  y2={safeH}
                  stroke="rgba(34, 211, 238, 0.72)"
                  strokeWidth={Math.max(1, safeW * 0.004)}
                />
                <line
                  x1={0}
                  y1={clampedRow + 0.5}
                  x2={safeW}
                  y2={clampedRow + 0.5}
                  stroke="rgba(34, 211, 238, 0.72)"
                  strokeWidth={Math.max(1, safeH * 0.004)}
                />
              </svg>
            </div>

            {callouts.length > 0 && (
              <>
                <svg
                  width={stageSize.w}
                  height={stageSize.h}
                  viewBox={`0 0 ${stageSize.w} ${stageSize.h}`}
                  className="pointer-events-none absolute inset-0 w-full h-full"
                >
                  {callouts.map((c) => {
                    const isFocused =
                      hoveredLevel === c.marker.level || activeLevel === c.marker.level;
                    const color = `rgb(${c.marker.rgb[0]}, ${c.marker.rgb[1]}, ${c.marker.rgb[2]})`;
                    const inPlane = c.marker.inPlane;
                    const strokeOpacity = isFocused ? 1 : inPlane ? 0.75 : 0.38;
                    const strokeWidth = isFocused ? 1.8 : 1;
                    return (
                      <g key={`${axis}-line-${c.marker.level}`}>
                        <polyline
                          fill="none"
                          stroke={color}
                          strokeWidth={strokeWidth}
                          strokeOpacity={strokeOpacity}
                          strokeDasharray={inPlane ? undefined : '2 2'}
                          points={`${c.anchorX.toFixed(1)},${c.anchorY.toFixed(1)} ${c.elbowX.toFixed(1)},${c.labelY.toFixed(1)} ${c.edgeX.toFixed(1)},${c.labelY.toFixed(1)}`}
                        />
                        <circle
                          cx={c.anchorX}
                          cy={c.anchorY}
                          r={isFocused ? 3.2 : 2.5}
                          fill={color}
                          fillOpacity={isFocused ? 1 : inPlane ? 0.9 : 0.45}
                          stroke="#020617"
                          strokeWidth={0.8}
                        />
                      </g>
                    );
                  })}
                </svg>

                {callouts.map((c) => {
                  const isFocused =
                    hoveredLevel === c.marker.level || activeLevel === c.marker.level;
                  const inPlane = c.marker.inPlane;
                  const [r, g, b] = c.marker.rgb;
                  return (
                    <button
                      key={`${axis}-tag-${c.marker.level}`}
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectMarker?.(c.marker);
                      }}
                      onMouseEnter={() => onHoverLevel?.(c.marker.level)}
                      onMouseLeave={() => onHoverLevel?.(null)}
                      style={{
                        top: `${c.labelY}px`,
                        left: c.side === 'right' ? `${c.edgeX}px` : undefined,
                        right: c.side === 'left' ? `${stageSize.w - c.edgeX}px` : undefined,
                        opacity: isFocused ? 1 : inPlane ? 1 : 0.55,
                        backgroundColor: isFocused
                          ? `rgb(${r}, ${g}, ${b})`
                          : `rgba(${r}, ${g}, ${b}, 0.22)`,
                        borderColor: `rgba(${r}, ${g}, ${b}, ${isFocused ? 1 : 0.85})`,
                      }}
                      title={
                        inPlane
                          ? `Nhảy crosshair tới ${c.marker.level}`
                          : `${c.marker.level} (nằm lệch lát cắt hiện tại — bấm để nhảy tới)`
                      }
                      className={`absolute -translate-y-1/2 rounded border px-1.5 py-0 text-[10px] leading-[14px] font-bold transition cursor-pointer hover:opacity-100 ${
                        isFocused ? 'text-slate-950 shadow-sm z-10' : 'text-white hover:brightness-125'
                      }`}
                    >
                      {c.marker.level}
                    </button>
                  );
                })}
              </>
            )}

            {/* Anatomical Orientation Indicators */}
            <span className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 text-[10px] font-mono font-semibold text-slate-400/75">
              {orientLabels.top}
            </span>
            <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 text-[10px] font-mono font-semibold text-slate-400/75">
              {orientLabels.bottom}
            </span>
            <span
              className={`pointer-events-none absolute ${
                hasSideLabels && labelSide === 'left'
                  ? 'top-1.5 left-1.5'
                  : 'top-1/2 -translate-y-1/2 left-1.5'
              } text-[10px] font-mono font-semibold text-slate-400/75`}
            >
              {orientLabels.left}
            </span>
            <span
              className={`pointer-events-none absolute ${
                hasSideLabels && labelSide === 'right'
                  ? 'bottom-1.5 right-1.5'
                  : 'top-1/2 -translate-y-1/2 right-1.5'
              } text-[10px] font-mono font-semibold text-slate-400/75`}
            >
              {orientLabels.right}
            </span>
          </>
        ) : (
          <div className="h-full w-full flex items-center justify-center text-xs text-slate-400">
            {loading ? 'Đang tải lát cắt CT...' : 'Chưa có dữ liệu lát cắt.'}
          </div>
        )}
        {loading && slice && (
          <span
            className={`pointer-events-none absolute top-2 ${
              hasSideLabels && labelSide === 'right' ? 'left-2' : 'right-2'
            } rounded bg-slate-900/80 px-1.5 py-0.5 text-[10px] text-cyan-300`}
          >
            Đang nạp...
          </span>
        )}
      </div>

      <div className="px-3 py-2 bg-slate-900/80 border-t border-slate-800 flex items-center gap-2">
        <input
          type="range"
          min={0}
          max={Math.max(0, maxIndex)}
          value={sliceIndex}
          aria-label={`Thanh trượt lát cắt ${axis}`}
          onChange={(e) => onIndexChange(Number(e.target.value))}
          className="w-full accent-cyan-400 cursor-pointer"
        />
      </div>
    </div>
  );
}

export function Mpr3DViewer({
  jobId,
  initialFocusLevel,
  activeLevel = null,
  focusTarget,
  fallbackPreviewUrl,
  onMetadataLoaded,
  onVertebraSelect,
  onOpenStaticZoom,
}: Mpr3DViewerProps) {
  const [viewMode, setViewMode] = useState<'3d' | 'static'>('3d');
  const [metadata, setMetadata] = useState<MprMetadata | null>(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [metaError, setMetaError] = useState<string | null>(null);

  const [coords, setCoords] = useState<{ z: number; y: number; x: number }>({
    z: 0,
    y: 0,
    x: 0,
  });

  const [wl, setWl] = useState(400);
  const [ww, setWw] = useState(1800);
  const [showMask, setShowMask] = useState(true);
  const [showNames, setShowNames] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(0.32);
  const [hoveredLevel, setHoveredLevel] = useState<string | null>(null);

  const [slices, setSlices] = useState<Record<MprAxis, MprSliceData | null>>({
    axial: null,
    sagittal: null,
    coronal: null,
  });
  const [sliceLoading, setSliceLoading] = useState<Record<MprAxis, boolean>>({
    axial: false,
    sagittal: false,
    coronal: false,
  });

  const cacheRef = useRef<Map<string, MprSliceData>>(new Map());
  const abortRef = useRef<Record<MprAxis, AbortController | null>>({
    axial: null,
    sagittal: null,
    coronal: null,
  });

  const putCache = useCallback((key: string, val: MprSliceData) => {
    const map = cacheRef.current;
    if (map.has(key)) {
      map.delete(key);
    }
    map.set(key, val);
    while (map.size > MAX_CACHED_SLICES) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) break;
      map.delete(oldestKey);
    }
  }, []);

  // Load 3D metadata whenever job changes
  useEffect(() => {
    let active = true;
    cacheRef.current.clear();
    setSlices({ axial: null, sagittal: null, coronal: null });
    setMetaLoading(true);
    setMetaError(null);
    setViewMode('3d');

    fetchMprMetadata(jobId)
      .then((meta) => {
        if (!active) return;
        setMetadata(meta);
        onMetadataLoaded?.(meta);

        const [zDim, yDim, xDim] = meta.shape_zyx;
        const focusVert =
          (initialFocusLevel
            ? meta.vertebrae.find((v) => v.level === initialFocusLevel)
            : undefined) ||
          meta.vertebrae[Math.floor(meta.vertebrae.length / 2)];
        if (focusVert?.display_index_zyx) {
          const [fz, fy, fx] = focusVert.display_index_zyx;
          setCoords({
            z: Math.max(0, Math.min(zDim - 1, fz)),
            y: Math.max(0, Math.min(yDim - 1, fy)),
            x: Math.max(0, Math.min(xDim - 1, fx)),
          });
        } else {
          setCoords({
            z: Math.floor(zDim / 2),
            y: Math.floor(yDim / 2),
            x: Math.floor(xDim / 2),
          });
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        const msg =
          err instanceof ApiError && err.status === 404
            ? 'Phiên này chỉ có ảnh xem trước tĩnh (không lưu volume 3D).'
            : err instanceof Error
            ? err.message
            : 'Không tải được dữ liệu MPR 3D.';
        setMetaError(msg);
        if (fallbackPreviewUrl) {
          setViewMode('static');
        }
      })
      .finally(() => {
        if (active) setMetaLoading(false);
      });

    return () => {
      active = false;
      (Object.keys(abortRef.current) as MprAxis[]).forEach((ax) => {
        abortRef.current[ax]?.abort();
        abortRef.current[ax] = null;
      });
    };
  }, [jobId]);

  // Apply external jump-to-vertebra request
  useEffect(() => {
    if (!focusTarget || !metadata) return;
    const [zDim, yDim, xDim] = metadata.shape_zyx;
    const [fz, fy, fx] = focusTarget.indexZyx;
    setViewMode('3d');
    setCoords({
      z: Math.max(0, Math.min(zDim - 1, fz)),
      y: Math.max(0, Math.min(yDim - 1, fy)),
      x: Math.max(0, Math.min(xDim - 1, fx)),
    });
  }, [focusTarget, metadata]);

  const requestSlice = useCallback(
    (axis: MprAxis, index: number) => {
      const key = `${jobId}:${axis}:${index}`;
      const cached = cacheRef.current.get(key);
      if (cached) {
        // Refresh LRU order
        cacheRef.current.delete(key);
        cacheRef.current.set(key, cached);
        setSlices((prev) => (prev[axis] === cached ? prev : { ...prev, [axis]: cached }));
        setSliceLoading((prev) => (prev[axis] ? { ...prev, [axis]: false } : prev));
        return;
      }

      abortRef.current[axis]?.abort();
      const controller = new AbortController();
      abortRef.current[axis] = controller;
      setSliceLoading((prev) => ({ ...prev, [axis]: true }));

      fetchMprSlice(jobId, axis, index, controller.signal)
        .then((data) => {
          putCache(key, data);
          setSlices((prev) => ({ ...prev, [axis]: data }));
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return;
        })
        .finally(() => {
          if (abortRef.current[axis] === controller) {
            abortRef.current[axis] = null;
            setSliceLoading((prev) => ({ ...prev, [axis]: false }));
          }
        });
    },
    [jobId, putCache],
  );

  // Sync each plane when its coordinate changes (small debounce on slider scrub)
  useEffect(() => {
    if (!metadata || viewMode !== '3d') return undefined;
    const key = `${jobId}:axial:${coords.z}`;
    if (cacheRef.current.has(key)) {
      requestSlice('axial', coords.z);
      return undefined;
    }
    const timer = window.setTimeout(() => requestSlice('axial', coords.z), 35);
    return () => window.clearTimeout(timer);
  }, [jobId, metadata, viewMode, coords.z, requestSlice]);

  useEffect(() => {
    if (!metadata || viewMode !== '3d') return undefined;
    const key = `${jobId}:sagittal:${coords.x}`;
    if (cacheRef.current.has(key)) {
      requestSlice('sagittal', coords.x);
      return undefined;
    }
    const timer = window.setTimeout(() => requestSlice('sagittal', coords.x), 35);
    return () => window.clearTimeout(timer);
  }, [jobId, metadata, viewMode, coords.x, requestSlice]);

  useEffect(() => {
    if (!metadata || viewMode !== '3d') return undefined;
    const key = `${jobId}:coronal:${coords.y}`;
    if (cacheRef.current.has(key)) {
      requestSlice('coronal', coords.y);
      return undefined;
    }
    const timer = window.setTimeout(() => requestSlice('coronal', coords.y), 35);
    return () => window.clearTimeout(timer);
  }, [jobId, metadata, viewMode, coords.y, requestSlice]);

  const [zDim, yDim, xDim] = metadata?.shape_zyx || [1, 1, 1];

  // Read HU + vertebra label directly under synchronized crosshair
  const crosshairInfo = useMemo(() => {
    const axSlice = slices.axial;
    if (!axSlice) return null;
    const offset = coords.y * axSlice.width + coords.x;
    if (offset < 0 || offset >= axSlice.ctHu.length) return null;
    const hu = axSlice.ctHu[offset];
    const lblId = axSlice.mask ? axSlice.mask[offset] : 0;
    const lblName =
      lblId > 0 && metadata?.label_map ? metadata.label_map[String(lblId)] || `Nhãn ${lblId}` : null;
    return { hu, lblName };
  }, [slices.axial, coords.x, coords.y, metadata]);

  // Project all C1-S1 vertebrae callouts onto sagittal/coronal (muted dashed style when off-plane)
  const sagittalMarkers = useMemo<VertebraMarker[]>(() => {
    if (!showNames || !metadata) return [];
    return metadata.vertebrae
      .filter((v): v is LocalizedVertebraInfo & { display_index_zyx: [number, number, number] } =>
        Boolean(v.display_index_zyx),
      )
      .map((v) => ({
        level: v.level,
        col: v.display_index_zyx[1],
        row: zDim - 1 - v.display_index_zyx[0],
        inPlane: Math.abs(v.display_index_zyx[2] - coords.x) <= 22,
        indexZyx: v.display_index_zyx,
        rgb: VERTEBRA_TAB20_RGB[(v.label_id - 1) % VERTEBRA_TAB20_RGB.length],
      }));
  }, [showNames, metadata, coords.x, zDim]);

  const coronalMarkers = useMemo<VertebraMarker[]>(() => {
    if (!showNames || !metadata) return [];
    return metadata.vertebrae
      .filter((v): v is LocalizedVertebraInfo & { display_index_zyx: [number, number, number] } =>
        Boolean(v.display_index_zyx),
      )
      .map((v) => ({
        level: v.level,
        col: v.display_index_zyx[2],
        row: zDim - 1 - v.display_index_zyx[0],
        inPlane: Math.abs(v.display_index_zyx[1] - coords.y) <= 22,
        indexZyx: v.display_index_zyx,
        rgb: VERTEBRA_TAB20_RGB[(v.label_id - 1) % VERTEBRA_TAB20_RGB.length],
      }));
  }, [showNames, metadata, coords.y, zDim]);

  const handleSelectMarker = useCallback(
    (marker: VertebraMarker) => {
      const [fz, fy, fx] = marker.indexZyx;
      setCoords({
        z: Math.max(0, Math.min(zDim - 1, fz)),
        y: Math.max(0, Math.min(yDim - 1, fy)),
        x: Math.max(0, Math.min(xDim - 1, fx)),
      });
      onVertebraSelect?.(marker.level);
    },
    [zDim, yDim, xDim, onVertebraSelect],
  );

  const focusedLevel = activeLevel || focusTarget?.level || initialFocusLevel || null;

  return (
    <section className="rounded-xl border border-slate-200 bg-white overflow-hidden shadow-sm">
      {/* Header & Mode Switch */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-950 text-white border-b border-slate-800">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-xs font-semibold tracking-wide">
            Trình xem CT 3D Đa mặt phẳng (MPR Tương tác)
          </span>
          {metadata && viewMode === '3d' && (
            <span className="text-[11px] font-mono text-slate-300">
              [{coords.x}, {coords.y}, {coords.z}]
              {crosshairInfo && (
                <>
                  {' '}
                  · <strong className="text-cyan-300">{crosshairInfo.hu} HU</strong>
                  {crosshairInfo.lblName && (
                    <span className="ml-1.5 rounded bg-emerald-700/80 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                      {crosshairInfo.lblName}
                    </span>
                  )}
                </>
              )}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {viewMode === 'static' && metadata && (
            <button
              type="button"
              onClick={() => setViewMode('3d')}
              className="rounded bg-cyan-600 hover:bg-cyan-500 px-2.5 py-1 text-[11px] font-medium text-white transition cursor-pointer"
            >
              MPR 3D (3 mặt phẳng)
            </button>
          )}
          {fallbackPreviewUrl && onOpenStaticZoom && (
            <button
              type="button"
              onClick={onOpenStaticZoom}
              className="rounded bg-slate-800 hover:bg-slate-700 px-2.5 py-1 text-[11px] font-medium text-cyan-300 transition cursor-pointer"
            >
              Xem ảnh tổng hợp 2D
            </button>
          )}
        </div>
      </div>

      {viewMode === '3d' ? (
        metaLoading ? (
          <div className="bg-slate-950 text-slate-300 text-xs py-20 text-center">
            Đang khởi tạo không gian CT 3D MPR...
          </div>
        ) : metaError || !metadata ? (
          <div className="bg-slate-950 text-amber-300 text-xs py-12 px-4 text-center">
            {metaError || 'Không thể tải không gian MPR 3D.'}
          </div>
        ) : (
          <div className="bg-slate-950 p-3 space-y-3">
            {/* Client-side WL/WW & Overlay Controls */}
            <div className="rounded-lg border border-slate-800 bg-slate-900/90 px-3 py-2 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-200">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] text-slate-400">Cửa sổ HU:</span>
                <button
                  type="button"
                  onClick={() => {
                    setWl(400);
                    setWw(1800);
                  }}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium cursor-pointer ${
                    wl === 400 && ww === 1800
                      ? 'bg-cyan-700 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  Xương (400/1800)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setWl(50);
                    setWw(350);
                  }}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium cursor-pointer ${
                    wl === 50 && ww === 350
                      ? 'bg-cyan-700 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  Mô mềm (50/350)
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-1.5 text-[11px]">
                  <span className="text-slate-400">WL {wl}</span>
                  <input
                    type="range"
                    min={-200}
                    max={1200}
                    step={10}
                    value={wl}
                    onChange={(e) => setWl(Number(e.target.value))}
                    className="w-20 accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="flex items-center gap-1.5 text-[11px]">
                  <span className="text-slate-400">WW {ww}</span>
                  <input
                    type="range"
                    min={100}
                    max={3500}
                    step={25}
                    value={ww}
                    onChange={(e) => setWw(Number(e.target.value))}
                    className="w-20 accent-cyan-400 cursor-pointer"
                  />
                </label>
                {metadata.has_mask && (
                  <>
                    <label className="flex items-center gap-1.5 text-[11px] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showMask}
                        onChange={(e) => setShowMask(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      <span>Hiện mask đốt sống</span>
                    </label>
                    <label className="flex items-center gap-1.5 text-[11px] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showNames}
                        onChange={(e) => setShowNames(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      <span>Hiện tên đốt</span>
                    </label>
                    {showMask && (
                      <label className="flex items-center gap-1.5 text-[11px]">
                        <span className="text-slate-400">
                          Đậm {Math.round(maskOpacity * 100)}%
                        </span>
                        <input
                          type="range"
                          min={0.1}
                          max={0.8}
                          step={0.05}
                          value={maskOpacity}
                          onChange={(e) => setMaskOpacity(Number(e.target.value))}
                          className="w-16 accent-cyan-400 cursor-pointer"
                        />
                      </label>
                    )}
                  </>
                )}
              </div>
            </div>

            {/* 3 Synchronized MPR Planes */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <SliceViewport
                axis="sagittal"
                title="Sagittal (Mặt dọc giữa)"
                subtitle="S–I / A–P"
                slice={slices.sagittal}
                sliceIndex={coords.x}
                maxIndex={Math.max(0, xDim - 1)}
                loading={sliceLoading.sagittal}
                crosshairCol={coords.y}
                crosshairRow={Math.max(0, zDim - 1 - coords.z)}
                wl={wl}
                ww={ww}
                showMask={showMask}
                maskOpacity={maskOpacity}
                showNames={showNames}
                labelSide="right"
                vertebraMarkers={sagittalMarkers}
                activeLevel={focusedLevel}
                hoveredLevel={hoveredLevel}
                onHoverLevel={setHoveredLevel}
                onSelectMarker={handleSelectMarker}
                onIndexChange={(nextX) => setCoords((prev) => ({ ...prev, x: nextX }))}
                onCanvasPick={(colY, rowFlippedZ) =>
                  setCoords((prev) => ({
                    ...prev,
                    y: Math.max(0, Math.min(yDim - 1, colY)),
                    z: Math.max(0, Math.min(zDim - 1, zDim - 1 - rowFlippedZ)),
                  }))
                }
              />

              <SliceViewport
                axis="coronal"
                title="Coronal (Mặt trán)"
                subtitle="S–I / R–L"
                slice={slices.coronal}
                sliceIndex={coords.y}
                maxIndex={Math.max(0, yDim - 1)}
                loading={sliceLoading.coronal}
                crosshairCol={coords.x}
                crosshairRow={Math.max(0, zDim - 1 - coords.z)}
                wl={wl}
                ww={ww}
                showMask={showMask}
                maskOpacity={maskOpacity}
                showNames={showNames}
                labelSide="left"
                vertebraMarkers={coronalMarkers}
                activeLevel={focusedLevel}
                hoveredLevel={hoveredLevel}
                onHoverLevel={setHoveredLevel}
                onSelectMarker={handleSelectMarker}
                onIndexChange={(nextY) => setCoords((prev) => ({ ...prev, y: nextY }))}
                onCanvasPick={(colX, rowFlippedZ) =>
                  setCoords((prev) => ({
                    ...prev,
                    x: Math.max(0, Math.min(xDim - 1, colX)),
                    z: Math.max(0, Math.min(zDim - 1, zDim - 1 - rowFlippedZ)),
                  }))
                }
              />

              <SliceViewport
                axis="axial"
                title="Axial (Cắt ngang)"
                subtitle="A–P / R–L"
                slice={slices.axial}
                sliceIndex={coords.z}
                maxIndex={Math.max(0, zDim - 1)}
                loading={sliceLoading.axial}
                crosshairCol={coords.x}
                crosshairRow={coords.y}
                wl={wl}
                ww={ww}
                showMask={showMask}
                maskOpacity={maskOpacity}
                onIndexChange={(nextZ) => setCoords((prev) => ({ ...prev, z: nextZ }))}
                onCanvasPick={(colX, rowY) =>
                  setCoords((prev) => ({
                    ...prev,
                    x: Math.max(0, Math.min(xDim - 1, colX)),
                    y: Math.max(0, Math.min(yDim - 1, rowY)),
                  }))
                }
              />
            </div>

            <div className="text-[11px] text-slate-400 flex flex-wrap items-center justify-between gap-2 px-1">
              <span>
                Mẹo: Nhấp hoặc kéo chuột trên bất kỳ lát cắt để đồng bộ crosshair 3 chiều; cuộn chuột để đổi lát nhanh.
              </span>
              <span>
                Kích thước voxel: {metadata.spacing_xyz_mm.map((v) => v.toFixed(2)).join(' × ')} mm
              </span>
            </div>
          </div>
        )
      ) : (
        <div className="bg-slate-950 flex items-center justify-center min-h-[260px] p-3">
          {fallbackPreviewUrl ? (
            <img
              src={fallbackPreviewUrl}
              alt="MPR Sagittal Spine Overlay"
              onClick={onOpenStaticZoom}
              className="max-h-[420px] w-auto object-contain rounded cursor-zoom-in"
            />
          ) : (
            <div className="text-xs text-slate-400 text-center px-4">
              Không có ảnh xem trước MPR cho phiên này.
            </div>
          )}
        </div>
      )}
    </section>
  );
}
