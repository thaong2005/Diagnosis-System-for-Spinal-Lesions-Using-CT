import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  autoPopulateBodySession,
  decodeBase64Int16,
  decodeBase64Uint8,
  detectBodyBlobs,
  downloadBodyExportZip,
  encodeUint8ToBase64,
  fetchBodySession,
  measureBodyMc,
  recomputeBodySession,
  updateBodyPlane,
} from '../api/client';
import type {
  BodyLevelSummary,
  BodyMcResult,
  BodySessionPayload,
  DiagnosisResult,
} from '../types/diagnosis';
import { BodyAdvancedTab } from './BodyAdvancedTab';
import {
  formatAiMode,
  formatDecimal,
  getMetricTone,
  getToneClasses,
} from '../utils/clinicalFormat';

interface BodyReviewEditorProps {
  jobId: string;
  initialLevel: string;
  onDiagnosisUpdated: (updated: DiagnosisResult) => void;
  onClose: () => void;
}

type ToolMode = 'view' | 'brush' | 'poly_add' | 'poly_remove' | 'place_landmarks';

interface UndoSnapshot {
  mask: Uint8Array;
  landmarks: [number, number][];
}

const MAX_UNDO_STEPS = 20;
const LANDMARK_NAMES_SHORT = ['AS', 'AI', 'MS', 'MI', 'PS', 'PI'] as const;
const LANDMARK_NAMES_VI = [
  'Trước – trên (AS)',
  'Trước – dưới (AI)',
  'Giữa – trên (MS)',
  'Giữa – dưới (MI)',
  'Sau – trên (PS)',
  'Sau – dưới (PI)',
] as const;
const LANDMARK_COLORS = ['#06d6a0', '#118ab2', '#ffd166', '#f78c6b', '#ef476f', '#b5179e'] as const;

const DOCTOR_CLASS_OPTIONS = [
  { value: '', label: 'Theo gợi ý AI' },
  { value: 'Normal', label: 'Normal — Không gãy' },
  { value: 'A0', label: 'A0' },
  { value: 'A1', label: 'A1 — Lún chêm nhẹ' },
  { value: 'A2', label: 'A2 — Chẻ thân đốt' },
  { value: 'A3', label: 'A3 — Vỡ không hoàn toàn' },
  { value: 'A4', label: 'A4 — Vỡ nát hoàn toàn' },
  { value: 'B1', label: 'B1' },
  { value: 'B2', label: 'B2 — Tổn thương PLC' },
  { value: 'B3', label: 'B3 — Ưỡn quá mức' },
  { value: 'C', label: 'C — Gãy trật mất vững' },
];

function severityDotColor(cls: string): string {
  const u = cls.toUpperCase();
  if (u.includes('THAM CHIẾU') || u.includes('NGOÀI VÙNG') || u.includes('CHƯA ĐẶT')) {
    return 'bg-slate-400';
  }
  if (u === 'C' || u.startsWith('B3') || u.startsWith('B2') || u.startsWith('A4')) {
    return 'bg-red-500';
  }
  if (u.startsWith('A3') || u.startsWith('A2') || u.startsWith('B1')) {
    return 'bg-orange-500';
  }
  if (u.startsWith('A1')) return 'bg-amber-400';
  return 'bg-emerald-500';
}

function severityBadgeClass(cls: string): string {
  const u = cls.toUpperCase();
  if (u.includes('THAM CHIẾU') || u.includes('NGOÀI VÙNG') || u.includes('CHƯA')) {
    return 'bg-slate-500 text-white border-slate-600';
  }
  if (u === 'C' || u.startsWith('B3') || u.startsWith('B2') || u.startsWith('A4')) {
    return 'bg-red-600 text-white border-red-700';
  }
  if (u.startsWith('A3') || u.startsWith('A2') || u.startsWith('B1')) {
    return 'bg-orange-500 text-white border-orange-600';
  }
  if (u.startsWith('A1')) return 'bg-amber-500 text-white border-amber-600';
  return 'bg-emerald-600 text-white border-emerald-700';
}

function fmtNum(val: number | undefined | null, digits = 2, suffix = ''): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return `${formatDecimal(val, digits)}${suffix}`;
}

function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function BodyReviewEditor({
  jobId,
  initialLevel,
  onDiagnosisUpdated,
  onClose,
}: BodyReviewEditorProps) {
  const [currentLevel, setCurrentLevel] = useState<string>(initialLevel);
  const [session, setSession] = useState<BodySessionPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string>('Sẵn sàng chỉnh sửa vùng thân đốt.');

  const [activeTab, setActiveTab] = useState<'edit' | 'advanced'>('edit');
  const [toolMode, setToolMode] = useState<ToolMode>('view');
  const [brushRadiusMm, setBrushRadiusMm] = useState<number>(2.0);
  const [wl, setWl] = useState<number>(400);
  const [ww, setWw] = useState<number>(1800);

  // Layer toggles & quick hide (H / Space)
  const [showHint, setShowHint] = useState<boolean>(true);
  const [showLandmarks, setShowLandmarks] = useState<boolean>(true);
  const [showRetropulsion, setShowRetropulsion] = useState<boolean>(true);
  const [hideOverlaysQuick, setHideOverlaysQuick] = useState<boolean>(false);
  const [rightNormalizedView, setRightNormalizedView] = useState<boolean>(false);

  // Plane controls
  const [planeOpen, setPlaneOpen] = useState<boolean>(false);
  const [offsetMm, setOffsetMm] = useState<number>(0);
  const [yawDeg, setYawDeg] = useState<number>(0);
  const [tiltDeg, setTiltDeg] = useState<number>(0);
  const [autoPopulateOnPlane, setAutoPopulateOnPlane] = useState<boolean>(true);

  // Advanced tab state
  const [mcResult, setMcResult] = useState<BodyMcResult | null>(null);
  const [mcBusy, setMcBusy] = useState<boolean>(false);
  const [blobsBusy, setBlobsBusy] = useState<boolean>(false);
  const [showMcPoints, setShowMcPoints] = useState<boolean>(true);
  const [showBlobCircles, setShowBlobCircles] = useState<boolean>(true);
  const [selectedBlobIdx, setSelectedBlobIdx] = useState<number>(0);
  const [exportBusy, setExportBusy] = useState<boolean>(false);

  // Decoded pixel buffers + client interactive state
  const ctRef = useRef<Int16Array>(new Int16Array(0));
  const validRef = useRef<Uint8Array>(new Uint8Array(0));
  const hintRef = useRef<Uint8Array>(new Uint8Array(0));
  const maskRef = useRef<Uint8Array>(new Uint8Array(0));
  const [landmarksState, setLandmarksState] = useState<[number, number][]>([]);
  const landmarksRef = useRef<[number, number][]>([]);
  const [undoCount, setUndoCount] = useState<number>(0);
  const undoStackRef = useRef<UndoSnapshot[]>([]);
  const [renderTick, setRenderTick] = useState<number>(0);

  // Interactive drawing refs
  const leftStageRef = useRef<HTMLDivElement | null>(null);
  const rightStageRef = useRef<HTMLDivElement | null>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 420, h: 380 });

  const draggingLmRef = useRef<number | null>(null);
  const dragInitialSnapshotRef = useRef<UndoSnapshot | null>(null);
  const paintingRef = useRef<boolean>(false);
  const brushModeEraseRef = useRef<boolean>(false);
  const lastBrushMmRef = useRef<[number, number] | null>(null);
  const [hoverCanvasPt, setHoverCanvasPt] = useState<{ cx: number; cy: number } | null>(null);
  const [polyPts, setPolyPts] = useState<[number, number][]>([]);
  const [placedLandmarks, setPlacedLandmarks] = useState<[number, number][]>([]);

  const applyServerPayload = useCallback(
    (payload: BodySessionPayload, resetHistory = false) => {
      ctRef.current = decodeBase64Int16(payload.ct_b64);
      validRef.current = decodeBase64Uint8(payload.valid_b64);
      hintRef.current = decodeBase64Uint8(payload.hint_b64);
      maskRef.current = decodeBase64Uint8(payload.mask_b64);
      const nextLm = payload.landmarks.map((p): [number, number] => [p[0], p[1]]);
      landmarksRef.current = nextLm;
      setLandmarksState(nextLm);
      setSession(payload);
      setOffsetMm(Number(payload.plane_controls?.offset_mm ?? 0));
      setYawDeg(Number(payload.plane_controls?.yaw_deg ?? 0));
      setTiltDeg(Number(payload.plane_controls?.tilt_deg ?? 0));
      if (resetHistory) {
        undoStackRef.current = [];
        setUndoCount(0);
        setMcResult(null);
        setPolyPts([]);
        setPlacedLandmarks([]);
      }
      if (payload.diagnosis && payload.diagnosis.ranked_vertebrae?.length > 0) {
        onDiagnosisUpdated(payload.diagnosis);
      }
      setRenderTick((t) => t + 1);
    },
    [onDiagnosisUpdated],
  );

  // Fetch session when jobId or currentLevel changes
  useEffect(() => {
    let active = true;
    setLoading(true);
    setErrorMsg(null);
    setStatusMsg(`Đang tải phiên đo ${currentLevel}...`);
    fetchBodySession(jobId, currentLevel)
      .then((payload) => {
        if (!active) return;
        applyServerPayload(payload, true);
        setStatusMsg(`Đang mở ${payload.level} · Nhấp hoặc kéo để chỉnh vùng thân đốt & 6 mốc.`);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : 'Không tải được dữ liệu đốt sống.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [jobId, currentLevel, applyServerPayload]);

  // Keep canvas stage aspect ratio crisp using ResizeObserver
  useEffect(() => {
    const el = leftStageRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 0 && rect.height > 0) {
        setStageSize({ w: rect.width, h: rect.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [session?.level, activeTab]);

  const shapeH = session?.shape_hw[0] || 1;
  const shapeW = session?.shape_hw[1] || 1;
  const sx = session?.spacing_xy_mm[0] || 1;
  const sy = session?.spacing_xy_mm[1] || 1;

  const pushUndoSnapshot = useCallback((snap: UndoSnapshot) => {
    const stack = undoStackRef.current;
    stack.push(snap);
    if (stack.length > MAX_UNDO_STEPS) {
      stack.shift();
    }
    setUndoCount(stack.length);
  }, []);

  const syncRecompute = useCallback(
    async (opts: {
      mask?: Uint8Array;
      landmarks?: [number, number][];
      age_group?: 'unspecified' | 'adult' | 'pediatric';
      reviewed?: boolean;
      doctor_confirmed_class?: string | null;
      statusText?: string;
    }) => {
      setBusy(true);
      setErrorMsg(null);
      try {
        const body: Parameters<typeof recomputeBodySession>[2] = {};
        if (opts.mask !== undefined) {
          body.mask_b64 = encodeUint8ToBase64(opts.mask);
        }
        if (opts.landmarks !== undefined) {
          body.landmarks = opts.landmarks;
        }
        if (opts.age_group !== undefined) body.age_group = opts.age_group;
        if (opts.reviewed !== undefined) body.reviewed = opts.reviewed;
        if ('doctor_confirmed_class' in opts) {
          body.doctor_confirmed_class = opts.doctor_confirmed_class;
        }

        const updated = await recomputeBodySession(jobId, currentLevel, body);
        applyServerPayload(updated, false);
        setStatusMsg(opts.statusText || `Đã cập nhật phân loại AO Spine cho ${currentLevel}.`);
      } catch (err: unknown) {
        setErrorMsg(err instanceof Error ? err.message : 'Lỗi tính lại AO Spine.');
      } finally {
        setBusy(false);
      }
    },
    [jobId, currentLevel, applyServerPayload],
  );

  const handleUndo = useCallback(() => {
    const stack = undoStackRef.current;
    if (stack.length === 0 || busy) return;
    const prev = stack.pop()!;
    setUndoCount(stack.length);
    maskRef.current = new Uint8Array(prev.mask);
    const prevLm = prev.landmarks.map((p): [number, number] => [p[0], p[1]]);
    landmarksRef.current = prevLm;
    setLandmarksState(prevLm);
    setRenderTick((t) => t + 1);
    void syncRecompute({
      mask: maskRef.current,
      landmarks: prevLm,
      statusText: `Đã hoàn tác 1 bước (${stack.length} bước còn lại).`,
    });
  }, [busy, syncRecompute]);

  // Global keyboard shortcuts (Ctrl+Z, H, Space, Esc, Enter)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'SELECT' ||
          target.tagName === 'TEXTAREA')
      ) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
        return;
      }
      if (e.key === 'h' || e.key === 'H' || e.key === ' ') {
        e.preventDefault();
        setHideOverlaysQuick((prev) => !prev);
        return;
      }
      if (e.key === 'Escape') {
        setPolyPts([]);
        setPlacedLandmarks([]);
        setToolMode('view');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo]);

  // Paint both canvases (left interactive + right clean reference CT)
  useEffect(() => {
    if (!session) return;
    const ct = ctRef.current;
    const mask = maskRef.current;
    const hint = hintRef.current;
    const valid = validRef.current;
    if (ct.length !== shapeH * shapeW) return;

    const safeWw = Math.max(1, ww);
    const minHu = wl - safeWw * 0.5;
    const invWw = 255 / safeWw;

    const drawPlaneCanvas = (canvas: HTMLCanvasElement | null, withOverlay: boolean) => {
      if (!canvas) return;
      if (canvas.width !== shapeW || canvas.height !== shapeH) {
        canvas.width = shapeW;
        canvas.height = shapeH;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const img = ctx.createImageData(shapeW, shapeH);
      const out = img.data;

      for (let cy = 0; cy < shapeH; cy += 1) {
        const row = shapeH - 1 - cy;
        const rowBase = row * shapeW;
        const outRowBase = cy * shapeW;
        for (let cx = 0; cx < shapeW; cx += 1) {
          const idx = rowBase + cx;
          const p = (outRowBase + cx) * 4;
          const inFov = valid[idx] === 1;
          let gray = 0;
          if (inFov) {
            let g = (ct[idx] - minHu) * invWw;
            if (g < 0) g = 0;
            else if (g > 255) g = 255;
            gray = g | 0;
          }

          let r = gray;
          let gCol = gray;
          let b = gray;

          if (withOverlay && !hideOverlaysQuick) {
            if (mask[idx] === 1) {
              const isEdge =
                cx === 0 ||
                cx === shapeW - 1 ||
                row === 0 ||
                row === shapeH - 1 ||
                mask[idx - 1] === 0 ||
                mask[idx + 1] === 0 ||
                mask[idx - shapeW] === 0 ||
                mask[idx + shapeW] === 0;
              if (isEdge) {
                r = 34;
                gCol = 211;
                b = 238;
              } else {
                r = (gray * 0.72 + 34 * 0.28) | 0;
                gCol = (gray * 0.72 + 211 * 0.28) | 0;
                b = (gray * 0.72 + 238 * 0.28) | 0;
              }
            }

            if (showHint && hint[idx] === 1) {
              const isHintEdge =
                cx === 0 ||
                cx === shapeW - 1 ||
                row === 0 ||
                row === shapeH - 1 ||
                hint[idx - 1] === 0 ||
                hint[idx + 1] === 0 ||
                hint[idx - shapeW] === 0 ||
                hint[idx + shapeW] === 0;
              if (isHintEdge && (cx + cy) % 4 < 2) {
                r = 52;
                gCol = 211;
                b = 153;
              }
            }
          }

          out[p] = r;
          out[p + 1] = gCol;
          out[p + 2] = b;
          out[p + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    };

    drawPlaneCanvas(leftCanvasRef.current, true);
    if (!rightNormalizedView) {
      drawPlaneCanvas(rightCanvasRef.current, false);
    }
  }, [
    session,
    shapeH,
    shapeW,
    wl,
    ww,
    showHint,
    hideOverlaysQuick,
    rightNormalizedView,
    renderTick,
    activeTab,
  ]);

  // Compute physical aspect ratio display box
  const { boxWidth, boxHeight } = useMemo(() => {
    const physRatio = (shapeW * sx) / Math.max(1e-6, shapeH * sy);
    if (stageSize.w / Math.max(1, stageSize.h) > physRatio) {
      const h = stageSize.h;
      return { boxWidth: Math.max(1, Math.round(h * physRatio)), boxHeight: h };
    }
    const w = stageSize.w;
    return { boxWidth: w, boxHeight: Math.max(1, Math.round(w / physRatio)) };
  }, [stageSize, shapeW, shapeH, sx, sy]);

  const clientToCanvas = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const cx = Math.max(0, Math.min(shapeW - 1, ((e.clientX - rect.left) / Math.max(1, rect.width)) * (shapeW - 1)));
    const cy = Math.max(0, Math.min(shapeH - 1, ((e.clientY - rect.top) / Math.max(1, rect.height)) * (shapeH - 1)));
    return {
      cx,
      cy,
      xMm: cx * sx,
      yMm: (shapeH - 1 - cy) * sy,
    };
  };

  const paintBrushLine = (fromMm: [number, number], toMm: [number, number], erase: boolean) => {
    const mask = maskRef.current;
    const valid = validRef.current;
    const rMm = Math.max(0.5, brushRadiusMm);
    const rSq = rMm * rMm;
    const dist = Math.hypot(toMm[0] - fromMm[0], toMm[1] - fromMm[1]);
    const stepMm = Math.max(0.15, Math.min(sx, sy) * 0.45);
    const steps = Math.max(1, Math.ceil(dist / stepMm));

    for (let s = 0; s <= steps; s += 1) {
      const t = steps === 0 ? 1 : s / steps;
      const mx = fromMm[0] + (toMm[0] - fromMm[0]) * t;
      const my = fromMm[1] + (toMm[1] - fromMm[1]) * t;

      const minC = Math.max(0, Math.floor((mx - rMm) / sx));
      const maxC = Math.min(shapeW - 1, Math.ceil((mx + rMm) / sx));
      const minR = Math.max(0, Math.floor((my - rMm) / sy));
      const maxR = Math.min(shapeH - 1, Math.ceil((my + rMm) / sy));

      for (let row = minR; row <= maxR; row += 1) {
        const pyMm = row * sy;
        const dy = pyMm - my;
        const rowBase = row * shapeW;
        for (let col = minC; col <= maxC; col += 1) {
          const pxMm = col * sx;
          const dx = pxMm - mx;
          if (dx * dx + dy * dy <= rSq) {
            const idx = rowBase + col;
            if (valid[idx] === 1) {
              mask[idx] = erase ? 0 : 1;
            }
          }
        }
      }
    }
    setRenderTick((v) => v + 1);
  };

  const commitPolygon = (vertices: [number, number][], isRemove: boolean) => {
    if (vertices.length < 3 || busy) {
      setPolyPts([]);
      return;
    }
    pushUndoSnapshot({
      mask: new Uint8Array(maskRef.current),
      landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
    });

    const mask = maskRef.current;
    const valid = validRef.current;
    const xs = vertices.map((p) => p[0]);
    const ys = vertices.map((p) => p[1]);
    const minC = Math.max(0, Math.floor(Math.min(...xs) / sx));
    const maxC = Math.min(shapeW - 1, Math.ceil(Math.max(...xs) / sx));
    const minR = Math.max(0, Math.floor(Math.min(...ys) / sy));
    const maxR = Math.min(shapeH - 1, Math.ceil(Math.max(...ys) / sy));

    for (let row = minR; row <= maxR; row += 1) {
      const pyMm = row * sy;
      const rowBase = row * shapeW;
      for (let col = minC; col <= maxC; col += 1) {
        const idx = rowBase + col;
        if (valid[idx] !== 1) continue;
        if (pointInPolygon(col * sx, pyMm, vertices)) {
          mask[idx] = isRemove ? 0 : 1;
        }
      }
    }
    setPolyPts([]);
    setRenderTick((t) => t + 1);
    void syncRecompute({
      mask,
      statusText: isRemove
        ? 'Đã trừ vùng đa giác khỏi thân đốt và tính lại AO Spine.'
        : 'Đã thêm vùng đa giác vào thân đốt và tính lại AO Spine.',
    });
  };

  const handleStageMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!session || busy) return;
    const pt = clientToCanvas(e);
    setHoverCanvasPt({ cx: pt.cx, cy: pt.cy });

    if (toolMode === 'place_landmarks') {
      if (e.button !== 0) return;
      const next = [...placedLandmarks, [pt.xMm, pt.yMm] as [number, number]];
      if (next.length >= 6) {
        pushUndoSnapshot({
          mask: new Uint8Array(maskRef.current),
          landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
        });
        const six = next.slice(0, 6);
        landmarksRef.current = six;
        setLandmarksState(six);
        setPlacedLandmarks([]);
        setToolMode('view');
        void syncRecompute({ landmarks: six, statusText: 'Đã đặt đủ 6 mốc chiều cao và tính lại AO Spine.' });
      } else {
        setPlacedLandmarks(next);
      }
      return;
    }

    if (toolMode === 'poly_add' || toolMode === 'poly_remove') {
      if (e.button !== 0) return;
      if (polyPts.length >= 3) {
        const firstCx = polyPts[0][0] / sx;
        const firstCy = shapeH - 1 - polyPts[0][1] / sy;
        const distPx =
          Math.hypot(
            ((pt.cx - firstCx) / Math.max(1, shapeW - 1)) * boxWidth,
            ((pt.cy - firstCy) / Math.max(1, shapeH - 1)) * boxHeight,
          );
        if (distPx < 11) {
          commitPolygon(polyPts, toolMode === 'poly_remove');
          return;
        }
      }
      setPolyPts((prev) => [...prev, [pt.xMm, pt.yMm]]);
      return;
    }

    if (toolMode === 'brush') {
      const isErase = e.button === 2 || e.altKey;
      if (e.button !== 0 && e.button !== 2) return;
      dragInitialSnapshotRef.current = {
        mask: new Uint8Array(maskRef.current),
        landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
      };
      paintingRef.current = true;
      brushModeEraseRef.current = isErase;
      lastBrushMmRef.current = [pt.xMm, pt.yMm];
      paintBrushLine([pt.xMm, pt.yMm], [pt.xMm, pt.yMm], isErase);
      return;
    }

    // toolMode === 'view': hit-test 6 landmarks for dragging
    if (e.button === 0 && landmarksRef.current.length > 0 && showLandmarks && !hideOverlaysQuick) {
      let hitIdx = -1;
      let bestDist = 16;
      landmarksRef.current.forEach((lm, idx) => {
        const lcx = lm[0] / sx;
        const lcy = shapeH - 1 - lm[1] / sy;
        const distPx = Math.hypot(
          ((pt.cx - lcx) / Math.max(1, shapeW - 1)) * boxWidth,
          ((pt.cy - lcy) / Math.max(1, shapeH - 1)) * boxHeight,
        );
        if (distPx < bestDist) {
          bestDist = distPx;
          hitIdx = idx;
        }
      });
      if (hitIdx >= 0) {
        dragInitialSnapshotRef.current = {
          mask: new Uint8Array(maskRef.current),
          landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
        };
        draggingLmRef.current = hitIdx;
      }
    }
  };

  const handleStageMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!session) return;
    const pt = clientToCanvas(e);
    setHoverCanvasPt({ cx: pt.cx, cy: pt.cy });

    if (paintingRef.current && toolMode === 'brush') {
      const prevMm = lastBrushMmRef.current || [pt.xMm, pt.yMm];
      paintBrushLine(prevMm, [pt.xMm, pt.yMm], brushModeEraseRef.current);
      lastBrushMmRef.current = [pt.xMm, pt.yMm];
      return;
    }

    if (draggingLmRef.current !== null && toolMode === 'view') {
      const idx = draggingLmRef.current;
      const next = landmarksRef.current.map((p): [number, number] => [p[0], p[1]]);
      next[idx] = [pt.xMm, pt.yMm];
      landmarksRef.current = next;
      setLandmarksState(next);
    }
  };

  const finishPointerAction = () => {
    if (paintingRef.current) {
      paintingRef.current = false;
      lastBrushMmRef.current = null;
      if (dragInitialSnapshotRef.current) {
        pushUndoSnapshot(dragInitialSnapshotRef.current);
        dragInitialSnapshotRef.current = null;
      }
      void syncRecompute({
        mask: maskRef.current,
        statusText: 'Đã lưu chỉnh sửa cọ vẽ và tính lại AO Spine.',
      });
    }
    if (draggingLmRef.current !== null) {
      draggingLmRef.current = null;
      if (dragInitialSnapshotRef.current) {
        pushUndoSnapshot(dragInitialSnapshotRef.current);
        dragInitialSnapshotRef.current = null;
      }
      void syncRecompute({
        landmarks: landmarksRef.current,
        statusText: 'Đã cập nhật mốc chiều cao và tính lại AO Spine.',
      });
    }
  };

  const handleApplyPlane = async () => {
    if (busy) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const updated = await updateBodyPlane(jobId, currentLevel, {
        offset_mm: offsetMm,
        yaw_deg: yawDeg,
        tilt_deg: tiltDeg,
        auto_populate: autoPopulateOnPlane,
      });
      applyServerPayload(updated, true);
      setStatusMsg(`Đã tái lấy mẫu mặt phẳng mới cho ${currentLevel}.`);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Không cập nhật được mặt phẳng.');
    } finally {
      setBusy(false);
    }
  };

  const handleAutoPopulate = async () => {
    if (busy) return;
    pushUndoSnapshot({
      mask: new Uint8Array(maskRef.current),
      landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
    });
    setBusy(true);
    setErrorMsg(null);
    try {
      const updated = await autoPopulateBodySession(jobId, currentLevel);
      applyServerPayload(updated, false);
      setStatusMsg(`Đã tự động tách vùng thân đốt và đặt 6 mốc cho ${currentLevel}.`);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Không thể tự động tách vùng.');
    } finally {
      setBusy(false);
    }
  };

  const handleRunMc = async (samples: number, seed: number) => {
    setMcBusy(true);
    setErrorMsg(null);
    try {
      const res = await measureBodyMc(jobId, currentLevel, { samples, seed });
      setMcResult(res);
      setStatusMsg(`Hoàn tất đo Monte Carlo ${samples.toLocaleString()} điểm cho ${currentLevel}.`);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Lỗi đo diện tích Monte Carlo.');
    } finally {
      setMcBusy(false);
    }
  };

  const handleRunBlobs = async (params: {
    min_sigma_mm: number;
    max_sigma_mm: number;
    threshold: number;
  }) => {
    setBlobsBusy(true);
    setErrorMsg(null);
    try {
      const res = await detectBodyBlobs(jobId, currentLevel, params);
      setSession((prev) => (prev ? { ...prev, candidates: res.detection } : prev));
      setSelectedBlobIdx(0);
      setShowBlobCircles(true);
      setStatusMsg(
        `Đã tìm thấy ${res.detection.candidates.length} ứng viên LoG trên ${currentLevel}.`,
      );
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Lỗi dò ứng viên LoG.');
    } finally {
      setBlobsBusy(false);
    }
  };

  const handleExportZip = async () => {
    setExportBusy(true);
    setErrorMsg(null);
    try {
      const { blob, filename } = await downloadBodyExportZip(
        jobId,
        currentLevel,
        mcResult?.sampling_config?.samples || session?.sampling_config?.samples,
        mcResult?.sampling_config?.seed ?? session?.sampling_config?.seed,
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setStatusMsg(`Đã tải gói kết quả ${filename}.`);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Không thể xuất gói ZIP.');
    } finally {
      setExportBusy(false);
    }
  };

  const levelsList: BodyLevelSummary[] = session?.available_levels || [];
  const currentIdx = levelsList.findIndex((item) => item.level === currentLevel);
  const ao = session?.aospine;
  const rawM = ao?.raw_metrics || {};
  const protoRes = ao?.fusion_diagnostics?.prototype_result;
  const displayClass = session?.doctor_confirmed_class || ao?.predicted_class || 'Normal';
  const candidates = session?.candidates?.candidates || [];

  const toSvgCoord = (ptMm: [number, number]): [number, number] => [
    ptMm[0] / sx,
    shapeH - 1 - ptMm[1] / sy,
  ];

  if (loading && !session) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center text-sm text-slate-600 shadow-sm">
        Đang khởi tạo trình đo & chỉnh thân đốt cho {currentLevel}...
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Top Level Navigator & Header */}
      <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 cursor-pointer"
          >
            ← Quay lại tổng quan ca
          </button>
          <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setActiveTab('edit')}
              className={`rounded-md px-3 py-1 text-xs font-semibold cursor-pointer ${
                activeTab === 'edit' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              1. Chỉnh sửa & Phân loại AO Spine
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('advanced')}
              className={`rounded-md px-3 py-1 text-xs font-semibold cursor-pointer ${
                activeTab === 'advanced' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              2. Phân tích nâng cao (MC & LoG)
            </button>
          </div>
        </div>

        {/* Multi-Level Switcher */}
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5">
          <button
            type="button"
            disabled={busy || currentIdx <= 0}
            onClick={() => currentIdx > 0 && setCurrentLevel(levelsList[currentIdx - 1].level)}
            className="rounded border border-slate-200 bg-slate-50 hover:bg-slate-100 disabled:opacity-40 px-2 py-1 text-xs font-bold cursor-pointer shrink-0"
            title="Đốt sống phía trên"
          >
            ◀
          </button>
          {levelsList.map((item) => {
            const active = item.level === currentLevel;
            const clsShown = item.doctor_confirmed_class || item.predicted_class;
            const isRef =
              item.ai_mode === 'anatomical_reference' || !item.is_target_aospine;
            return (
              <button
                key={item.level}
                type="button"
                disabled={busy}
                onClick={() => setCurrentLevel(item.level)}
                title={
                  isRef
                    ? `${item.level}: Mốc tham chiếu giải phẫu`
                    : `${item.level}: ${clsShown}`
                }
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold transition cursor-pointer shrink-0 ${
                  active
                    ? 'border-cyan-600 bg-cyan-700 text-white ring-1 ring-cyan-500'
                    : item.reviewed
                    ? 'border-emerald-300 bg-emerald-50 text-emerald-900 hover:bg-emerald-100'
                    : isRef
                    ? 'border-slate-200 bg-slate-50 text-slate-500 opacity-75 hover:opacity-100'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    isRef ? 'bg-slate-400' : severityDotColor(clsShown)
                  }`}
                />
                <span>{item.level}</span>
                {item.reviewed && <span className="text-[10px]">✓</span>}
              </button>
            );
          })}
          <button
            type="button"
            disabled={busy || currentIdx < 0 || currentIdx >= levelsList.length - 1}
            onClick={() =>
              currentIdx >= 0 &&
              currentIdx < levelsList.length - 1 &&
              setCurrentLevel(levelsList[currentIdx + 1].level)
            }
            className="rounded border border-slate-200 bg-slate-50 hover:bg-slate-100 disabled:opacity-40 px-2 py-1 text-xs font-bold cursor-pointer shrink-0"
            title="Đốt sống phía dưới"
          >
            ▶
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 flex items-center justify-between gap-3">
          <span>
            <strong>Cảnh báo:</strong> {errorMsg}
          </span>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="font-semibold text-rose-700 cursor-pointer"
          >
            Đóng
          </button>
        </div>
      )}

      {session && activeTab === 'advanced' ? (
        <BodyAdvancedTab
          key={`${session.job_id}-${session.level}`}
          session={session}
          mcResult={mcResult}
          mcBusy={mcBusy}
          blobsBusy={blobsBusy}
          showMcPoints={showMcPoints}
          showBlobCircles={showBlobCircles}
          selectedBlobIdx={selectedBlobIdx}
          onToggleShowMcPoints={setShowMcPoints}
          onToggleShowBlobCircles={setShowBlobCircles}
          onSelectBlobIdx={setSelectedBlobIdx}
          onSwitchToEditTab={() => setActiveTab('edit')}
          onRunMc={(s, sd) => void handleRunMc(s, sd)}
          onRunBlobs={(p) => void handleRunBlobs(p)}
        />
      ) : session ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          {/* Left Compact Control Panel */}
          <div className="xl:col-span-4 space-y-4">
            {/* AO Spine Real-Time Summary */}
            <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-[11px] font-semibold text-cyan-700 uppercase">
                    Phân loại AO Spine · {formatAiMode(ao?.ai_mode || ao?.fusion_diagnostics?.ai_mode, session.level)}
                  </div>
                  <div className="text-base font-bold text-slate-900">
                    Đốt {session.level} {ao?.rank ? `· Hạng #${ao.rank}` : ''}
                  </div>
                </div>
                <span
                  className={`rounded-md border px-2.5 py-1 text-xs font-bold ${severityBadgeClass(
                    displayClass,
                  )}`}
                >
                  {displayClass}
                  {ao?.confidence ? ` · ${(ao.confidence * 100).toFixed(0)}%` : ''}
                </span>
              </div>

              {session.patient_summary && (
                <div
                  className={`rounded-lg px-3 py-2 text-xs border ${
                    session.patient_summary.has_surgical_instability
                      ? 'bg-red-50 border-red-200 text-red-900'
                      : 'bg-slate-50 border-slate-200 text-slate-700'
                  }`}
                >
                  <strong>Toàn cột sống:</strong> Top-1{' '}
                  <strong>
                    {session.patient_summary.primary_lesion_level} ·{' '}
                    {session.patient_summary.primary_aospine_class}
                  </strong>
                </div>
              )}

              <div className="grid grid-cols-3 gap-2 text-xs">
                {[
                  {
                    key: 'delta_posterior_mm',
                    label: 'Δ_post (mm)',
                    rawVal: session.retropulsion?.delta_posterior_mm,
                    disp: fmtNum(session.retropulsion?.delta_posterior_mm, 2),
                  },
                  {
                    key: 'isp_ratio',
                    label: 'ISP ratio',
                    rawVal: rawM.isp_ratio,
                    disp: fmtNum(rawM.isp_ratio, 2),
                  },
                  {
                    key: 'translation_mm',
                    label: 'Trượt (mm)',
                    rawVal: rawM.translation_mm,
                    disp: fmtNum(rawM.translation_mm, 2),
                  },
                  {
                    key: 'ha_hp_ratio',
                    label: 'Ha / Hp',
                    rawVal: session.heights?.anterior_posterior_ratio ?? rawM.ha_hp_ratio,
                    disp: fmtNum(session.heights?.anterior_posterior_ratio ?? rawM.ha_hp_ratio, 2),
                  },
                  {
                    key: 'hm_hp_ratio',
                    label: 'Hm / Hp',
                    rawVal: session.heights?.middle_posterior_ratio ?? rawM.hm_hp_ratio,
                    disp: fmtNum(session.heights?.middle_posterior_ratio ?? rawM.hm_hp_ratio, 2),
                  },
                ].map((m) => {
                  const ev = getMetricTone(m.key, m.rawVal, session.level);
                  const cls = getToneClasses(ev.tone);
                  return (
                    <div
                      key={m.key}
                      title={ev.hint}
                      className={`rounded border p-2 ${cls.box}`}
                    >
                      <div className="text-[10px] text-slate-600">{m.label}</div>
                      <div className={`font-mono font-bold ${cls.value}`}>{m.disp}</div>
                      {ev.hint && (
                        <div className={`text-[9px] leading-tight mt-0.5 ${cls.hint}`}>
                          {ev.hint}
                        </div>
                      )}
                    </div>
                  );
                })}
                <div className="rounded bg-slate-50 border border-slate-200 p-2">
                  <div className="text-[10px] text-slate-500">Mẫu chuẩn</div>
                  <div className="font-mono font-bold text-slate-900">
                    {protoRes?.p_anomaly !== undefined
                      ? `${Math.round(protoRes.p_anomaly * 100)}%`
                      : 'N/A'}
                  </div>
                </div>
              </div>

              {session.heights ? (
                <div className="grid grid-cols-3 gap-2 text-[11px] text-slate-600 pt-1">
                  <div>
                    Ha: <strong className="font-mono">{session.heights.anterior_mm.toFixed(1)}mm</strong>
                  </div>
                  <div>
                    Hm: <strong className="font-mono">{session.heights.middle_mm.toFixed(1)}mm</strong>
                  </div>
                  <div>
                    Hp: <strong className="font-mono">{session.heights.posterior_mm.toFixed(1)}mm</strong>
                  </div>
                </div>
              ) : session.heights_error ? (
                <div className="rounded bg-amber-50 border border-amber-200 px-2.5 py-1.5 text-[11px] text-amber-800">
                  Mốc chiều cao: {session.heights_error}
                </div>
              ) : null}

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Bác sĩ xác nhận đốt {session.level}
                </label>
                <select
                  disabled={busy}
                  value={session.doctor_confirmed_class || ''}
                  onChange={(e) =>
                    void syncRecompute({
                      doctor_confirmed_class: e.target.value || null,
                      statusText: `Đã cập nhật xác nhận bác sĩ cho ${session.level}.`,
                    })
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  {DOCTOR_CLASS_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </div>
            </section>

            {/* Plane & Segmentation Controls */}
            <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
              {/* Collapsible Plane Adjustment */}
              <div className="border border-slate-200 rounded-lg overflow-hidden">
                <button
                  type="button"
                  onClick={() => setPlaneOpen((p) => !p)}
                  className="w-full flex items-center justify-between px-3 py-2 bg-slate-50 hover:bg-slate-100 text-xs font-semibold text-slate-800 cursor-pointer"
                >
                  <span>Điều chỉnh mặt phẳng cắt dọc</span>
                  <span>{planeOpen ? '▾' : '▸'}</span>
                </button>
                {planeOpen && (
                  <div className="p-3 space-y-2.5 border-t border-slate-200 bg-white text-xs">
                    <div className="grid grid-cols-3 gap-2">
                      <label className="block">
                        <span className="text-[11px] text-slate-600">Dịch (mm)</span>
                        <input
                          type="number"
                          min={-80}
                          max={80}
                          step={0.5}
                          value={offsetMm}
                          onChange={(e) => setOffsetMm(Number(e.target.value))}
                          className="mt-0.5 w-full rounded border border-slate-300 px-2 py-1 font-mono"
                        />
                      </label>
                      <label className="block">
                        <span className="text-[11px] text-slate-600">Xoay Yaw (°)</span>
                        <input
                          type="number"
                          min={-45}
                          max={45}
                          step={1}
                          value={yawDeg}
                          onChange={(e) => setYawDeg(Number(e.target.value))}
                          className="mt-0.5 w-full rounded border border-slate-300 px-2 py-1 font-mono"
                        />
                      </label>
                      <label className="block">
                        <span className="text-[11px] text-slate-600">Nghiêng (°)</span>
                        <input
                          type="number"
                          min={-45}
                          max={45}
                          step={1}
                          value={tiltDeg}
                          onChange={(e) => setTiltDeg(Number(e.target.value))}
                          className="mt-0.5 w-full rounded border border-slate-300 px-2 py-1 font-mono"
                        />
                      </label>
                    </div>
                    <label className="flex items-center gap-1.5 text-[11px] text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={autoPopulateOnPlane}
                        onChange={(e) => setAutoPopulateOnPlane(e.target.checked)}
                      />
                      <span>Tự động tách vùng & đặt 6 mốc sau khi đổi mặt phẳng</span>
                    </label>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleApplyPlane()}
                        className="flex-1 rounded bg-cyan-700 hover:bg-cyan-600 px-2.5 py-1.5 text-xs font-semibold text-white cursor-pointer"
                      >
                        Áp dụng
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => {
                          setOffsetMm(Number(session.plane_controls.offset_mm));
                          setYawDeg(Number(session.plane_controls.yaw_deg));
                          setTiltDeg(Number(session.plane_controls.tilt_deg));
                        }}
                        className="rounded border border-slate-300 bg-white hover:bg-slate-50 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
                      >
                        Khôi phục
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <button
                type="button"
                disabled={busy}
                onClick={() => void handleAutoPopulate()}
                className="w-full rounded-lg bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 px-3 py-2 text-xs font-semibold text-white cursor-pointer"
              >
                Tự động tách vùng & đặt 6 mốc
              </button>

              {/* Drawing Tools */}
              <div className="space-y-2">
                <div className="text-[11px] font-semibold text-slate-600 uppercase">
                  Công cụ vẽ & chỉnh sửa
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {[
                    { id: 'view' as ToolMode, label: 'Xem & Kéo 6 mốc' },
                    { id: 'brush' as ToolMode, label: 'Cọ (Trái + / Phải −)' },
                    { id: 'poly_add' as ToolMode, label: 'Đa giác thêm' },
                    { id: 'poly_remove' as ToolMode, label: 'Đa giác xóa' },
                  ].map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        setPolyPts([]);
                        setPlacedLandmarks([]);
                        setToolMode(t.id);
                      }}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold cursor-pointer ${
                        toolMode === t.id
                          ? 'border-cyan-600 bg-cyan-50 text-cyan-900 ring-1 ring-cyan-500'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>

                {toolMode === 'brush' && (
                  <div className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2 flex items-center justify-between gap-3">
                    <span className="text-xs font-medium text-slate-700">
                      Bán kính cọ: <strong>{brushRadiusMm.toFixed(1)} mm</strong>
                    </span>
                    <input
                      type="range"
                      min={0.5}
                      max={10}
                      step={0.5}
                      value={brushRadiusMm}
                      onChange={(e) => setBrushRadiusMm(Number(e.target.value))}
                      className="w-32 accent-cyan-700 cursor-pointer"
                    />
                  </div>
                )}

                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    disabled={busy || undoCount === 0}
                    onClick={handleUndo}
                    className="flex-1 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-40 px-2.5 py-1.5 text-xs font-semibold cursor-pointer"
                  >
                    Hoàn tác · Ctrl+Z ({undoCount})
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setPlacedLandmarks([]);
                      setPolyPts([]);
                      setToolMode('place_landmarks');
                    }}
                    className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold cursor-pointer ${
                      toolMode === 'place_landmarks'
                        ? 'border-amber-500 bg-amber-50 text-amber-900'
                        : 'border-slate-300 bg-white hover:bg-slate-50 text-slate-700'
                    }`}
                  >
                    Đặt lại 6 mốc
                  </button>
                  <button
                    type="button"
                    disabled={busy || landmarksState.length === 0}
                    onClick={() => {
                      pushUndoSnapshot({
                        mask: new Uint8Array(maskRef.current),
                        landmarks: landmarksRef.current.map((p) => [...p] as [number, number]),
                      });
                      landmarksRef.current = [];
                      setLandmarksState([]);
                      void syncRecompute({ landmarks: [], statusText: 'Đã xóa 6 mốc chiều cao.' });
                    }}
                    className="rounded-lg border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-40 px-2.5 py-1.5 text-xs font-medium text-slate-600 cursor-pointer"
                  >
                    Bỏ mốc
                  </button>
                </div>
              </div>

              {/* Age group, Review Approval, Save ZIP */}
              <div className="space-y-2.5 border-t border-slate-100 pt-3">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-xs font-medium text-slate-700">Nhóm tuổi:</label>
                  <select
                    disabled={busy}
                    value={session.age_group}
                    onChange={(e) =>
                      void syncRecompute({
                        age_group: e.target.value as 'unspecified' | 'adult' | 'pediatric',
                        statusText: 'Đã cập nhật nhóm tuổi.',
                      })
                    }
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs"
                  >
                    <option value="adult">Trưởng thành (Adult)</option>
                    <option value="pediatric">Trẻ em (Pediatric)</option>
                    <option value="unspecified">Chưa xác định</option>
                  </select>
                </div>

                <label className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs font-semibold text-emerald-950 cursor-pointer">
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={session.reviewed}
                    onChange={(e) =>
                      void syncRecompute({
                        mask: maskRef.current,
                        landmarks: landmarksRef.current,
                        reviewed: e.target.checked,
                        statusText: e.target.checked
                          ? `Đã xác nhận vùng đo và 6 mốc cho ${session.level}.`
                          : `Đã chuyển ${session.level} về trạng thái nháp.`,
                      })
                    }
                    className="accent-emerald-700"
                  />
                  <span>Xác nhận vùng đo và các mốc ({session.reviewed ? 'Đã duyệt' : 'Nháp'})</span>
                </label>

                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void syncRecompute({
                        mask: maskRef.current,
                        landmarks: landmarksRef.current,
                      })
                    }
                    className="flex-1 rounded-lg border border-cyan-700 bg-cyan-50 hover:bg-cyan-100 px-3 py-2 text-xs font-semibold text-cyan-900 cursor-pointer"
                  >
                    {busy ? 'Đang tính...' : 'Tính lại AO Spine'}
                  </button>
                  <button
                    type="button"
                    disabled={exportBusy}
                    onClick={() => void handleExportZip()}
                    className="flex-1 rounded-lg bg-emerald-700 hover:bg-emerald-600 disabled:bg-slate-300 px-3 py-2 text-xs font-semibold text-white cursor-pointer"
                  >
                    {exportBusy ? 'Đang đóng gói...' : 'Tải gói kết quả (.zip)'}
                  </button>
                </div>
              </div>
            </section>
          </div>

          {/* Right PACS Dual Viewport */}
          <div className="xl:col-span-8 space-y-3">
            {/* Dark PACS Canvas Header & Quick Controls */}
            <div className="rounded-xl border border-slate-800 bg-slate-950 text-slate-200 overflow-hidden shadow-sm">
              <div className="px-3.5 py-2.5 bg-slate-900 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showHint}
                      onChange={(e) => setShowHint(e.target.checked)}
                      className="accent-emerald-400"
                    />
                    <span>Viền đốt</span>
                  </label>
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showLandmarks}
                      onChange={(e) => setShowLandmarks(e.target.checked)}
                      className="accent-cyan-400"
                    />
                    <span>6 mốc</span>
                  </label>
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showRetropulsion}
                      onChange={(e) => setShowRetropulsion(e.target.checked)}
                      className="accent-amber-400"
                    />
                    <span>Ống sống & lồi tường sau</span>
                  </label>
                  <button
                    type="button"
                    onClick={() => setHideOverlaysQuick((v) => !v)}
                    className={`rounded px-2 py-0.5 text-[11px] font-semibold cursor-pointer ${
                      hideOverlaysQuick
                        ? 'bg-amber-500 text-slate-950'
                        : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
                    }`}
                  >
                    So sánh CT gốc (H / Space)
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setWl(400);
                      setWw(1800);
                    }}
                    className={`rounded px-2 py-0.5 text-[11px] cursor-pointer ${
                      wl === 400 && ww === 1800 ? 'bg-cyan-700 text-white' : 'bg-slate-800'
                    }`}
                  >
                    Xương
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setWl(50);
                      setWw(350);
                    }}
                    className={`rounded px-2 py-0.5 text-[11px] cursor-pointer ${
                      wl === 50 && ww === 350 ? 'bg-cyan-700 text-white' : 'bg-slate-800'
                    }`}
                  >
                    Mô mềm
                  </button>
                  <label className="flex items-center gap-1 text-[11px]">
                    <span className="text-slate-400">WL {wl}</span>
                    <input
                      type="range"
                      min={-200}
                      max={1200}
                      step={20}
                      value={wl}
                      onChange={(e) => setWl(Number(e.target.value))}
                      className="w-16 accent-cyan-400 cursor-pointer"
                    />
                  </label>
                  <label className="flex items-center gap-1 text-[11px]">
                    <span className="text-slate-400">WW {ww}</span>
                    <input
                      type="range"
                      min={150}
                      max={3500}
                      step={50}
                      value={ww}
                      onChange={(e) => setWw(Number(e.target.value))}
                      className="w-16 accent-cyan-400 cursor-pointer"
                    />
                  </label>
                </div>
              </div>

              {/* Active Placement Prompt Banner */}
              {(toolMode === 'place_landmarks' || toolMode === 'poly_add' || toolMode === 'poly_remove') && (
                <div className="bg-amber-950/80 border-b border-amber-700/60 px-3.5 py-1.5 text-xs text-amber-200 flex items-center justify-between">
                  {toolMode === 'place_landmarks' ? (
                    <span>
                      Nhấp đặt mốc {placedLandmarks.length + 1}/6:{' '}
                      <strong>{LANDMARK_NAMES_VI[placedLandmarks.length]}</strong> (Esc để hủy)
                    </span>
                  ) : (
                    <span>
                      Đa giác {toolMode === 'poly_add' ? 'thêm' : 'xóa'} ({polyPts.length} điểm) — Nhấp đúp hoặc bấm vào điểm đầu để khép vùng (Esc hủy)
                    </span>
                  )}
                  {polyPts.length >= 3 && (
                    <button
                      type="button"
                      onClick={() => commitPolygon(polyPts, toolMode === 'poly_remove')}
                      className="rounded bg-amber-500 text-slate-950 px-2 py-0.5 text-[11px] font-bold cursor-pointer"
                    >
                      Khép vùng
                    </button>
                  )}
                </div>
              )}

              {/* Parallel Dual Canvases */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 p-3 bg-black">
                {/* Left: Interactive Editing Plane */}
                <div className="flex flex-col rounded-lg border border-slate-800 bg-slate-950 overflow-hidden">
                  <div className="px-3 py-1.5 bg-slate-900/90 border-b border-slate-800 text-[11px] font-semibold text-cyan-300 flex justify-between">
                    <span>Chỉnh sửa mặt cắt ({session.level})</span>
                    <span className="font-mono text-slate-400">
                      {shapeW}×{shapeH} · {sx.toFixed(2)}mm/px
                    </span>
                  </div>
                  <div
                    ref={leftStageRef}
                    className="relative h-[380px] flex items-center justify-center bg-black p-2 select-none overflow-hidden"
                  >
                    <div
                      onMouseDown={handleStageMouseDown}
                      onMouseMove={handleStageMouseMove}
                      onMouseUp={finishPointerAction}
                      onMouseLeave={() => {
                        setHoverCanvasPt(null);
                        finishPointerAction();
                      }}
                      onDoubleClick={() => {
                        if ((toolMode === 'poly_add' || toolMode === 'poly_remove') && polyPts.length >= 3) {
                          commitPolygon(polyPts, toolMode === 'poly_remove');
                        }
                      }}
                      onContextMenu={(e) => {
                        if (toolMode === 'brush') e.preventDefault();
                      }}
                      style={{ width: `${boxWidth}px`, height: `${boxHeight}px` }}
                      className={`relative shrink-0 ${
                        toolMode === 'view' ? 'cursor-grab' : 'cursor-crosshair'
                      }`}
                    >
                      <canvas ref={leftCanvasRef} className="w-full h-full block" />

                      <svg
                        viewBox={`0 0 ${shapeW} ${shapeH}`}
                        preserveAspectRatio="none"
                        className="pointer-events-none absolute inset-0 w-full h-full"
                      >
                        {/* Retropulsion Canal Reference & Max Protrusion */}
                        {!hideOverlaysQuick &&
                          showRetropulsion &&
                          session.retropulsion?.canal_line_points?.length >= 2 && (
                            <g>
                              <polyline
                                fill="none"
                                stroke="#facc15"
                                strokeWidth={Math.max(0.6, shapeW * 0.008)}
                                strokeDasharray="3 2"
                                points={session.retropulsion.canal_line_points
                                  .map((pt) => toSvgCoord(pt).join(','))
                                  .join(' ')}
                              />
                              {session.retropulsion.max_retropulsion_point_xy_mm && (() => {
                                const [rx, ry] = toSvgCoord(
                                  session.retropulsion.max_retropulsion_point_xy_mm,
                                );
                                return (
                                  <circle
                                    cx={rx}
                                    cy={ry}
                                    r={Math.max(1.8, shapeW * 0.022)}
                                    fill="#ef4444"
                                    stroke="#ffffff"
                                    strokeWidth={Math.max(0.4, shapeW * 0.005)}
                                  />
                                );
                              })()}
                            </g>
                          )}

                        {/* Monte Carlo Hit Preview Points (capped 1000) */}
                        {!hideOverlaysQuick &&
                          showMcPoints &&
                          mcResult?.monte_carlo_area?.preview_points_xy_mm_hit &&
                          mcResult.monte_carlo_area.preview_points_xy_mm_hit
                            .slice(0, 1000)
                            .map((p, idx) => {
                              const [px, py] = toSvgCoord([p[0], p[1]]);
                              return (
                                <circle
                                  key={idx}
                                  cx={px}
                                  cy={py}
                                  r={Math.max(0.5, shapeW * 0.006)}
                                  fill={p[2] ? 'rgba(59,244,176,0.75)' : 'rgba(148,163,184,0.3)'}
                                />
                              );
                            })}

                        {/* LoG Blob Candidate Circles */}
                        {!hideOverlaysQuick &&
                          showBlobCircles &&
                          candidates.map((cand, idx) => {
                            const [bx, by] = toSvgCoord(cand.centre_xy_mm);
                            const rx = cand.display_radius_mm / sx;
                            const ry = cand.display_radius_mm / sy;
                            const selected = idx === selectedBlobIdx;
                            return (
                              <ellipse
                                key={idx}
                                cx={bx}
                                cy={by}
                                rx={rx}
                                ry={ry}
                                fill="none"
                                stroke={selected ? '#facc15' : '#38bdf8'}
                                strokeWidth={selected ? Math.max(1.0, shapeW * 0.014) : Math.max(0.5, shapeW * 0.007)}
                              />
                            );
                          })}

                        {/* Vertical Pillar Lines & 6 Landmarks */}
                        {!hideOverlaysQuick &&
                          showLandmarks &&
                          landmarksState.length === 6 && (
                            <g>
                              {[
                                [0, 1],
                                [2, 3],
                                [4, 5],
                              ].map(([a, b], pIdx) => {
                                const [x1, y1] = toSvgCoord(landmarksState[a]);
                                const [x2, y2] = toSvgCoord(landmarksState[b]);
                                return (
                                  <line
                                    key={pIdx}
                                    x1={x1}
                                    y1={y1}
                                    x2={x2}
                                    y2={y2}
                                    stroke="rgba(255,255,255,0.6)"
                                    strokeWidth={Math.max(0.4, shapeW * 0.005)}
                                  />
                                );
                              })}
                              {landmarksState.map((lm, idx) => {
                                const [lx, ly] = toSvgCoord(lm);
                                const rPx = Math.max(1.4, shapeW * 0.018);
                                const fontSize = Math.max(4.5, shapeW * 0.048);
                                const boxW = fontSize * 1.65;
                                const boxH = fontSize * 1.25;
                                const tagX =
                                  lx + rPx * 1.2 + boxW > shapeW - 1
                                    ? lx - rPx * 1.2 - boxW
                                    : lx + rPx * 1.2;
                                const tagY = Math.max(
                                  1,
                                  Math.min(shapeH - boxH - 1, ly - boxH * 0.5),
                                );
                                return (
                                  <g key={idx}>
                                    <circle
                                      cx={lx}
                                      cy={ly}
                                      r={rPx}
                                      fill={LANDMARK_COLORS[idx]}
                                      stroke="#ffffff"
                                      strokeWidth={Math.max(0.4, shapeW * 0.006)}
                                    />
                                    <rect
                                      x={tagX}
                                      y={tagY}
                                      width={boxW}
                                      height={boxH}
                                      rx={Math.max(0.8, shapeW * 0.01)}
                                      fill="rgba(2, 6, 23, 0.86)"
                                      stroke={LANDMARK_COLORS[idx]}
                                      strokeWidth={Math.max(0.35, shapeW * 0.004)}
                                    />
                                    <text
                                      x={tagX + boxW * 0.5}
                                      y={tagY + boxH * 0.55}
                                      textAnchor="middle"
                                      dominantBaseline="middle"
                                      fill="#f8fafc"
                                      fontSize={fontSize}
                                      fontWeight="bold"
                                    >
                                      {LANDMARK_NAMES_SHORT[idx]}
                                    </text>
                                  </g>
                                );
                              })}
                            </g>
                          )}

                        {/* In-progress manual 6-landmark placement */}
                        {toolMode === 'place_landmarks' &&
                          placedLandmarks.map((lm, idx) => {
                            const [lx, ly] = toSvgCoord(lm);
                            return (
                              <circle
                                key={idx}
                                cx={lx}
                                cy={ly}
                                r={Math.max(1.5, shapeW * 0.02)}
                                fill={LANDMARK_COLORS[idx]}
                                stroke="#ffffff"
                                strokeWidth={0.6}
                              />
                            );
                          })}

                        {/* In-progress Polygon */}
                        {polyPts.length > 0 && (
                          <g>
                            <polyline
                              fill={
                                toolMode === 'poly_remove'
                                  ? 'rgba(244,63,94,0.2)'
                                  : 'rgba(34,211,238,0.2)'
                              }
                              stroke={toolMode === 'poly_remove' ? '#fb7185' : '#22d3ee'}
                              strokeWidth={Math.max(0.6, shapeW * 0.008)}
                              points={polyPts.map((p) => toSvgCoord(p).join(',')).join(' ')}
                            />
                            {polyPts.map((p, i) => {
                              const [px, py] = toSvgCoord(p);
                              return (
                                <circle
                                  key={i}
                                  cx={px}
                                  cy={py}
                                  r={i === 0 ? Math.max(1.8, shapeW * 0.022) : Math.max(1.0, shapeW * 0.012)}
                                  fill={i === 0 ? '#facc15' : '#ffffff'}
                                />
                              );
                            })}
                          </g>
                        )}

                        {/* Brush Cursor Ring */}
                        {toolMode === 'brush' && hoverCanvasPt && (
                          <ellipse
                            cx={hoverCanvasPt.cx}
                            cy={hoverCanvasPt.cy}
                            rx={brushRadiusMm / sx}
                            ry={brushRadiusMm / sy}
                            fill="none"
                            stroke="#facc15"
                            strokeWidth={Math.max(0.5, shapeW * 0.007)}
                          />
                        )}
                      </svg>
                    </div>
                  </div>
                </div>

                {/* Right: Clean CT Reference OR Normalized 256x256 */}
                <div className="flex flex-col rounded-lg border border-slate-800 bg-slate-950 overflow-hidden">
                  <div className="px-3 py-1.5 bg-slate-900/90 border-b border-slate-800 text-[11px] font-semibold flex items-center justify-between">
                    <span className="text-slate-200">
                      {rightNormalizedView ? 'Vùng chuẩn hóa 256×256' : 'CT gốc sạch đối chiếu'}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        const next = !rightNormalizedView;
                        setRightNormalizedView(next);
                        if (next && !mcResult && !mcBusy) {
                          void handleRunMc(
                            session.sampling_config?.samples || 100_000,
                            session.sampling_config?.seed ?? 42,
                          );
                        }
                      }}
                      className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-0.5 text-[10px] text-cyan-300 cursor-pointer"
                    >
                      {rightNormalizedView ? 'Xem CT gốc' : 'Xem chuẩn hóa 256×256'}
                    </button>
                  </div>
                  <div
                    ref={rightStageRef}
                    className="relative h-[380px] flex items-center justify-center bg-black p-2 select-none overflow-hidden"
                  >
                    {rightNormalizedView ? (
                      mcBusy ? (
                        <div className="text-xs text-slate-400">
                          Đang dựng ảnh chuẩn hóa 256×256...
                        </div>
                      ) : mcResult?.normalized_png_b64 ? (
                        <img
                          src={`data:image/png;base64,${mcResult.normalized_png_b64}`}
                          alt="Normalized 256x256 Vertebra"
                          className="max-h-full max-w-full object-contain rounded"
                        />
                      ) : (
                        <button
                          type="button"
                          onClick={() =>
                            void handleRunMc(
                              session.sampling_config?.samples || 100_000,
                              session.sampling_config?.seed ?? 42,
                            )
                          }
                          className="rounded bg-cyan-700 hover:bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white cursor-pointer"
                        >
                          Dựng ảnh chuẩn hóa 256×256
                        </button>
                      )
                    ) : (
                      <div
                        style={{ width: `${boxWidth}px`, height: `${boxHeight}px` }}
                        className="relative shrink-0"
                      >
                        <canvas ref={rightCanvasRef} className="w-full h-full block" />
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Status Footer */}
              <div className="px-3.5 py-2 bg-slate-900 border-t border-slate-800 text-[11px] text-slate-300 flex flex-wrap items-center justify-between gap-2">
                <span>{statusMsg}</span>
                {session.features && (
                  <span className="font-mono text-slate-400">
                    Area: {session.features.area_mm2.toFixed(1)} mm² · Solidity:{' '}
                    {session.features.solidity.toFixed(2)}
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
