import { useEffect, useState } from 'react';
import { confirmDiagnosis, fetchAuthorizedBlob } from '../api/client';
import type {
  DiagnosisResult,
  JobFiles,
  LocalizedVertebraInfo,
  MprMetadata,
  VertebraResult,
} from '../types/diagnosis';
import { BodyReviewEditor } from './BodyReviewEditor';
import {
  Mpr3DViewer,
  VERTEBRA_TAB20_RGB,
  type MprFocusTarget,
} from './Mpr3DViewer';
import {
  formatAiMode,
  formatDecimal,
  formatInteger,
  formatScoreWithFallback,
  formatSegmentationMode,
  getMetricTone,
  getToneClasses,
  translateGuardLabel,
} from '../utils/clinicalFormat';

interface DiagnosisViewProps {
  result: DiagnosisResult;
  files: JobFiles | null;
  anonymizePatient: boolean;
  localSourceName?: string;
  onResultUpdated: (updated: DiagnosisResult) => void;
  onBackToInput: () => void;
}

const CONFIRM_CLASS_OPTIONS = [
  { value: '', label: 'Theo gợi ý AI (Bỏ ghi đè)' },
  { value: 'Normal', label: 'Normal — Không gãy xương' },
  { value: 'A0', label: 'A0 — Tổn thương nhỏ / mỏm ngang' },
  { value: 'A1', label: 'A1 — Gãy lún chêm mâm đốt' },
  { value: 'A2', label: 'A2 — Gãy chẻ thân đốt (Split)' },
  { value: 'A3', label: 'A3 — Vỡ thân đốt không hoàn toàn' },
  { value: 'A4', label: 'A4 — Vỡ nát thân đốt hoàn toàn' },
  { value: 'B1', label: 'B1 — Tổn thương dải căng sau qua xương' },
  { value: 'B2', label: 'B2 — Tổn thương dải căng sau (PLC)' },
  { value: 'B3', label: 'B3 — Tổn thương ưỡn quá mức (Anterior)' },
  { value: 'C', label: 'C — Gãy trật mất vững 3 cột' },
];

function getSeverityBadgeClasses(predictedClass: string): string {
  const cls = predictedClass.toUpperCase();
  if (
    cls.includes('THAM CHIẾU') ||
    cls.includes('NGOÀI VÙNG') ||
    cls.includes('CHƯA ĐẶT')
  ) {
    return 'bg-slate-600 text-white border-slate-700';
  }
  if (cls === 'C' || cls.startsWith('B3') || cls.startsWith('B2') || cls.startsWith('A4')) {
    return 'bg-red-600 text-white border-red-700';
  }
  if (cls.startsWith('A3') || cls.startsWith('A2') || cls.startsWith('B1')) {
    return 'bg-orange-500 text-white border-orange-600';
  }
  if (cls.startsWith('A1')) {
    return 'bg-amber-500 text-white border-amber-600';
  }
  return 'bg-emerald-600 text-white border-emerald-700';
}

function getCardAccentClasses(predictedClass: string, isSelected: boolean): string {
  const cls = predictedClass.toUpperCase();
  const ring = isSelected ? 'ring-2 ring-cyan-600 border-cyan-600 shadow-sm' : 'border-slate-200';
  if (
    cls.includes('THAM CHIẾU') ||
    cls.includes('NGOÀI VÙNG') ||
    cls.includes('CHƯA ĐẶT')
  ) {
    return `${ring} ${isSelected ? 'bg-slate-100' : 'bg-slate-50/70 hover:bg-slate-100/70'}`;
  }
  if (cls === 'C' || cls.startsWith('B3') || cls.startsWith('B2') || cls.startsWith('A4')) {
    return `${ring} ${isSelected ? 'bg-red-50/70' : 'bg-white hover:bg-red-50/40'}`;
  }
  if (cls.startsWith('A3') || cls.startsWith('A2') || cls.startsWith('B1')) {
    return `${ring} ${isSelected ? 'bg-orange-50/70' : 'bg-white hover:bg-orange-50/40'}`;
  }
  if (cls.startsWith('A1')) {
    return `${ring} ${isSelected ? 'bg-amber-50/70' : 'bg-white hover:bg-amber-50/40'}`;
  }
  return `${ring} ${isSelected ? 'bg-emerald-50/60' : 'bg-white hover:bg-slate-50'}`;
}

function fmtNum(val: number | undefined, digits = 2, suffix = ''): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return `${formatDecimal(val, digits)}${suffix}`;
}

function fmtPct(val: number | undefined): string {
  if (val === undefined || val === null || Number.isNaN(val)) return 'N/A';
  return `${(Number(val) * 100).toFixed(1)}%`;
}

function ProbabilityBar({
  label,
  value,
  colorClass = 'bg-cyan-600',
}: {
  label: string;
  value: number | undefined;
  colorClass?: string;
}) {
  const numeric = typeof value === 'number' && !Number.isNaN(value) ? Math.max(0, Math.min(1, value)) : 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-600 font-medium">{label}</span>
        <span className="font-mono font-semibold text-slate-900">
          {value === undefined ? 'N/A' : `${(numeric * 100).toFixed(1)}%`}
        </span>
      </div>
      <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-300 ${colorClass}`}
          style={{ width: `${numeric * 100}%` }}
        />
      </div>
    </div>
  );
}

export function DiagnosisView({
  result,
  files,
  anonymizePatient,
  localSourceName,
  onResultUpdated,
  onBackToInput,
}: DiagnosisViewProps) {
  const [selectedLevel, setSelectedLevel] = useState<string>(
    result.ranked_vertebrae[0]?.level || result.top1_level,
  );
  const [mprBlobUrl, setMprBlobUrl] = useState<string | null>(null);
  const [mprMeta, setMprMeta] = useState<MprMetadata | null>(null);
  const [focusTarget, setFocusTarget] = useState<MprFocusTarget | null>(null);
  const [vertebraTab, setVertebraTab] = useState<'aospine' | 'all_spine'>('aospine');
  const [bodyEditorLevel, setBodyEditorLevel] = useState<string | null>(null);
  const [zoomOpen, setZoomOpen] = useState(false);

  const [confirmedClass, setConfirmedClass] = useState<string>(
    result.doctor_confirmed_class || '',
  );
  const [doctorNote, setDoctorNote] = useState<string>(result.doctor_note || '');
  const [confirmBusy, setConfirmBusy] = useState(false);
  const [confirmMsg, setConfirmMsg] = useState<string | null>(null);
  const [confirmErr, setConfirmErr] = useState<string | null>(null);
  const [reportBusy, setReportBusy] = useState(false);

  useEffect(() => {
    setSelectedLevel(result.ranked_vertebrae[0]?.level || result.top1_level);
    setConfirmedClass(result.doctor_confirmed_class || '');
    setDoctorNote(result.doctor_note || '');
    setMprMeta(null);
    setFocusTarget(null);
    setVertebraTab('aospine');
    setBodyEditorLevel(null);
  }, [result.job_id]);

  useEffect(() => {
    setConfirmedClass(result.doctor_confirmed_class || '');
  }, [result.doctor_confirmed_class]);

  useEffect(() => {
    if (!zoomOpen) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [zoomOpen]);

  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;

    if (!files?.mpr_preview) {
      setMprBlobUrl(null);
      return undefined;
    }

    fetchAuthorizedBlob(files.mpr_preview)
      .then((blob) => {
        if (!active) return;
        objectUrl = URL.createObjectURL(blob);
        setMprBlobUrl(objectUrl);
      })
      .catch(() => {
        if (!active) return;
        setMprBlobUrl(null);
      });

    return () => {
      active = false;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [files?.mpr_preview]);

  const allVertebrae: LocalizedVertebraInfo[] =
    mprMeta?.vertebrae || result.all_vertebrae || [];
  const locWarnings: string[] =
    mprMeta?.warnings || result.localization_warnings || [];

  const volumeByLevel = new Map<string, LocalizedVertebraInfo>(
    allVertebrae.map((v) => [v.level, v]),
  );

  const jumpToVertebra = (level: string) => {
    const target = volumeByLevel.get(level);
    if (target?.display_index_zyx) {
      setFocusTarget({
        level,
        indexZyx: target.display_index_zyx,
        nonce: Date.now(),
      });
    }
  };

  const selectedVertebra: VertebraResult | undefined =
    result.ranked_vertebrae.find((v) => v.level === selectedLevel) ||
    result.ranked_vertebrae[0];

  const summary = result.patient_summary;
  const hasSurgicalInstability = Boolean(summary?.has_surgical_instability);
  const top1Display = summary?.secondary_subtype
    ? `${result.top1_class} (kèm ${summary.secondary_subtype})`
    : result.top1_class;

  const rawM = selectedVertebra?.raw_metrics || {};
  const fd = selectedVertebra?.fusion_diagnostics || {};
  const proto = fd.prototype_result || {};
  const dlProbs = fd.raw_p_dl || fd.dl_probs;
  const guards = fd.triggered_guards || [];
  const modifiers = selectedVertebra?.modifiers || [];
  const selectedAiMode = selectedVertebra?.ai_mode || fd.ai_mode;
  const selectedAiModeLabel = selectedVertebra
    ? formatAiMode(selectedAiMode, selectedVertebra.level)
    : '';

  const handleConfirmSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setConfirmBusy(true);
    setConfirmMsg(null);
    setConfirmErr(null);
    try {
      const resp = await confirmDiagnosis(result.job_id, {
        doctor_confirmed_class: confirmedClass || null,
        doctor_note: doctorNote,
      });
      onResultUpdated(resp.diagnosis);
      setConfirmMsg(
        resp.doctor_confirmed_class
          ? `Đã lưu xác nhận bác sĩ: ${resp.doctor_confirmed_class} (${resp.confirmed_at || 'vừa xong'}).`
          : 'Đã khôi phục theo gợi ý AI và cập nhật báo cáo HTML.',
      );
    } catch (err: unknown) {
      setConfirmErr(err instanceof Error ? err.message : 'Không thể lưu xác nhận.');
    } finally {
      setConfirmBusy(false);
    }
  };

  const handleOpenOrDownloadReport = async (mode: 'open' | 'download') => {
    if (!files?.patient_report) return;
    setReportBusy(true);
    try {
      const blob = await fetchAuthorizedBlob(files.patient_report);
      const htmlBlob = new Blob([blob], { type: 'text/html;charset=utf-8' });
      const url = URL.createObjectURL(htmlBlob);
      if (mode === 'open') {
        window.open(url, '_blank', 'noopener');
        window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      } else {
        const link = document.createElement('a');
        link.href = url;
        link.download = `patient_report_${result.job_id.slice(0, 8)}.html`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
      }
    } catch (err: unknown) {
      setConfirmErr(err instanceof Error ? err.message : 'Không thể tải báo cáo HTML.');
    } finally {
      setReportBusy(false);
    }
  };

  if (bodyEditorLevel) {
    return (
      <BodyReviewEditor
        jobId={result.job_id}
        initialLevel={bodyEditorLevel}
        onDiagnosisUpdated={onResultUpdated}
        onClose={() => setBodyEditorLevel(null)}
      />
    );
  }

  return (
    <div className="space-y-5">
      {/* Navigation & Metadata Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onBackToInput}
            className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-xs transition cursor-pointer"
          >
            ← Chẩn đoán ca khác
          </button>
          <button
            type="button"
            onClick={() => setBodyEditorLevel(selectedLevel || result.top1_level)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-700 hover:bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition cursor-pointer"
          >
            Đo & Chỉnh thân đốt ({selectedLevel || result.top1_level})
          </button>
          <button
            type="button"
            disabled={!files?.patient_report || reportBusy}
            onClick={() => handleOpenOrDownloadReport('open')}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 shadow-xs transition cursor-pointer disabled:opacity-50"
          >
            Xem báo cáo HTML
          </button>
          <button
            type="button"
            disabled={!files?.patient_report || reportBusy}
            onClick={() => handleOpenOrDownloadReport('download')}
            className="inline-flex items-center rounded-lg bg-slate-900 hover:bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition cursor-pointer disabled:opacity-50"
          >
            Tải báo cáo
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
          <span className="rounded-md bg-white border border-slate-200 px-2.5 py-1 font-medium">
            Ca:{' '}
            <strong className="text-slate-900">
              {anonymizePatient
                ? result.patient_id
                : result.patient_name || localSourceName || result.patient_id}
            </strong>
          </span>
          <span className="rounded-md bg-white border border-slate-200 px-2.5 py-1">
            Số lát: <strong>{formatInteger(result.slices)}</strong>
          </span>
          <span className="rounded-md bg-white border border-slate-200 px-2.5 py-1">
            Nguồn: <strong>{result.category}</strong>
          </span>
          {result.segmentation_mode && (
            <span className="rounded-md bg-white border border-slate-200 px-2.5 py-1">
              Phân đoạn: <strong>{formatSegmentationMode(result.segmentation_mode)}</strong>
            </span>
          )}
        </div>
      </div>

      {/* Triage Banner */}
      <section
        className={`rounded-xl border-l-4 p-5 shadow-sm ${
          hasSurgicalInstability
            ? 'border-l-red-600 border border-red-200 bg-red-50/90'
            : 'border-l-emerald-600 border border-emerald-200 bg-emerald-50/90'
        }`}
      >
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded-md px-2.5 py-1 text-xs font-bold uppercase tracking-wide ${
                  hasSurgicalInstability
                    ? 'bg-red-600 text-white'
                    : 'bg-emerald-600 text-white'
                }`}
              >
                {hasSurgicalInstability
                  ? 'Cảnh báo mất vững phẫu thuật (C/B3/B2/A4)'
                  : 'Tổn thương ổn định / Không gãy (A1/A3/Normal)'}
              </span>
              {result.doctor_confirmed_class && (
                <span className="rounded-md bg-cyan-900 text-white px-2.5 py-1 text-xs font-bold">
                  Bác sĩ xác nhận: {result.doctor_confirmed_class}
                </span>
              )}
            </div>
            <h2 className="text-lg sm:text-xl font-bold text-slate-900">
              Vị trí chính: <span className="text-cyan-800">{result.top1_level}</span> · Phân loại AO Spine:{' '}
              <span className="underline decoration-2 underline-offset-4">{top1Display}</span>
            </h2>
            <p className="text-sm text-slate-700 leading-relaxed">
              {summary?.clinical_rationale_vi || 'Chưa có mô tả lâm sàng.'}
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 shrink-0">
            <div className="rounded-lg bg-white/90 border border-slate-200 px-3 py-2 text-center">
              <div className="text-[11px] text-slate-500">Độ tin cậy AI</div>
              <div className="text-base font-bold text-slate-900">
                {fmtPct(result.top1_confidence)}
              </div>
            </div>
            <div
              title="Điểm ưu tiên xác định vị trí đốt gãy để xếp hạng #1"
              className="rounded-lg bg-white/90 border border-cyan-200 px-3 py-2 text-center cursor-help"
            >
              <div className="text-[11px] text-cyan-700 font-medium">Điểm định vị</div>
              <div className="text-base font-bold font-mono text-cyan-900">
                {formatScoreWithFallback(summary?.localization_score, summary?.severity_score, 3)}
              </div>
            </div>
            <div
              title="Mức độ nặng theo phân loại AO Spine"
              className="rounded-lg bg-white/90 border border-slate-200 px-3 py-2 text-center cursor-help"
            >
              <div className="text-[11px] text-slate-500">Mức nặng</div>
              <div className="text-base font-bold font-mono text-slate-900">
                {fmtNum(summary?.severity_score, 3)}
              </div>
            </div>
            <div className="rounded-lg bg-white/90 border border-slate-200 px-3 py-2 text-center">
              <div className="text-[11px] text-slate-500">Top-2 nghi ngờ</div>
              <div className="text-sm font-bold text-slate-900 pt-0.5">
                {(result.top2_levels || [result.top1_level]).join(', ')}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Interactive 3D MPR Planes Viewer */}
      <Mpr3DViewer
        jobId={result.job_id}
        initialFocusLevel={result.top1_level}
        activeLevel={selectedLevel}
        focusTarget={focusTarget}
        fallbackPreviewUrl={mprBlobUrl}
        onMetadataLoaded={setMprMeta}
        onVertebraSelect={(lvl) => {
          if (result.ranked_vertebrae.some((rv) => rv.level === lvl)) {
            setSelectedLevel(lvl);
          }
        }}
        onOpenStaticZoom={() => setZoomOpen(true)}
      />

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Tabbed Vertebrae Tables (Ranked AO Spine C1-S1 vs All Segmented) */}
        <div className="lg:col-span-5 space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
            <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setVertebraTab('aospine')}
                className={`rounded-md px-2.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                  vertebraTab === 'aospine'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Phân tầng AO Spine · C1–S1 ({result.ranked_vertebrae.length})
              </button>
              <button
                type="button"
                onClick={() => setVertebraTab('all_spine')}
                className={`rounded-md px-2.5 py-1.5 text-xs font-semibold transition cursor-pointer flex items-center justify-center gap-1.5 ${
                  vertebraTab === 'all_spine'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <span>Toàn bộ C1–S1 ({allVertebrae.length})</span>
                {locWarnings.length > 0 && (
                  <span
                    title={`${locWarnings.length} cảnh báo định vị`}
                    className="h-2 w-2 rounded-full bg-amber-500 inline-block"
                  />
                )}
              </button>
            </div>

            {vertebraTab === 'aospine' ? (
              <div className="space-y-2 max-h-[540px] overflow-y-auto pr-1">
                {result.ranked_vertebrae.map((v) => {
                  const isSelected = selectedVertebra?.level === v.level;
                  const clsDisp = v.secondary_subtype
                    ? `${v.predicted_class}+${v.secondary_subtype}`
                    : v.predicted_class;
                  const vMeta = volumeByLevel.get(v.level);
                  return (
                    <button
                      key={v.level}
                      type="button"
                      onClick={() => {
                        setSelectedLevel(v.level);
                        jumpToVertebra(v.level);
                      }}
                      className={`w-full rounded-lg border px-3 py-2.5 text-left transition cursor-pointer flex items-center justify-between gap-3 ${getCardAccentClasses(
                        v.predicted_class,
                        isSelected,
                      )}`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="text-xs font-mono text-slate-400 w-6">#{v.rank}</span>
                        <span className="text-sm font-bold text-slate-900">{v.level}</span>
                        <span
                          className={`rounded px-2 py-0.5 text-xs font-bold border ${getSeverityBadgeClasses(
                            v.predicted_class,
                          )}`}
                        >
                          {clsDisp}
                        </span>
                      </div>
                      <div className="text-right shrink-0">
                        <div className="text-xs font-semibold text-slate-800">
                          {fmtPct(v.confidence)}
                        </div>
                        <div
                          title="Điểm định vị xếp hạng #1 (Loc) · Mức độ nặng AO Spine (Sev)"
                          className="text-[11px] font-mono text-slate-500 whitespace-nowrap"
                        >
                          Loc {formatScoreWithFallback(v.localization_score, v.lesion_severity_score, 3)} · Sev {fmtNum(v.lesion_severity_score, 3)}
                          {vMeta ? ` · ${(vMeta.volume_mm3 / 1000).toFixed(1)} cm³` : ''}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="space-y-3">
                {locWarnings.length > 0 && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 space-y-1">
                    <div className="font-semibold">
                      Cảnh báo định vị ({locWarnings.length}):
                    </div>
                    <ul className="list-disc pl-4 space-y-0.5 text-[11px]">
                      {locWarnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {allVertebrae.length === 0 ? (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
                    Không có thông tin phân đoạn toàn bộ đốt C1–S1 cho phiên này.
                  </div>
                ) : (
                  <div className="overflow-x-auto max-h-[500px] overflow-y-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                        <tr>
                          <th className="py-2 px-2.5">Đốt</th>
                          <th className="py-2 px-2.5">Thể tích</th>
                          <th className="py-2 px-2.5">Biên ảnh</th>
                          <th className="py-2 px-2.5">Vị trí (z,y,x)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {allVertebrae.map((v) => {
                          const rgb =
                            VERTEBRA_TAB20_RGB[
                              (v.label_id - 1) % VERTEBRA_TAB20_RGB.length
                            ];
                          const isFocused = focusTarget?.level === v.level;
                          return (
                            <tr
                              key={v.level}
                              onClick={() => {
                                if (
                                  result.ranked_vertebrae.some(
                                    (rv) => rv.level === v.level,
                                  )
                                ) {
                                  setSelectedLevel(v.level);
                                }
                                jumpToVertebra(v.level);
                              }}
                              className={`cursor-pointer transition ${
                                isFocused ? 'bg-cyan-50' : 'hover:bg-slate-50'
                              }`}
                            >
                              <td className="py-2 px-2.5 font-semibold text-slate-900">
                                <span className="inline-flex items-center gap-1.5">
                                  <span
                                    className="inline-block h-2.5 w-2.5 rounded-xs border border-black/20"
                                    style={{
                                      backgroundColor: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
                                    }}
                                  />
                                  {v.level}
                                </span>
                              </td>
                              <td className="py-2 px-2.5 font-mono text-slate-700">
                                {(v.volume_mm3 / 1000).toFixed(2)} cm³
                              </td>
                              <td className="py-2 px-2.5">
                                {v.touches_boundary ? (
                                  <span className="inline-block rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                                    Chạm biên
                                  </span>
                                ) : (
                                  <span className="text-[11px] text-emerald-700 font-medium">
                                    Trọn vẹn
                                  </span>
                                )}
                              </td>
                              <td className="py-2 px-2.5 font-mono text-[11px] text-slate-500">
                                {v.display_index_zyx
                                  ? `${v.display_index_zyx[0]}, ${v.display_index_zyx[1]}, ${v.display_index_zyx[2]}`
                                  : '—'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: 3-Pillar Details + Confirm + Report */}
        <div className="lg:col-span-7 space-y-5">
          {selectedVertebra && (
            <>
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <span className="text-xs font-semibold text-cyan-700 uppercase tracking-wide">
                      Chi tiết Phân tích AI · {selectedAiModeLabel}
                    </span>
                    <h3 className="text-lg font-bold text-slate-900">
                      Đốt sống {selectedVertebra.level} (Hạng #{selectedVertebra.rank})
                    </h3>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-lg px-3 py-1 text-sm font-bold border ${getSeverityBadgeClasses(
                        selectedVertebra.predicted_class,
                      )}`}
                    >
                      {selectedVertebra.predicted_class}
                      {selectedVertebra.secondary_subtype
                        ? ` (kèm ${selectedVertebra.secondary_subtype})`
                        : ''}
                    </span>
                    <span className="rounded-lg bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
                      Tin cậy {fmtPct(selectedVertebra.confidence)}
                    </span>
                    <span
                      title="Điểm ưu tiên xác định vị trí đốt gãy để xếp hạng #1"
                      className="rounded-lg bg-cyan-50 border border-cyan-200 px-2.5 py-1 text-xs font-mono font-semibold text-cyan-800 cursor-help"
                    >
                      Định vị {formatScoreWithFallback(selectedVertebra.localization_score, selectedVertebra.lesion_severity_score, 3)}
                    </span>
                    <span
                      title="Mức độ nặng theo phân loại AO Spine"
                      className="rounded-lg bg-slate-100 px-2.5 py-1 text-xs font-mono font-semibold text-slate-700 cursor-help"
                    >
                      Mức nặng {fmtNum(selectedVertebra.lesion_severity_score, 3)}
                    </span>
                    <button
                      type="button"
                      onClick={() => setBodyEditorLevel(selectedVertebra.level)}
                      className="rounded-lg bg-cyan-700 hover:bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white transition cursor-pointer"
                    >
                      Đo & Chỉnh thân đốt ({selectedVertebra.level})
                    </button>
                  </div>
                </div>

                {/* Pillar 1: 3D Morphometry */}
                <div className="space-y-2.5">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                    Trụ cột 1 — Hình thái học 3D (Geometric Rules)
                  </h4>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    {[
                      {
                        key: 'delta_posterior_mm',
                        label: 'Δ_post (mm)',
                        rawVal: rawM.delta_posterior_mm,
                        value: fmtNum(rawM.delta_posterior_mm, 2, ' mm'),
                      },
                      {
                        key: 'isp_ratio',
                        label: 'Tỷ lệ khoảng gian gai (ISP)',
                        rawVal: rawM.isp_ratio,
                        value: fmtNum(rawM.isp_ratio, 2),
                      },
                      {
                        key: 'translation_mm',
                        label: 'Di lệch trượt (mm)',
                        rawVal: rawM.translation_mm,
                        value: fmtNum(rawM.translation_mm, 2, ' mm'),
                      },
                      {
                        key: 'relative_collapse_ratio',
                        label: 'Xẹp thân đốt tương đối',
                        rawVal: rawM.relative_collapse_ratio,
                        value: fmtNum(rawM.relative_collapse_ratio, 2),
                      },
                      {
                        key: 'ha_hp_ratio',
                        label: 'Ha / Hp',
                        rawVal: rawM.ha_hp_ratio,
                        value: fmtNum(rawM.ha_hp_ratio, 2),
                      },
                      {
                        key: 'hm_hp_ratio',
                        label: 'Hm / Hp',
                        rawVal: rawM.hm_hp_ratio,
                        value: fmtNum(rawM.hm_hp_ratio, 2),
                      },
                      {
                        key: 'anterior_disc_angle_deg',
                        label: 'Góc mở đĩa đệm trước',
                        rawVal: rawM.anterior_disc_angle_deg,
                        value: fmtNum(rawM.anterior_disc_angle_deg, 1, '°'),
                      },
                      {
                        key: 'q_seg',
                        label: 'Chất lượng mask (q_seg)',
                        rawVal: fd.q_seg,
                        value: fmtNum(fd.q_seg, 2),
                      },
                    ].map((metric) => {
                      const ev = getMetricTone(metric.key, metric.rawVal, selectedVertebra.level);
                      const cls = getToneClasses(ev.tone);
                      return (
                        <div
                          key={metric.key}
                          className={`rounded-lg border px-3 py-2 ${cls.box}`}
                        >
                          <div className="text-[11px] text-slate-600 font-medium">{metric.label}</div>
                          <div className={`text-sm font-bold font-mono mt-0.5 ${cls.value}`}>
                            {metric.value}
                          </div>
                          {ev.hint && (
                            <div className={`text-[10px] mt-0.5 ${cls.hint}`}>{ev.hint}</div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Pillar 2 & 3 Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Pillar 2: Prototype Bank */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 space-y-3">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                      Trụ cột 2 — Ngân hàng mẫu 2 bước
                    </h4>
                    <ProbabilityBar
                      label="Điểm bất thường (p_anomaly)"
                      value={proto.p_anomaly}
                      colorClass={
                        (proto.p_anomaly ?? 0) >= 0.5 ? 'bg-amber-500' : 'bg-emerald-500'
                      }
                    />
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div className="rounded bg-white border border-slate-200 p-2">
                        <div className="text-[11px] text-slate-500">Lớp gợi ý</div>
                        <div className="font-bold text-slate-900 mt-0.5">
                          {proto.predicted_class ||
                            (selectedAiMode === 'anatomical_reference'
                              ? 'Tham chiếu'
                              : selectedAiMode === 'regional_2pillar'
                              ? 'Chưa khớp mẫu'
                              : 'Fallback')}
                        </div>
                      </div>
                      <div className="rounded bg-white border border-slate-200 p-2">
                        <div className="text-[11px] text-slate-500">Tầng tham chiếu</div>
                        <div className="font-bold text-slate-900 mt-0.5">
                          {proto.reference_level || selectedVertebra.level}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Pillar 3: CNN 2.5D Dual-Stream */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 space-y-2.5">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                      Trụ cột 3 — CNN 2.5D Dual-Stream
                    </h4>
                    {dlProbs && Object.keys(dlProbs).length > 0 ? (
                      <div className="space-y-2">
                        <ProbabilityBar label="Gãy xương (p_fracture)" value={dlProbs.p_fracture} colorClass="bg-cyan-600" />
                        <ProbabilityBar label="Tường sau (p_pw)" value={dlProbs.p_pw} colorClass="bg-orange-500" />
                        <ProbabilityBar label="Hai mâm đốt (p_ep2)" value={dlProbs.p_ep2} colorClass="bg-amber-500" />
                        <ProbabilityBar label="Dải căng sau (p_post_tb)" value={dlProbs.p_post_tb} colorClass="bg-rose-500" />
                        <ProbabilityBar label="Di lệch trượt (p_trans)" value={dlProbs.p_trans} colorClass="bg-red-600" />
                      </div>
                    ) : (
                      <div className="text-xs text-slate-500 py-4 leading-relaxed">
                        {selectedAiMode === 'regional_2pillar'
                          ? 'Chế độ 2 Trụ cột vùng cổ–ngực (CNN 2.5D chỉ huấn luyện & áp dụng trên T10–L5).'
                          : selectedAiMode === 'anatomical_reference'
                          ? 'Đốt sống mốc tham chiếu giải phẫu (không chạy CNN 2.5D).'
                          : 'Chạy chế độ Fallback (không có xác suất CNN trực tiếp cho đốt này).'}
                      </div>
                    )}
                  </div>
                </div>

                {/* Guards, Modifiers, Rationale */}
                <div className="space-y-3 border-t border-slate-100 pt-3">
                  <div>
                    <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-1.5">
                      Chốt bảo vệ Cơ sinh học & Modifiers
                    </h4>
                    <div className="flex flex-wrap gap-1.5">
                      {guards.length > 0 ? (
                        guards.map((g) => {
                          const tr = translateGuardLabel(g);
                          return (
                            <span
                              key={g}
                              title={tr.raw}
                              className="rounded-md bg-indigo-50 border border-indigo-200 px-2.5 py-1 text-[11px] font-medium text-indigo-800 cursor-help"
                            >
                              {tr.shortVi}
                            </span>
                          );
                        })
                      ) : (
                        <span className="text-xs text-slate-500">Không có chốt bảo vệ nào bị kích hoạt.</span>
                      )}
                      {modifiers.map((m) => (
                        <span
                          key={m}
                          className="rounded-md bg-amber-50 border border-amber-200 px-2.5 py-1 text-[11px] font-semibold text-amber-800"
                        >
                          Modifier: {m}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-xs text-slate-700 leading-relaxed">
                    <strong>Biện giải lâm sàng:</strong>{' '}
                    {selectedVertebra.clinical_rationale_vi || 'Không có ghi chú.'}
                  </div>
                </div>
              </div>
            </>
          )}

          {/* Human-in-the-loop Doctor Confirm & Report Export */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-xs font-semibold text-emerald-700 uppercase tracking-wide">
                  Human-in-the-Loop
                </span>
                <h3 className="text-base font-bold text-slate-900">
                  Phê duyệt Bác sĩ & Xuất Báo cáo Lâm sàng
                </h3>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={!files?.patient_report || reportBusy}
                  onClick={() => handleOpenOrDownloadReport('open')}
                  className="rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 transition cursor-pointer disabled:opacity-50"
                >
                  Xem báo cáo HTML (Tab mới)
                </button>
                <button
                  type="button"
                  disabled={!files?.patient_report || reportBusy}
                  onClick={() => handleOpenOrDownloadReport('download')}
                  className="rounded-lg bg-slate-900 hover:bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white transition cursor-pointer disabled:opacity-50"
                >
                  Tải patient_report.html
                </button>
              </div>
            </div>

            <form onSubmit={handleConfirmSubmit} className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Phân loại bác sĩ xác nhận
                  </label>
                  <select
                    value={confirmedClass}
                    onChange={(e) => setConfirmedClass(e.target.value)}
                    disabled={confirmBusy}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-cyan-500 focus:outline-none"
                  >
                    {CONFIRM_CLASS_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Ghi chú lâm sàng của bác sĩ
                  </label>
                  <input
                    type="text"
                    value={doctorNote}
                    onChange={(e) => setDoctorNote(e.target.value)}
                    disabled={confirmBusy}
                    maxLength={500}
                    placeholder="Ví dụ: Xác nhận A3 kèm mảnh xương lồi nhẹ..."
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder-slate-400 focus:border-cyan-500 focus:outline-none"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="submit"
                  disabled={confirmBusy}
                  className="rounded-lg bg-emerald-700 hover:bg-emerald-600 disabled:bg-slate-300 px-4 py-2 text-xs font-semibold text-white transition cursor-pointer"
                >
                  {confirmBusy ? 'Đang lưu...' : 'Lưu xác nhận bác sĩ'}
                </button>
                {confirmMsg && <span className="text-xs font-medium text-emerald-700">{confirmMsg}</span>}
                {confirmErr && <span className="text-xs font-medium text-rose-700">{confirmErr}</span>}
              </div>
            </form>
          </div>
        </div>
      </div>

      {/* Lightbox Modal for MPR Zoom */}
      {zoomOpen && mprBlobUrl && (
        <div
          onClick={() => setZoomOpen(false)}
          className="fixed inset-0 z-50 bg-slate-950/90 flex flex-col items-center justify-center p-4"
        >
          <div className="w-full max-w-5xl flex justify-end mb-2">
            <button
              type="button"
              onClick={() => setZoomOpen(false)}
              className="rounded-lg bg-slate-800 hover:bg-slate-700 px-3 py-1.5 text-xs font-semibold text-white cursor-pointer"
            >
              Đóng (Esc)
            </button>
          </div>
          <img
            src={mprBlobUrl}
            alt="MPR Sagittal Full Zoom"
            onClick={(e) => e.stopPropagation()}
            className="max-h-[85vh] max-w-full object-contain rounded-lg border border-slate-700"
          />
        </div>
      )}
    </div>
  );
}
