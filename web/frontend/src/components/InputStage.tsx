import { useEffect, useRef, useState } from 'react';
import { CHUNK_SIZE_BYTES, type UploadProgress } from '../api/client';
import type {
  DemoSample,
  InspectSeriesResponse,
  JobPhase,
  JobStatus,
} from '../types/diagnosis';
import {
  formatDecimal,
  formatInteger,
  formatKernelHint,
  formatProgressMessage,
  formatThicknessMm,
  shortenSeriesUid,
} from '../utils/clinicalFormat';

export interface PendingSeriesSelection {
  uploadId: string;
  caseLabel: string;
  fast: boolean;
  inspect: InspectSeriesResponse;
}

interface InputStageProps {
  samples: DemoSample[];
  samplesLoading: boolean;
  samplesError: string | null;
  historyJobs: JobStatus[];
  historyLoading: boolean;
  activeJob: JobStatus | null;
  pendingSeries: PendingSeriesSelection | null;
  isBusy: boolean;
  resultLoading: boolean;
  cancellingJobId: string | null;
  uploadProgress: UploadProgress | null;
  actionError: string | null;
  onUploadFile: (
    file: File,
    opts: { caseLabel: string; fast: boolean; alwaysChooseSeries: boolean },
  ) => void;
  onConfirmSeries: (seriesUid: string | null) => void;
  onCancelPendingSeries: () => void;
  onRunSample: (sampleId: string) => void;
  onCancelJob: (jobId: string) => void;
  onOpenHistoryJob: (job: JobStatus) => void;
  onManualLoadResult: () => void;
  onReloadSamples: () => void;
  onReloadHistory: () => void;
  onResetError: () => void;
}

const JOB_PHASES: { key: JobPhase; label: string }[] = [
  { key: 'queued', label: 'Xếp hàng' },
  { key: 'reading_ct', label: 'Đọc CT 3D' },
  { key: 'segmenting', label: 'Phân đoạn đốt sống' },
  { key: 'classifying', label: 'Suy luận 3 Trụ cột' },
  { key: 'completed', label: 'Hoàn tất' },
];

function isValidCtFilename(name: string): boolean {
  const lower = name.toLowerCase();
  return lower.endsWith('.zip') || lower.endsWith('.nii.gz') || lower.endsWith('.nii');
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${formatDecimal(bytes / 1024, 1)} KB`;
  }
  return `${formatDecimal(bytes / (1024 * 1024), 1)} MB`;
}

function getFileExtensionLabel(name: string): string {
  const lower = name.toLowerCase();
  if (lower.endsWith('.nii.gz')) return '.nii.gz';
  if (lower.endsWith('.zip')) return '.zip';
  if (lower.endsWith('.nii')) return '.nii';
  return 'CT';
}

function formatElapsedMmSs(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function getSampleTagBadgeClass(tag: string): string {
  const u = tag.trim().toUpperCase();
  if (u === 'C' || u === 'A4' || u === 'B2' || u === 'B3') {
    return 'bg-rose-100 border-rose-200 text-rose-800 font-bold';
  }
  if (u === 'A3' || u === 'A2' || u === 'B1') {
    return 'bg-orange-100 border-orange-200 text-orange-800 font-bold';
  }
  if (u === 'A1') {
    return 'bg-amber-100 border-amber-200 text-amber-900 font-bold';
  }
  if (u === 'NORMAL' || u.includes('LÀNH')) {
    return 'bg-emerald-100 border-emerald-200 text-emerald-800 font-bold';
  }
  return 'bg-white border-slate-200 text-slate-600 font-medium';
}

function formatTimestamp(iso: string): string {
  try {
    return new Date(iso).toLocaleString('vi-VN', {
      hour: '2-digit',
      minute: '2-digit',
      day: '2-digit',
      month: '2-digit',
    });
  } catch {
    return iso;
  }
}

export function InputStage({
  samples,
  samplesLoading,
  samplesError,
  historyJobs,
  historyLoading,
  activeJob,
  pendingSeries,
  isBusy,
  resultLoading,
  cancellingJobId,
  uploadProgress,
  actionError,
  onUploadFile,
  onConfirmSeries,
  onCancelPendingSeries,
  onRunSample,
  onCancelJob,
  onOpenHistoryJob,
  onManualLoadResult,
  onReloadSamples,
  onReloadHistory,
  onResetError,
}: InputStageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [caseLabel, setCaseLabel] = useState('');
  const [fastMode, setFastMode] = useState(true);
  const [alwaysChooseSeries, setAlwaysChooseSeries] = useState(false);
  const [selectedSeriesUid, setSelectedSeriesUid] = useState<string>('');
  const [dragOver, setDragOver] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!pendingSeries) {
      setSelectedSeriesUid('');
      return;
    }
    setSelectedSeriesUid(
      pendingSeries.inspect.recommended_uid ||
        pendingSeries.inspect.series[0]?.uid ||
        '',
    );
  }, [pendingSeries]);

  const activeJobRunning =
    Boolean(activeJob) &&
    activeJob?.status !== 'completed' &&
    activeJob?.status !== 'failed' &&
    activeJob?.status !== 'cancelled';
  const isWaitingActive = activeJobRunning || Boolean(uploadProgress);

  useEffect(() => {
    if (!isWaitingActive) {
      setElapsedSec(0);
      return undefined;
    }
    const createdMs = activeJob?.created_at ? Date.parse(activeJob.created_at) : NaN;
    const startMs = Number.isFinite(createdMs) ? Math.min(Date.now(), createdMs) : Date.now();
    const update = () => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - startMs) / 1000)));
    };
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [isWaitingActive, activeJob?.job_id, activeJob?.created_at]);

  useEffect(() => {
    if (!pendingSeries) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !isBusy) onCancelPendingSeries();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [pendingSeries, isBusy, onCancelPendingSeries]);

  const handleChooseFile = (file: File | null) => {
    setFileError(null);
    onResetError();
    if (!file) return;
    if (!isValidCtFilename(file.name)) {
      setSelectedFile(null);
      setFileError('Định dạng không hợp lệ. Vui lòng chọn tệp .zip (DICOM), .nii.gz hoặc .nii.');
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0] || null;
    handleChooseFile(file);
  };

  const handleStartUpload = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile || isBusy) return;
    onUploadFile(selectedFile, {
      caseLabel,
      fast: fastMode,
      alwaysChooseSeries,
    });
  };

  const activePhaseIdx = activeJob
    ? JOB_PHASES.findIndex((p) => p.key === activeJob.status)
    : -1;

  return (
    <div className="space-y-6">
      {(actionError || fileError) && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-start justify-between gap-3">
          <div>
            <span className="font-semibold">Thông báo lỗi: </span>
            {fileError || actionError}
          </div>
          <button
            type="button"
            onClick={() => {
              setFileError(null);
              onResetError();
            }}
            className="text-xs font-semibold text-rose-700 hover:text-rose-900 cursor-pointer shrink-0"
          >
            Đóng
          </button>
        </div>
      )}

      {(uploadProgress || activeJob) && (
        <section
          className={`rounded-xl border border-slate-200 bg-white p-6 shadow-sm ${
            isWaitingActive ? 'max-w-3xl mx-auto my-4 ring-1 ring-cyan-200' : ''
          }`}
        >
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Tiến độ Xử lý Chẩn đoán Tự động
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                {uploadProgress && !activeJob
                  ? uploadProgress.stage === 'inspecting'
                    ? 'Đang giải nén và kiểm tra danh sách Series CT...'
                    : `Đang tải lên dữ liệu CT (${uploadProgress.pct}%)...`
                  : activeJob
                  ? `${activeJob.case_label || `Ca CT #${activeJob.job_id.slice(0, 8)}`} · ${formatProgressMessage(activeJob.message)}`
                  : ''}
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {isWaitingActive && (
                <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 text-xs font-mono font-semibold text-slate-700">
                  <span>Thời gian:</span>
                  <span>{formatElapsedMmSs(elapsedSec)}</span>
                </span>
              )}
              {activeJobRunning && activeJob && (
                <button
                  type="button"
                  disabled={cancellingJobId === activeJob.job_id}
                  onClick={() => onCancelJob(activeJob.job_id)}
                  className="rounded-lg border border-rose-300 bg-white hover:bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 transition cursor-pointer disabled:opacity-50"
                >
                  {cancellingJobId === activeJob.job_id ? 'Đang hủy...' : 'Hủy tác vụ'}
                </button>
              )}
              {activeJob?.status === 'completed' && (
                <button
                  type="button"
                  disabled={resultLoading}
                  onClick={onManualLoadResult}
                  className="rounded-lg bg-emerald-600 hover:bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-white transition cursor-pointer disabled:opacity-50"
                >
                  {resultLoading ? 'Đang mở kết quả...' : 'Xem kết quả'}
                </button>
              )}
              <span
                className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-semibold ${
                  activeJob?.status === 'failed'
                    ? 'bg-rose-100 text-rose-800'
                    : activeJob?.status === 'cancelled'
                    ? 'bg-slate-200 text-slate-700'
                    : activeJob?.status === 'completed'
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-cyan-100 text-cyan-800'
                }`}
              >
                {uploadProgress && !activeJob
                  ? uploadProgress.stage === 'inspecting'
                    ? 'Đang quét Series'
                    : `Tải lên ${uploadProgress.pct}%`
                  : activeJob?.status === 'failed'
                  ? 'Thất bại'
                  : activeJob?.status === 'cancelled'
                  ? 'Đã hủy'
                  : `${activeJob?.progress_pct ?? 0}%`}
              </span>
            </div>
          </div>

          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 mb-4">
            <div
              className={`h-full transition-all duration-300 ${
                activeJob?.status === 'failed'
                  ? 'bg-rose-500'
                  : activeJob?.status === 'cancelled'
                  ? 'bg-slate-400'
                  : activeJob?.status === 'completed'
                  ? 'bg-emerald-500'
                  : 'bg-cyan-600'
              }`}
              style={{
                width: `${uploadProgress && !activeJob ? uploadProgress.pct : activeJob?.progress_pct ?? 0}%`,
              }}
            />
          </div>

          {activeJob && (
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
              {JOB_PHASES.map((phase, idx) => {
                const isTerminatedBad =
                  activeJob.status === 'failed' || activeJob.status === 'cancelled';
                const isDone =
                  !isTerminatedBad && (activePhaseIdx > idx || activeJob.status === 'completed');
                const isCurrent =
                  !isTerminatedBad && activePhaseIdx === idx && activeJob.status !== 'completed';
                return (
                  <div
                    key={phase.key}
                    className={`rounded-lg border px-2.5 py-2 text-xs font-medium text-center ${
                      isDone
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                        : isCurrent
                        ? 'border-cyan-300 bg-cyan-50 text-cyan-900 ring-1 ring-cyan-300'
                        : 'border-slate-200 bg-slate-50 text-slate-400'
                    }`}
                  >
                    {idx + 1}. {phase.label}
                  </div>
                );
              })}
            </div>
          )}

          {activeJob?.status === 'failed' && activeJob.error && (
            <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              <strong>Chi tiết lỗi:</strong> {activeJob.error}
            </div>
          )}
        </section>
      )}

      {pendingSeries && (
        <div className="fixed inset-0 z-50 bg-slate-950/65 backdrop-blur-xs flex items-center justify-center p-4">
          <section className="w-full max-w-4xl rounded-xl border border-slate-200 bg-white p-5 shadow-xl space-y-4 max-h-[90vh] flex flex-col">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-100 pb-3">
              <div>
                <span className="inline-block rounded bg-cyan-100 px-2 py-0.5 text-[11px] font-semibold text-cyan-800 uppercase">
                  Phát hiện {pendingSeries.inspect.series.length} Series DICOM
                </span>
                <h2 className="mt-1 text-base font-bold text-slate-900">
                  Chọn Series CT cắt lớp trục để phân đoạn
                </h2>
                <p className="text-xs text-slate-600">
                  Hệ thống ưu tiên chuỗi Axial không lỗi hình học, lát mỏng và kernel xương rõ nét.
                </p>
              </div>
              <button
                type="button"
                disabled={isBusy}
                onClick={onCancelPendingSeries}
                className="self-start rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 cursor-pointer"
              >
                Đóng (Esc)
              </button>
            </div>

            <div className="overflow-auto rounded-lg border border-slate-200 flex-1">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                  <tr>
                    <th className="py-2.5 px-3">Chọn</th>
                    <th className="py-2.5 px-3">Trạng thái</th>
                    <th className="py-2.5 px-3">Số lát</th>
                    <th className="py-2.5 px-3">Ma trận</th>
                    <th className="py-2.5 px-3">Bề dày lát</th>
                    <th className="py-2.5 px-3">Kernel tái tạo</th>
                    <th className="py-2.5 px-3">Series UID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {pendingSeries.inspect.series.map((s) => {
                    const kernelInfo = formatKernelHint(s.kernel);
                    return (
                      <tr
                        key={s.uid}
                        onClick={() => setSelectedSeriesUid(s.uid)}
                        className={`cursor-pointer transition ${
                          selectedSeriesUid === s.uid ? 'bg-cyan-50/80' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 px-3">
                          <input
                            type="radio"
                            name="dicom-series"
                            checked={selectedSeriesUid === s.uid}
                            onChange={() => setSelectedSeriesUid(s.uid)}
                          />
                        </td>
                        <td className="py-2.5 px-3 space-x-1">
                          {s.recommended && (
                            <span className="inline-block rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                              Khuyên dùng
                            </span>
                          )}
                          {s.axial && !s.geometry_error ? (
                            <span className="inline-block rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700">
                              Axial
                            </span>
                          ) : (
                            <span className="inline-block rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                              {s.geometry_error || 'Không phải Axial'}
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 font-mono font-semibold">
                          {formatInteger(s.slices)}
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {s.rows}×{s.columns}
                        </td>
                        <td className="py-2.5 px-3 font-mono font-semibold text-slate-800">
                          {formatThicknessMm(s.thickness)}
                        </td>
                        <td className="py-2.5 px-3">
                          <span className="font-medium text-slate-900">{kernelInfo.label}</span>
                          {kernelInfo.badge && (
                            <span className="ml-1.5 inline-block rounded bg-cyan-50 border border-cyan-200 px-1.5 py-0.5 text-[10px] font-medium text-cyan-800">
                              {kernelInfo.badge}
                            </span>
                          )}
                        </td>
                        <td
                          title={s.uid}
                          className="py-2.5 px-3 font-mono text-[11px] text-slate-500"
                        >
                          {shortenSeriesUid(s.uid)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="flex justify-end gap-2 pt-2 border-t border-slate-100">
              <button
                type="button"
                disabled={isBusy}
                onClick={onCancelPendingSeries}
                className="rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-4 py-2 text-xs font-semibold text-slate-700 cursor-pointer"
              >
                Hủy chọn
              </button>
              <button
                type="button"
                disabled={isBusy || !selectedSeriesUid}
                onClick={() => onConfirmSeries(selectedSeriesUid || null)}
                className="rounded-lg bg-cyan-700 hover:bg-cyan-600 disabled:bg-slate-300 px-5 py-2 text-xs font-semibold text-white cursor-pointer"
              >
                Chạy phân đoạn Series đã chọn
              </button>
            </div>
          </section>
        </div>
      )}

      {!isWaitingActive && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: CT Upload */}
          <section className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm flex flex-col justify-between">
            <form onSubmit={handleStartUpload} className="space-y-4">
              <div>
                <span className="inline-block rounded-md bg-cyan-50 px-2 py-0.5 text-[11px] font-semibold text-cyan-700 uppercase tracking-wide">
                  Tải ảnh CT mới
                </span>
                <h2 className="mt-1 text-base font-semibold text-slate-900">
                  Tải lên Ca chụp CT (.zip / .nii.gz)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Hỗ trợ tệp <code>.zip</code> (thư mục DICOM) hoặc <code>.nii.gz</code> / <code>.nii</code> dung lượng lớn.
                </p>
              </div>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => !isBusy && fileInputRef.current?.click()}
                className={`rounded-xl border-2 border-dashed p-6 text-center transition cursor-pointer ${
                  dragOver
                    ? 'border-cyan-500 bg-cyan-50/70'
                    : selectedFile
                    ? 'border-emerald-400 bg-emerald-50/40'
                    : 'border-slate-300 bg-slate-50 hover:border-cyan-400 hover:bg-slate-100/70'
                } ${isBusy ? 'opacity-60 pointer-events-none' : ''}`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".zip,.nii,.nii.gz,.gz"
                  className="hidden"
                  onChange={(e) => handleChooseFile(e.target.files?.[0] || null)}
                />
                {selectedFile ? (
                  <div className="space-y-1">
                    <div className="text-sm font-semibold text-emerald-800">
                      Tệp CT đã chọn ({getFileExtensionLabel(selectedFile.name)}) ·{' '}
                      {formatFileSize(selectedFile.size)}
                    </div>
                    <div className="text-xs text-slate-600">
                      {Math.max(1, Math.ceil(selectedFile.size / CHUNK_SIZE_BYTES))} gói truyền tải · Tên tệp gốc đã được ẩn danh
                    </div>
                    <div className="text-[11px] text-cyan-700 font-medium pt-1">
                      Nhấn để đổi tệp khác
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    <div className="text-sm font-medium text-slate-700">
                      Kéo thả tệp CT vào đây hoặc bấm để chọn
                    </div>
                    <div className="text-xs text-slate-500">
                      Chấp nhận <code>.zip</code> (DICOM), <code>.nii.gz</code>, <code>.nii</code>
                    </div>
                  </div>
                )}
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Nhãn ca ẩn danh (tùy chọn)
                </label>
                <input
                  type="text"
                  value={caseLabel}
                  onChange={(e) => setCaseLabel(e.target.value)}
                  disabled={isBusy}
                  maxLength={80}
                  placeholder="Ví dụ: Case-Demo-01 (không nhập họ tên thật)"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder-slate-400 focus:border-cyan-500 focus:outline-none disabled:bg-slate-100"
                />
              </div>

              <div>
                <span className="block text-xs font-medium text-slate-700 mb-1.5">
                  Chế độ phân đoạn đốt sống 3D
                </span>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => setFastMode(true)}
                    className={`rounded-lg border px-3 py-2 text-left transition cursor-pointer ${
                      fastMode
                        ? 'border-cyan-600 bg-cyan-50 text-cyan-950 ring-1 ring-cyan-500'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-semibold">Nhanh (3 mm)</div>
                    <div className="text-[11px] text-slate-500">~1–2 phút · Khuyên dùng</div>
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => setFastMode(false)}
                    className={`rounded-lg border px-3 py-2 text-left transition cursor-pointer ${
                      !fastMode
                        ? 'border-cyan-600 bg-cyan-50 text-cyan-950 ring-1 ring-cyan-500'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-semibold">Chi tiết (1.5 mm)</div>
                    <div className="text-[11px] text-slate-500">~4–6 phút · Độ phân giải cao</div>
                  </button>
                </div>
              </div>

              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={alwaysChooseSeries}
                  disabled={isBusy}
                  onChange={(e) => setAlwaysChooseSeries(e.target.checked)}
                  className="rounded border-slate-300 text-cyan-700 focus:ring-cyan-500"
                />
                <span>Luôn hỏi chọn Series trước khi phân đoạn (tệp .zip DICOM)</span>
              </label>

              <button
                type="submit"
                disabled={!selectedFile || isBusy}
                className="w-full rounded-lg bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 px-4 py-2.5 text-sm font-semibold text-white transition cursor-pointer disabled:cursor-not-allowed"
              >
                {isBusy ? 'Đang xử lý...' : 'Tải lên & Chạy Chẩn đoán AI'}
              </button>
            </form>
          </section>

          {/* Right: Instant Demo Samples */}
          <section className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center justify-between gap-3 mb-4">
              <div>
                <span className="inline-block rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 uppercase tracking-wide">
                  Demo tức thì
                </span>
                <h2 className="mt-1 text-base font-semibold text-slate-900">
                  Chọn nhanh Ca mẫu Ẩn danh
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Chạy trên dữ liệu đốt sống đã định vị sẵn — suy luận 3 Trụ cột AI trong vài giây.
                </p>
              </div>
              <button
                type="button"
                onClick={onReloadSamples}
                disabled={samplesLoading || isBusy}
                className="rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 transition cursor-pointer disabled:opacity-50"
              >
                Làm mới
              </button>
            </div>

            {samplesLoading ? (
              <div className="py-12 text-center text-sm text-slate-500">
                Đang tải danh sách ca mẫu từ máy chủ...
              </div>
            ) : samplesError ? (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">
                Không thể tải danh sách ca mẫu: {samplesError}
              </div>
            ) : samples.length === 0 ? (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-6 text-center text-xs text-slate-500">
                Chưa có ca mẫu nào được cấu hình trên máy chủ.
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                {samples.map((sample) => (
                  <div
                    key={sample.sample_id}
                    className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 flex flex-col justify-between gap-3 hover:border-cyan-300 hover:bg-white transition"
                  >
                    <div className="space-y-1.5">
                      <div className="flex items-start justify-between gap-2">
                        <h3 className="text-sm font-semibold text-slate-900 leading-snug">
                          {sample.title}
                        </h3>
                        <span
                          className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            sample.available
                              ? 'bg-emerald-100 text-emerald-800'
                              : 'bg-slate-200 text-slate-600'
                          }`}
                        >
                          {sample.available ? 'Sẵn sàng' : 'Thiếu tệp'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600 leading-relaxed line-clamp-2">
                        {sample.description}
                      </p>
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {sample.tags
                          .filter((t) => !t.toLowerCase().includes('pre-seg'))
                          .map((tag) => (
                            <span
                              key={tag}
                              className={`rounded border px-2 py-0.5 text-[11px] ${getSampleTagBadgeClass(
                                tag,
                              )}`}
                            >
                              {tag}
                            </span>
                          ))}
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={!sample.available || isBusy}
                      onClick={() => onRunSample(sample.sample_id)}
                      className="w-full rounded-lg bg-cyan-700 hover:bg-cyan-600 disabled:bg-slate-300 px-3 py-2 text-xs font-semibold text-white transition cursor-pointer disabled:cursor-not-allowed"
                    >
                      Chạy chẩn đoán ngay
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {/* Recent Anonymized Jobs History */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Lịch sử Phiên Chẩn đoán Gần đây
            </h2>
            <p className="text-xs text-slate-500">
              Chỉ hiển thị nhãn ca ẩn danh (không lưu hay hiển thị tên tệp gốc của người bệnh).
            </p>
          </div>
          <button
            type="button"
            disabled={historyLoading}
            onClick={onReloadHistory}
            className="self-start sm:self-auto rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 transition cursor-pointer disabled:opacity-50"
          >
            {historyLoading ? 'Đang tải...' : 'Làm mới lịch sử'}
          </button>
        </div>

        {historyJobs.length === 0 ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
            Chưa có phiên xử lý nào trong bộ nhớ tạm.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-2 px-3">Nhãn ca ẩn danh</th>
                  <th className="py-2 px-3">Mã phiên</th>
                  <th className="py-2 px-3">Thời điểm</th>
                  <th className="py-2 px-3">Trạng thái</th>
                  <th className="py-2 px-3">MPR 3D</th>
                  <th className="py-2 px-3 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {historyJobs.map((job) => {
                  const running =
                    job.status === 'queued' ||
                    job.status === 'reading_ct' ||
                    job.status === 'segmenting' ||
                    job.status === 'classifying';
                  return (
                    <tr key={job.job_id} className="hover:bg-slate-50">
                      <td className="py-2 px-3 font-semibold text-slate-900">
                        {job.case_label || `Ca CT #${job.job_id.slice(0, 8)}`}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-500">
                        {job.job_id.slice(0, 8)}
                      </td>
                      <td className="py-2 px-3 text-slate-600">
                        {formatTimestamp(job.created_at)}
                      </td>
                      <td className="py-2 px-3">
                        <span
                          className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            job.status === 'completed'
                              ? 'bg-emerald-100 text-emerald-800'
                              : job.status === 'failed'
                              ? 'bg-rose-100 text-rose-800'
                              : job.status === 'cancelled'
                              ? 'bg-slate-200 text-slate-700'
                              : 'bg-cyan-100 text-cyan-800'
                          }`}
                        >
                          {job.status === 'completed'
                            ? 'Hoàn tất'
                            : job.status === 'failed'
                            ? 'Lỗi'
                            : job.status === 'cancelled'
                            ? 'Đã hủy'
                            : `${job.progress_pct}%`}
                        </span>
                      </td>
                      <td className="py-2 px-3 text-slate-600">
                        {job.mpr_ready ? 'Sẵn sàng' : '—'}
                      </td>
                      <td className="py-2 px-3 text-right space-x-2">
                        {(job.status === 'completed' || running) && (
                          <button
                            type="button"
                            onClick={() => onOpenHistoryJob(job)}
                            className="rounded bg-cyan-700 hover:bg-cyan-600 px-2.5 py-1 text-[11px] font-semibold text-white cursor-pointer"
                          >
                            {job.status === 'completed' ? 'Mở kết quả' : 'Theo dõi'}
                          </button>
                        )}
                        {running && (
                          <button
                            type="button"
                            disabled={cancellingJobId === job.job_id}
                            onClick={() => onCancelJob(job.job_id)}
                            className="rounded border border-rose-300 bg-white hover:bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 cursor-pointer disabled:opacity-50"
                          >
                            Hủy
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
