import { useEffect, useRef, useState } from 'react';
import { CHUNK_SIZE_BYTES, extractInputPatientName, type UploadProgress } from '../api/client';
import type {
  DemoSample,
  FolderFileEntry,
  InspectSeriesResponse,
  JobPhase,
  JobStatus,
  SelectedUploadInput,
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
  extractedName: string;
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
  anonymizePatient: boolean;
  jobSourceNames: Record<string, string>;
  onToggleAnonymize: (next: boolean) => void;
  onUploadInput: (
    input: SelectedUploadInput,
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

const OS_JUNK_BASENAMES = new Set(['.ds_store', 'thumbs.db', 'desktop.ini']);

function isIgnoredRelativePath(relPath: string): boolean {
  const parts = relPath.replace(/\\/g, '/').split('/').filter(Boolean);
  if (parts.length === 0) return true;
  const base = parts[parts.length - 1];
  return (
    parts.includes('__MACOSX') ||
    base.startsWith('._') ||
    OS_JUNK_BASENAMES.has(base.toLowerCase())
  );
}

interface MinimalFileEntry {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  file?: (cb: (f: File) => void, err?: (e: unknown) => void) => void;
  createReader?: () => {
    readEntries: (cb: (entries: MinimalFileEntry[]) => void, err?: (e: unknown) => void) => void;
  };
}

async function readEntryFiles(entry: MinimalFileEntry, prefix = ''): Promise<FolderFileEntry[]> {
  if (entry.isFile && entry.file) {
    const file = await new Promise<File>((resolve, reject) => {
      entry.file!(resolve, reject);
    });
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (isIgnoredRelativePath(rel)) return [];
    return [{ file, relativePath: rel }];
  }
  if (entry.isDirectory && entry.createReader) {
    const reader = entry.createReader();
    const allEntries: MinimalFileEntry[] = [];
    // readEntries may return chunks of <= 100 entries per call
    while (true) {
      const batch = await new Promise<MinimalFileEntry[]>((resolve, reject) => {
        reader.readEntries(resolve, reject);
      });
      if (batch.length === 0) break;
      allEntries.push(...batch);
    }
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    const nested = await Promise.all(allEntries.map((child) => readEntryFiles(child, nextPrefix)));
    return nested.flat();
  }
  return [];
}

function getSampleTagBadgeClass(tag: string): string {
  const u = tag.trim().toUpperCase();
  if (u === 'C' || u === 'B3' || u === 'B2' || u === 'A4') {
    return 'bg-rose-100 border-rose-200 text-rose-800 font-bold';
  }
  if (u === 'A3' || u === 'A2' || u === 'B1') {
    return 'bg-orange-100 border-orange-200 text-orange-800 font-bold';
  }
  if (u === 'A1') {
    return 'bg-amber-100 border-amber-200 text-amber-900 font-bold';
  }
  if (u === 'A0') {
    return 'bg-sky-100 border-sky-200 text-sky-800 font-bold';
  }
  if (u === 'NORMAL' || u.includes('LÀNH')) {
    return 'bg-emerald-100 border-emerald-200 text-emerald-800 font-bold';
  }
  return 'bg-white border-slate-200 text-slate-600 font-medium';
}

const AOSPINE_CLASS_ORDER = new Set(['A0', 'A1', 'A2', 'A3', 'A4', 'B1', 'B2', 'B3', 'C', 'NORMAL']);

function splitSampleTags(tags: string[]): { classTag: string; regionTag: string | null } {
  let classTag = '';
  let regionTag: string | null = null;
  for (const t of tags) {
    const clean = t.trim();
    const upper = clean.toUpperCase();
    if (!classTag && AOSPINE_CLASS_ORDER.has(upper)) {
      classTag = clean;
    } else if (!clean.toLowerCase().includes('pre-seg') && !regionTag) {
      regionTag = clean;
    }
  }
  return { classTag: classTag || tags[0] || 'CT', regionTag };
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
  anonymizePatient,
  jobSourceNames,
  onToggleAnonymize,
  onUploadInput,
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
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedInput, setSelectedInput] = useState<SelectedUploadInput | null>(null);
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
      setSelectedInput(null);
      setFileError('Định dạng không hợp lệ. Vui lòng chọn tệp .zip (DICOM), .nii.gz hoặc .nii.');
      return;
    }
    setSelectedInput({
      kind: 'file',
      file,
      rawName: file.name,
      totalSize: file.size,
    });
  };

  const handleChooseFolderFiles = (fileList: FileList | null) => {
    setFileError(null);
    onResetError();
    if (!fileList || fileList.length === 0) return;

    const entries: FolderFileEntry[] = [];
    let detectedFolderName = '';
    for (let i = 0; i < fileList.length; i += 1) {
      const f = fileList[i];
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
      if (isIgnoredRelativePath(rel)) continue;
      if (!detectedFolderName && rel.includes('/')) {
        detectedFolderName = rel.split('/')[0];
      }
      entries.push({ file: f, relativePath: rel });
    }

    if (entries.length === 0) {
      setSelectedInput(null);
      setFileError('Thư mục đã chọn không chứa tệp dữ liệu hợp lệ.');
      return;
    }

    const totalSize = entries.reduce((sum, item) => sum + item.file.size, 0);
    setSelectedInput({
      kind: 'folder',
      folderName: detectedFolderName || 'dicom_folder',
      rawName: detectedFolderName || 'dicom_folder',
      files: entries,
      totalSize,
    });
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    setFileError(null);
    onResetError();

    const items = e.dataTransfer.items;
    if (items && items.length > 0) {
      const entries: MinimalFileEntry[] = [];
      for (let i = 0; i < items.length; i += 1) {
        const webkitGetter = (
          items[i] as DataTransferItem & { webkitGetAsEntry?: () => MinimalFileEntry | null }
        ).webkitGetAsEntry;
        const entry = webkitGetter ? webkitGetter.call(items[i]) : null;
        if (entry) entries.push(entry);
      }

      const hasDir = entries.some((entry) => entry.isDirectory);
      if (hasDir || entries.length > 1) {
        try {
          const nested = await Promise.all(entries.map((entry) => readEntryFiles(entry)));
          const flat = nested.flat();
          if (flat.length === 0) {
            setSelectedInput(null);
            setFileError('Thư mục kéo thả không chứa tệp dữ liệu hợp lệ.');
            return;
          }
          const dirEntry = entries.find((entry) => entry.isDirectory);
          const folderName = dirEntry?.name || 'dicom_folder';
          const totalSize = flat.reduce((sum, item) => sum + item.file.size, 0);
          setSelectedInput({
            kind: 'folder',
            folderName,
            rawName: folderName,
            files: flat,
            totalSize,
          });
          return;
        } catch {
          setFileError('Không đọc được thư mục vừa kéo thả. Vui lòng dùng nút Chọn thư mục.');
          return;
        }
      }
    }

    const file = e.dataTransfer.files?.[0] || null;
    handleChooseFile(file);
  };

  const handleStartUpload = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedInput || isBusy) return;
    onUploadInput(selectedInput, {
      caseLabel,
      fast: fastMode,
      alwaysChooseSeries,
    });
  };

  const getDisplayJobName = (job: JobStatus): string => {
    const fallback = job.case_label || `Ca CT #${job.job_id.slice(0, 8)}`;
    if (anonymizePatient) return fallback;
    return job.patient_name || jobSourceNames[job.job_id] || fallback;
  };

  const extractedInputName = selectedInput
    ? extractInputPatientName(selectedInput.rawName)
    : '';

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
                  ? `${getDisplayJobName(activeJob)} · ${formatProgressMessage(activeJob.message)}`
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
                  Tải lên Ca chụp CT (Thư mục / .zip / .nii.gz)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Hỗ trợ chọn trực tiếp thư mục DICOM, tệp <code>.zip</code> hoặc <code>.nii.gz</code> / <code>.nii</code>.
                </p>
              </div>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => void handleDrop(e)}
                className={`rounded-xl border-2 border-dashed p-5 text-center transition ${
                  dragOver
                    ? 'border-cyan-500 bg-cyan-50/70'
                    : selectedInput
                    ? 'border-emerald-400 bg-emerald-50/40'
                    : 'border-slate-300 bg-slate-50 hover:border-cyan-400 hover:bg-slate-100/70'
                } ${isBusy ? 'opacity-60 pointer-events-none' : ''}`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".zip,.nii,.nii.gz,.gz"
                  className="hidden"
                  onChange={(e) => {
                    handleChooseFile(e.target.files?.[0] || null);
                    e.target.value = '';
                  }}
                />
                <input
                  ref={folderInputRef}
                  type="file"
                  multiple
                  className="hidden"
                  {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
                  onChange={(e) => {
                    handleChooseFolderFiles(e.target.files);
                    e.target.value = '';
                  }}
                />
                {selectedInput ? (
                  <div className="space-y-2">
                    <div className="text-sm font-semibold text-emerald-800">
                      {selectedInput.kind === 'folder'
                        ? anonymizePatient
                          ? `Thư mục CT đã chọn · ${formatInteger(selectedInput.files.length)} tệp · ${formatFileSize(selectedInput.totalSize)}`
                          : `Thư mục: ${selectedInput.folderName} · ${formatInteger(selectedInput.files.length)} tệp · ${formatFileSize(selectedInput.totalSize)}`
                        : anonymizePatient
                        ? `Tệp CT đã chọn (${getFileExtensionLabel(selectedInput.file.name)}) · ${formatFileSize(selectedInput.totalSize)}`
                        : `Tệp: ${selectedInput.file.name} · ${formatFileSize(selectedInput.totalSize)}`}
                    </div>
                    <div className="text-xs text-slate-600">
                      {selectedInput.kind === 'folder'
                        ? anonymizePatient
                          ? 'Tên thư mục gốc đang được ẩn danh'
                          : 'Đang hiển thị tên thư mục bệnh nhân'
                        : `${Math.max(1, Math.ceil(selectedInput.totalSize / CHUNK_SIZE_BYTES))} gói truyền tải · ${
                            anonymizePatient ? 'Tên tệp gốc đang được ẩn danh' : 'Đang hiển thị tên tệp gốc'
                          }`}
                    </div>
                    <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="rounded-md border border-slate-300 bg-white hover:bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 cursor-pointer"
                      >
                        Đổi tệp
                      </button>
                      <button
                        type="button"
                        onClick={() => folderInputRef.current?.click()}
                        className="rounded-md border border-slate-300 bg-white hover:bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 cursor-pointer"
                      >
                        Đổi thư mục
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedInput(null)}
                        className="rounded-md px-2 py-1 text-[11px] font-medium text-rose-700 hover:bg-rose-50 cursor-pointer"
                      >
                        Xóa
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="space-y-1">
                      <div className="text-sm font-medium text-slate-700">
                        Kéo thả tệp CT hoặc thư mục DICOM vào đây
                      </div>
                      <div className="text-xs text-slate-500">
                        Chấp nhận thư mục DICOM, <code>.zip</code>, <code>.nii.gz</code>, <code>.nii</code>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center justify-center gap-2">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-xs transition cursor-pointer"
                      >
                        Chọn tệp
                      </button>
                      <button
                        type="button"
                        onClick={() => folderInputRef.current?.click()}
                        className="rounded-lg border border-cyan-300 bg-cyan-50 hover:bg-cyan-100 px-3 py-1.5 text-xs font-semibold text-cyan-800 shadow-xs transition cursor-pointer"
                      >
                        Chọn thư mục
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <div className="space-y-2">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Nhãn ca (tùy chọn)
                  </label>
                  <input
                    type="text"
                    value={caseLabel}
                    onChange={(e) => setCaseLabel(e.target.value)}
                    disabled={isBusy}
                    maxLength={80}
                    placeholder={
                      !anonymizePatient && extractedInputName
                        ? `Để trống sẽ dùng tên đầu vào: ${extractedInputName}`
                        : 'Ví dụ: Case-Demo-01 (không nhập họ tên thật)'
                    }
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder-slate-400 focus:border-cyan-500 focus:outline-none disabled:bg-slate-100"
                  />
                </div>

                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={anonymizePatient}
                    disabled={isBusy}
                    onChange={(e) => onToggleAnonymize(e.target.checked)}
                    className="rounded border-slate-300 text-cyan-700 focus:ring-cyan-500"
                  />
                  <span>Ẩn danh bệnh nhân (ẩn tên thư mục / tệp .zip đầu vào)</span>
                </label>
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
                <span>Luôn hỏi chọn Series trước khi phân đoạn (.zip / thư mục DICOM)</span>
              </label>

              <button
                type="submit"
                disabled={!selectedInput || isBusy}
                className="w-full rounded-lg bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 px-4 py-2.5 text-sm font-semibold text-white transition cursor-pointer disabled:cursor-not-allowed"
              >
                {isBusy ? 'Đang xử lý...' : 'Tải lên & Chạy Chẩn đoán AI'}
              </button>
            </form>
          </section>

          {/* Right: Compact AO Spine Sample List (3A) */}
          <section className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center justify-between gap-3 mb-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Ca mẫu theo phân loại AO Spine
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Bấm trực tiếp vào một dòng để chạy chẩn đoán nhanh trên dữ liệu đã định vị sẵn.
                </p>
              </div>
              <button
                type="button"
                onClick={onReloadSamples}
                disabled={samplesLoading || isBusy}
                className="rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 transition cursor-pointer disabled:opacity-50 shrink-0"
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
              <div className="divide-y divide-slate-100 rounded-xl border border-slate-200 overflow-hidden bg-white">
                {samples.map((sample) => {
                  const { classTag, regionTag } = splitSampleTags(sample.tags);
                  const runnable = sample.available && !isBusy;
                  return (
                    <button
                      key={sample.sample_id}
                      type="button"
                      disabled={!runnable}
                      onClick={() => onRunSample(sample.sample_id)}
                      className={`group w-full flex items-center gap-3 px-3.5 py-2.5 text-left transition ${
                        sample.available
                          ? 'hover:bg-cyan-50/60 cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed'
                          : 'bg-slate-50/70 opacity-60 cursor-not-allowed'
                      }`}
                    >
                      <span
                        className={`w-14 shrink-0 rounded-md border px-1.5 py-1 text-center text-xs ${getSampleTagBadgeClass(
                          classTag,
                        )}`}
                      >
                        {classTag}
                      </span>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-slate-900 truncate">
                            {sample.title}
                          </span>
                          {regionTag && (
                            <span className="shrink-0 text-[11px] font-medium text-slate-400">
                              {regionTag}
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-slate-500 truncate mt-0.5">
                          {sample.description}
                        </p>
                      </div>
                      <span
                        className={`shrink-0 text-xs font-semibold ${
                          sample.available
                            ? 'text-cyan-700 group-hover:text-cyan-900'
                            : 'text-slate-400 font-normal'
                        }`}
                      >
                        {sample.available ? 'Chạy →' : 'Chưa có dữ liệu'}
                      </span>
                    </button>
                  );
                })}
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
              {anonymizePatient
                ? 'Chỉ hiển thị nhãn ca ẩn danh (tên tệp/thư mục gốc đang được ẩn).'
                : 'Đang hiển thị tên bệnh nhân từ tên thư mục / tệp đầu vào khi có.'}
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
                  <th className="py-2 px-3">
                    {anonymizePatient ? 'Nhãn ca ẩn danh' : 'Tên bệnh nhân / Nhãn ca'}
                  </th>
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
                        {getDisplayJobName(job)}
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
