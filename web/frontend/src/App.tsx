import { useCallback, useEffect, useState } from 'react';
import {
  ApiError,
  cancelJob,
  completeUploadSession,
  extractInputPatientName,
  fetchHealth,
  fetchJobResult,
  fetchJobStatus,
  fetchJobs,
  fetchSamples,
  getStoredAnonymizePreference,
  getStoredApiKey,
  getStoredJobSourceNames,
  inspectUploadSeries,
  runSample,
  saveJobSourceName,
  setStoredAnonymizePreference,
  setStoredApiKey,
  uploadFileChunks,
  uploadFolderFiles,
  type UploadProgress,
} from './api/client';
import { DiagnosisView } from './components/DiagnosisView';
import { HeaderBar } from './components/HeaderBar';
import { InputStage, type PendingSeriesSelection } from './components/InputStage';
import type {
  DemoSample,
  DiagnosisResult,
  HealthStatus,
  JobStatus,
  SelectedUploadInput,
} from './types/diagnosis';

const INITIAL_HEALTH: HealthStatus = {
  status: 'offline',
  totalseg_available: false,
  model_loaded: false,
  prototype_bank_loaded: false,
  api_key_required: false,
  job_ttl_hours: 2,
};

export function App() {
  const [health, setHealth] = useState<HealthStatus>(INITIAL_HEALTH);
  const [apiKey, setApiKey] = useState<string>(() => getStoredApiKey());
  const [needsApiKey, setNeedsApiKey] = useState(false);
  const [anonymizePatient, setAnonymizePatient] = useState<boolean>(() =>
    getStoredAnonymizePreference(),
  );
  const [jobSourceNames, setJobSourceNames] = useState<Record<string, string>>(() =>
    getStoredJobSourceNames(),
  );

  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(false);
  const [samplesError, setSamplesError] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [historyJobs, setHistoryJobs] = useState<JobStatus[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [pendingSeries, setPendingSeries] = useState<PendingSeriesSelection | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [resultLoading, setResultLoading] = useState(false);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [result, setResult] = useState<DiagnosisResult | null>(null);

  const loadJobsHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const items = await fetchJobs(20);
      setHistoryJobs(items);
    } catch {
      // Ignore silent history refresh failures; surfaced via primary requests
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const loadHealthAndSamples = useCallback(async () => {
    const h = await fetchHealth();
    setHealth(h);
    if (h.status !== 'ok') {
      setSamplesError('Máy chủ AI chưa sẵn sàng (Offline). Hãy chạy start_web_backend.bat.');
      return;
    }

    setSamplesLoading(true);
    setSamplesError(null);
    try {
      const [items, jobs] = await Promise.all([fetchSamples(), fetchJobs(20)]);
      setSamples(items);
      setHistoryJobs(jobs);
      setNeedsApiKey(false);
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 401) {
        setNeedsApiKey(true);
        setSamplesError('Yêu cầu Demo Access Key hợp lệ để truy cập danh sách ca mẫu.');
      } else {
        setSamplesError(err instanceof Error ? err.message : 'Lỗi tải danh sách ca mẫu.');
      }
    } finally {
      setSamplesLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealthAndSamples();
  }, [loadHealthAndSamples]);

  // 1) Poll trạng thái job nền (chỉ phụ thuộc job_id, dùng setTimeout tránh chồng request)
  useEffect(() => {
    const jobId = activeJob?.job_id;
    if (!jobId) return undefined;
    if (
      activeJob.status === 'completed' ||
      activeJob.status === 'failed' ||
      activeJob.status === 'cancelled'
    ) {
      return undefined;
    }

    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const next = await fetchJobStatus(jobId);
        if (cancelled) return;
        setActiveJob(next);
        if (
          next.status !== 'completed' &&
          next.status !== 'failed' &&
          next.status !== 'cancelled'
        ) {
          timerId = window.setTimeout(() => void poll(), 1500);
        } else {
          void loadJobsHistory();
        }
      } catch (err: unknown) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          setNeedsApiKey(true);
        }
        setActionError(
          err instanceof Error ? err.message : 'Mất kết nối khi kiểm tra tiến độ job.',
        );
      }
    };

    timerId = window.setTimeout(() => void poll(), 1500);

    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [activeJob?.job_id, loadJobsHistory]);

  // 2) Tải kết quả độc lập ngay khi job đạt 'completed' (không bị hủy bởi cleanup của polling)
  useEffect(() => {
    if (!activeJob || activeJob.status !== 'completed') return undefined;
    if (result && result.job_id === activeJob.job_id) return undefined;

    let cancelled = false;
    setResultLoading(true);
    fetchJobResult(activeJob.job_id)
      .then((diag) => {
        if (!cancelled) {
          setResult(diag);
          setActionError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          if (err instanceof ApiError && err.status === 401) {
            setNeedsApiKey(true);
          }
          setActionError(
            err instanceof Error ? err.message : 'Không tải được kết quả chẩn đoán.',
          );
        }
      })
      .finally(() => {
        if (!cancelled) setResultLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeJob?.job_id, activeJob?.status, result]);

  const handleManualLoadResult = async () => {
    if (!activeJob) return;
    setResultLoading(true);
    setActionError(null);
    try {
      const diag = await fetchJobResult(activeJob.job_id);
      setResult(diag);
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 401) {
        setNeedsApiKey(true);
      }
      setActionError(err instanceof Error ? err.message : 'Không tải được kết quả chẩn đoán.');
    } finally {
      setResultLoading(false);
    }
  };

  const handleSaveApiKey = (newKey: string) => {
    setStoredApiKey(newKey);
    setApiKey(newKey.trim());
    setNeedsApiKey(false);
    setActionError(null);
    void loadHealthAndSamples();
  };

  const handleToggleAnonymize = (next: boolean) => {
    setStoredAnonymizePreference(next);
    setAnonymizePatient(next);
  };

  const handleUploadInput = async (
    input: SelectedUploadInput,
    opts: { caseLabel: string; fast: boolean; alwaysChooseSeries: boolean },
  ) => {
    setActionError(null);
    setResult(null);
    setActiveJob(null);
    setPendingSeries(null);
    setIsUploading(true);
    setUploadProgress({ chunkIndex: 0, totalChunks: 1, pct: 0, stage: 'uploading' });
    const extractedName = extractInputPatientName(input.rawName);
    try {
      let uploadId: string;
      let shouldInspectSeries = false;

      if (input.kind === 'folder') {
        uploadId = await uploadFolderFiles(input.folderName, input.files, (p) =>
          setUploadProgress(p),
        );
        shouldInspectSeries = true;
      } else {
        uploadId = await uploadFileChunks(input.file, (p) => setUploadProgress(p));
        shouldInspectSeries = input.file.name.toLowerCase().endsWith('.zip');
      }

      let selectedSeriesUid: string | null = null;
      if (shouldInspectSeries) {
        setUploadProgress({ chunkIndex: 1, totalChunks: 1, pct: 100, stage: 'inspecting' });
        const inspect = await inspectUploadSeries(uploadId);
        const validAxial = inspect.series.filter((s) => s.axial && !s.geometry_error);
        if (
          inspect.series.length > 0 &&
          (opts.alwaysChooseSeries || validAxial.length >= 2 || !inspect.recommended_uid)
        ) {
          setPendingSeries({
            uploadId,
            caseLabel: opts.caseLabel,
            extractedName,
            fast: opts.fast,
            inspect,
          });
          setUploadProgress(null);
          return;
        }
        selectedSeriesUid = inspect.recommended_uid;
      }

      const job = await completeUploadSession(uploadId, {
        caseLabel: opts.caseLabel,
        patientName: anonymizePatient ? null : extractedName,
        fast: opts.fast,
        seriesUid: selectedSeriesUid,
      });
      if (extractedName) {
        setJobSourceNames(saveJobSourceName(job.job_id, extractedName));
      }
      setActiveJob(job);
      setUploadProgress(null);
      void loadJobsHistory();
    } catch (err: unknown) {
      setUploadProgress(null);
      if (err instanceof ApiError && err.status === 401) {
        setNeedsApiKey(true);
      }
      setActionError(err instanceof Error ? err.message : 'Tải lên thất bại.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleConfirmSeries = async (seriesUid: string | null) => {
    if (!pendingSeries) return;
    setActionError(null);
    setIsUploading(true);
    try {
      const job = await completeUploadSession(pendingSeries.uploadId, {
        caseLabel: pendingSeries.caseLabel,
        patientName: anonymizePatient ? null : pendingSeries.extractedName,
        fast: pendingSeries.fast,
        seriesUid,
      });
      if (pendingSeries.extractedName) {
        setJobSourceNames(saveJobSourceName(job.job_id, pendingSeries.extractedName));
      }
      setPendingSeries(null);
      setActiveJob(job);
      void loadJobsHistory();
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 401) {
        setNeedsApiKey(true);
      }
      setActionError(err instanceof Error ? err.message : 'Không thể bắt đầu phân đoạn Series.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleRunSample = async (sampleId: string) => {
    setActionError(null);
    setResult(null);
    setPendingSeries(null);
    setUploadProgress(null);
    try {
      const job = await runSample(sampleId);
      setActiveJob(job);
      void loadJobsHistory();
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 401) {
        setNeedsApiKey(true);
      }
      setActionError(err instanceof Error ? err.message : 'Không thể chạy ca mẫu.');
    }
  };

  const handleCancelJob = async (jobId: string) => {
    setCancellingJobId(jobId);
    setActionError(null);
    try {
      const updated = await cancelJob(jobId);
      if (activeJob?.job_id === jobId) {
        setActiveJob(updated);
      }
      void loadJobsHistory();
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : 'Không thể hủy tác vụ.');
    } finally {
      setCancellingJobId(null);
    }
  };

  const handleOpenHistoryJob = (job: JobStatus) => {
    setActionError(null);
    setResult(null);
    setPendingSeries(null);
    setUploadProgress(null);
    setActiveJob(job);
  };

  const handleBackToInput = () => {
    setResult(null);
    setActiveJob(null);
    setPendingSeries(null);
    setUploadProgress(null);
    setActionError(null);
    void loadJobsHistory();
  };

  const isPolling =
    Boolean(activeJob) &&
    activeJob?.status !== 'completed' &&
    activeJob?.status !== 'failed' &&
    activeJob?.status !== 'cancelled';

  return (
    <div className="min-h-screen flex flex-col bg-slate-100 text-slate-900">
      <HeaderBar
        health={health}
        apiKey={apiKey}
        needsApiKey={needsApiKey}
        anonymizePatient={anonymizePatient}
        onToggleAnonymize={handleToggleAnonymize}
        onSaveApiKey={handleSaveApiKey}
        onRefreshHealth={() => void loadHealthAndSamples()}
      />

      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 py-6">
        {result ? (
          <DiagnosisView
            result={result}
            files={activeJob?.files || null}
            anonymizePatient={anonymizePatient}
            localSourceName={jobSourceNames[result.job_id]}
            onResultUpdated={setResult}
            onBackToInput={handleBackToInput}
          />
        ) : (
          <InputStage
            samples={samples}
            samplesLoading={samplesLoading}
            samplesError={samplesError}
            historyJobs={historyJobs}
            historyLoading={historyLoading}
            activeJob={activeJob}
            pendingSeries={pendingSeries}
            isBusy={isUploading || isPolling}
            resultLoading={resultLoading}
            cancellingJobId={cancellingJobId}
            uploadProgress={uploadProgress}
            actionError={actionError}
            anonymizePatient={anonymizePatient}
            jobSourceNames={jobSourceNames}
            onToggleAnonymize={handleToggleAnonymize}
            onUploadInput={(inp, o) => void handleUploadInput(inp, o)}
            onConfirmSeries={(uid) => void handleConfirmSeries(uid)}
            onCancelPendingSeries={() => setPendingSeries(null)}
            onRunSample={(id) => void handleRunSample(id)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onOpenHistoryJob={handleOpenHistoryJob}
            onManualLoadResult={() => void handleManualLoadResult()}
            onReloadSamples={() => void loadHealthAndSamples()}
            onReloadHistory={() => void loadJobsHistory()}
            onResetError={() => setActionError(null)}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-xs text-slate-500">
        Spinal CT AO Spine Research Demo · Hỗ trợ quyết định lâm sàng (cần bác sĩ xác nhận trước khi sử dụng).
      </footer>
    </div>
  );
}

export default App;
