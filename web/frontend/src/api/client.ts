import type {
  BodyBlobDetection,
  BodyMcResult,
  BodySessionPayload,
  ConfirmResponse,
  DemoSample,
  DiagnosisResult,
  FolderFileEntry,
  HealthStatus,
  InspectSeriesResponse,
  JobStatus,
  MprAxis,
  MprMetadata,
  MprSliceData,
} from '../types/diagnosis';

const API_KEY_STORAGE_KEY = 'spinal_ct_demo_api_key';
const ANONYMIZE_STORAGE_KEY = 'spinal_ct_anonymize_patient';
const JOB_SOURCE_NAMES_KEY = 'spinal_ct_job_source_names';
export const CHUNK_SIZE_BYTES = 16 * 1024 * 1024; // 16 MB per chunk
const FOLDER_BATCH_MAX_FILES = 40;

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function getApiBaseUrl(): string {
  const raw = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || '').trim();
  if (raw) {
    return raw.replace(/\/+$/, '');
  }
  return '';
}

export function getStoredApiKey(): string {
  if (typeof window !== 'undefined') {
    const stored = window.sessionStorage.getItem(API_KEY_STORAGE_KEY);
    if (stored !== null && stored.trim()) {
      return stored.trim();
    }
  }
  const envKey = (import.meta.env.VITE_DEMO_API_KEY as string | undefined) || '';
  return envKey.trim();
}

export function setStoredApiKey(key: string): void {
  if (typeof window === 'undefined') return;
  const trimmed = key.trim();
  if (trimmed) {
    window.sessionStorage.setItem(API_KEY_STORAGE_KEY, trimmed);
  } else {
    window.sessionStorage.removeItem(API_KEY_STORAGE_KEY);
  }
}

export function getStoredAnonymizePreference(): boolean {
  if (typeof window === 'undefined') return true;
  const raw = window.sessionStorage.getItem(ANONYMIZE_STORAGE_KEY);
  if (raw === 'false') return false;
  return true;
}

export function setStoredAnonymizePreference(anonymize: boolean): void {
  if (typeof window === 'undefined') return;
  window.sessionStorage.setItem(ANONYMIZE_STORAGE_KEY, anonymize ? 'true' : 'false');
}

export function getStoredJobSourceNames(): Record<string, string> {
  if (typeof window === 'undefined') return {};
  try {
    const raw = window.sessionStorage.getItem(JOB_SOURCE_NAMES_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === 'string' && v.trim()) {
        out[k] = v.trim();
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function saveJobSourceName(jobId: string, name: string): Record<string, string> {
  const current = getStoredJobSourceNames();
  const clean = name.trim();
  if (!clean) return current;
  const next = { ...current, [jobId]: clean };
  if (typeof window !== 'undefined') {
    window.sessionStorage.setItem(JOB_SOURCE_NAMES_KEY, JSON.stringify(next));
  }
  return next;
}

export function extractInputPatientName(rawName: string): string {
  const trimmed = rawName.trim();
  if (!trimmed) return '';
  const stripped = trimmed
    .replace(/\.nii\.gz$/i, '')
    .replace(/\.(nii|zip)$/i, '')
    .trim();
  return (stripped || trimmed).slice(0, 120);
}

function buildUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) {
    return path;
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${getApiBaseUrl()}${normalized}`;
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const apiKey = getStoredApiKey();
  if (apiKey) {
    headers.set('X-API-Key', apiKey);
  }
  return headers;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string; message?: string };
    if (data.detail) return data.detail;
    if (data.message) return data.message;
  } catch {
    // ignore JSON parse failure
  }
  return `Lỗi máy chủ (${res.status})`;
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = buildHeaders(init?.headers);
  if (init?.body && typeof init.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(buildUrl(path), { ...init, headers });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthStatus> {
  try {
    const res = await fetch(buildUrl('/api/health'));
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return (await res.json()) as HealthStatus;
  } catch {
    return {
      status: 'offline',
      totalseg_available: false,
      model_loaded: false,
      prototype_bank_loaded: false,
      api_key_required: false,
      job_ttl_hours: 0,
    };
  }
}

export async function fetchSamples(): Promise<DemoSample[]> {
  const data = await apiJson<{ samples: DemoSample[] }>('/api/samples');
  return data.samples || [];
}

export async function runSample(sampleId: string): Promise<JobStatus> {
  return apiJson<JobStatus>(`/api/samples/${encodeURIComponent(sampleId)}/run`, {
    method: 'POST',
  });
}

export interface UploadProgress {
  chunkIndex: number;
  totalChunks: number;
  pct: number;
  stage?: 'uploading' | 'inspecting';
}

export async function uploadFileChunks(
  file: File,
  onProgress?: (progress: UploadProgress) => void,
): Promise<string> {
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE_BYTES));
  const initRes = await apiJson<{ upload_id: string }>('/api/uploads/init', {
    method: 'POST',
    body: JSON.stringify({
      filename: file.name,
      total_size: file.size,
      total_chunks: totalChunks,
    }),
  });

  const uploadId = initRes.upload_id;
  for (let idx = 0; idx < totalChunks; idx += 1) {
    const start = idx * CHUNK_SIZE_BYTES;
    const end = Math.min(file.size, start + CHUNK_SIZE_BYTES);
    const chunkBlob = file.slice(start, end);
    const chunkRes = await fetch(
      buildUrl(`/api/uploads/${encodeURIComponent(uploadId)}/chunk/${idx}`),
      {
        method: 'PUT',
        headers: buildHeaders({ 'Content-Type': 'application/octet-stream' }),
        body: chunkBlob,
      },
    );
    if (!chunkRes.ok) {
      throw new ApiError(chunkRes.status, await parseErrorDetail(chunkRes));
    }
    onProgress?.({
      chunkIndex: idx + 1,
      totalChunks,
      pct: Math.round(((idx + 1) / totalChunks) * 100),
      stage: 'uploading',
    });
  }
  return uploadId;
}

export async function uploadFolderFiles(
  folderName: string,
  files: FolderFileEntry[],
  onProgress?: (progress: UploadProgress) => void,
): Promise<string> {
  if (files.length === 0) {
    throw new Error('Thư mục không có tệp hợp lệ để tải lên.');
  }
  const totalSize = files.reduce((acc, entry) => acc + entry.file.size, 0);
  const initRes = await apiJson<{ upload_id: string }>('/api/uploads/init', {
    method: 'POST',
    body: JSON.stringify({
      filename: folderName || 'dicom_folder',
      mode: 'folder',
      total_size: Math.max(1, totalSize),
      total_files: files.length,
    }),
  });

  const uploadId = initRes.upload_id;
  const batches: FolderFileEntry[][] = [];
  let currentBatch: FolderFileEntry[] = [];
  let currentBytes = 0;

  for (const entry of files) {
    if (
      currentBatch.length > 0 &&
      (currentBatch.length >= FOLDER_BATCH_MAX_FILES ||
        currentBytes + entry.file.size > CHUNK_SIZE_BYTES)
    ) {
      batches.push(currentBatch);
      currentBatch = [];
      currentBytes = 0;
    }
    currentBatch.push(entry);
    currentBytes += entry.file.size;
  }
  if (currentBatch.length > 0) {
    batches.push(currentBatch);
  }

  let uploadedFiles = 0;
  for (let bIdx = 0; bIdx < batches.length; bIdx += 1) {
    const batch = batches[bIdx];
    const form = new FormData();
    for (const entry of batch) {
      form.append('files', entry.file, entry.file.name);
      form.append('paths', entry.relativePath);
    }
    const batchRes = await fetch(
      buildUrl(`/api/uploads/${encodeURIComponent(uploadId)}/files`),
      {
        method: 'POST',
        headers: buildHeaders(),
        body: form,
      },
    );
    if (!batchRes.ok) {
      throw new ApiError(batchRes.status, await parseErrorDetail(batchRes));
    }
    uploadedFiles += batch.length;
    onProgress?.({
      chunkIndex: uploadedFiles,
      totalChunks: files.length,
      pct: Math.round((uploadedFiles / files.length) * 100),
      stage: 'uploading',
    });
  }

  return uploadId;
}

export async function inspectUploadSeries(
  uploadId: string,
): Promise<InspectSeriesResponse> {
  return apiJson<InspectSeriesResponse>(
    `/api/uploads/${encodeURIComponent(uploadId)}/inspect-series`,
    { method: 'POST' },
  );
}

export async function completeUploadSession(
  uploadId: string,
  options: {
    caseLabel?: string;
    patientName?: string | null;
    fast: boolean;
    seriesUid?: string | null;
  },
): Promise<JobStatus> {
  return apiJson<JobStatus>(`/api/uploads/${encodeURIComponent(uploadId)}/complete`, {
    method: 'POST',
    body: JSON.stringify({
      case_label: options.caseLabel?.trim() || null,
      patient_name: options.patientName?.trim() || null,
      fast: options.fast,
      series_uid: options.seriesUid || null,
    }),
  });
}

export async function fetchJobs(limit = 20): Promise<JobStatus[]> {
  const data = await apiJson<{ jobs: JobStatus[] }>(`/api/jobs?limit=${limit}`);
  return data.jobs || [];
}

export async function cancelJob(jobId: string): Promise<JobStatus> {
  return apiJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
}

export async function fetchJobStatus(jobId: string): Promise<JobStatus> {
  return apiJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export async function fetchJobResult(jobId: string): Promise<DiagnosisResult> {
  return apiJson<DiagnosisResult>(`/api/jobs/${encodeURIComponent(jobId)}/result`);
}

export async function fetchMprMetadata(jobId: string): Promise<MprMetadata> {
  return apiJson<MprMetadata>(`/api/jobs/${encodeURIComponent(jobId)}/mpr/metadata`);
}

export async function fetchMprSlice(
  jobId: string,
  axis: MprAxis,
  index: number,
  signal?: AbortSignal,
): Promise<MprSliceData> {
  const res = await fetch(
    buildUrl(
      `/api/jobs/${encodeURIComponent(jobId)}/mpr/slice?axis=${encodeURIComponent(axis)}&index=${index}`,
    ),
    {
      headers: buildHeaders(),
      signal,
    },
  );
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }

  const buf = await res.arrayBuffer();
  if (buf.byteLength < 24) {
    throw new Error('Gói dữ liệu lát cắt MPR không hợp lệ (< 24 bytes).');
  }
  const view = new DataView(buf);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  if (magic !== 'MPRS') {
    throw new Error(`Header lát cắt MPR không hợp lệ (${magic}).`);
  }

  const width = view.getUint32(4, true);
  const height = view.getUint32(8, true);
  const spacingXMm = view.getFloat32(12, true);
  const spacingYMm = view.getFloat32(16, true);
  const hasMask = view.getUint8(20) === 1;
  const pixelCount = width * height;
  const ctOffset = 24;
  const maskOffset = ctOffset + pixelCount * 2;
  const expectedBytes = maskOffset + (hasMask ? pixelCount : 0);
  if (buf.byteLength < expectedBytes) {
    throw new Error('Dữ liệu lát cắt MPR bị cắt cụt.');
  }

  const ctHu = new Int16Array(buf, ctOffset, pixelCount);
  const mask = hasMask ? new Uint8Array(buf, maskOffset, pixelCount) : null;

  return {
    axis,
    index,
    width,
    height,
    spacingXMm,
    spacingYMm,
    hasMask,
    ctHu,
    mask,
  };
}

export async function fetchAuthorizedBlob(path: string): Promise<Blob> {
  const res = await fetch(buildUrl(path), {
    headers: buildHeaders(),
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return res.blob();
}

export async function confirmDiagnosis(
  jobId: string,
  payload: { doctor_confirmed_class: string | null; doctor_note: string },
): Promise<ConfirmResponse> {
  return apiJson<ConfirmResponse>(`/api/jobs/${encodeURIComponent(jobId)}/confirm`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function decodeBase64Uint8(b64: string): Uint8Array {
  const bin = window.atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export function decodeBase64Int16(b64: string): Int16Array {
  const bytes = decodeBase64Uint8(b64);
  return new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
}

export function encodeUint8ToBase64(arr: Uint8Array): string {
  const parts: string[] = [];
  const step = 8192;
  for (let i = 0; i < arr.length; i += step) {
    const slice = arr.subarray(i, Math.min(arr.length, i + step));
    parts.push(String.fromCharCode(...slice));
  }
  return window.btoa(parts.join(''));
}

export async function fetchBodySession(
  jobId: string,
  level: string,
): Promise<BodySessionPayload> {
  return apiJson<BodySessionPayload>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/session`,
  );
}

export async function updateBodyPlane(
  jobId: string,
  level: string,
  payload: {
    offset_mm: number;
    yaw_deg: number;
    tilt_deg: number;
    auto_populate?: boolean;
  },
): Promise<BodySessionPayload> {
  return apiJson<BodySessionPayload>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/plane`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function autoPopulateBodySession(
  jobId: string,
  level: string,
): Promise<BodySessionPayload> {
  return apiJson<BodySessionPayload>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/auto-populate`,
    { method: 'POST' },
  );
}

export async function recomputeBodySession(
  jobId: string,
  level: string,
  payload: {
    mask_b64?: string;
    landmarks?: [number, number][];
    age_group?: 'unspecified' | 'adult' | 'pediatric';
    reviewed?: boolean;
    doctor_confirmed_class?: string | null;
  },
): Promise<BodySessionPayload> {
  return apiJson<BodySessionPayload>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/recompute`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function measureBodyMc(
  jobId: string,
  level: string,
  payload: { samples: number; seed: number },
): Promise<BodyMcResult> {
  return apiJson<BodyMcResult>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/measure-mc`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function detectBodyBlobs(
  jobId: string,
  level: string,
  payload: {
    min_sigma_mm: number;
    max_sigma_mm: number;
    threshold: number;
    scales?: number;
    max_candidates?: number;
  },
): Promise<{ job_id: string; level: string; detection: BodyBlobDetection }> {
  return apiJson<{ job_id: string; level: string; detection: BodyBlobDetection }>(
    `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/blobs`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function downloadBodyExportZip(
  jobId: string,
  level: string,
  samples?: number,
  seed?: number,
): Promise<{ blob: Blob; filename: string }> {
  const qs = new URLSearchParams();
  if (samples !== undefined) qs.set('samples', String(samples));
  if (seed !== undefined) qs.set('seed', String(seed));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const res = await fetch(
    buildUrl(
      `/api/jobs/${encodeURIComponent(jobId)}/vertebrae/${encodeURIComponent(level)}/export-zip${suffix}`,
    ),
    { headers: buildHeaders() },
  );
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  const cd = res.headers.get('Content-Disposition') || '';
  const m = cd.match(/filename="([^"]+)"/);
  const filename = m ? m[1] : `vertebra_${level}_${jobId.slice(0, 8)}.zip`;
  return { blob: await res.blob(), filename };
}
