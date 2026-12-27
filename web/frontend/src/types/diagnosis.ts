export interface HealthStatus {
  status: 'ok' | 'offline';
  totalseg_available: boolean;
  model_loaded: boolean;
  prototype_bank_loaded: boolean;
  api_key_required: boolean;
  job_ttl_hours: number;
}

export interface DemoSample {
  sample_id: string;
  title: string;
  description: string;
  tags: string[];
  available: boolean;
}

export type JobPhase =
  | 'queued'
  | 'reading_ct'
  | 'segmenting'
  | 'classifying'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface JobFiles {
  mpr_preview?: string;
  patient_report?: string;
}

export interface JobStatus {
  job_id: string;
  case_label?: string;
  patient_name?: string | null;
  status: JobPhase;
  progress_pct: number;
  message: string;
  created_at: string;
  result_ready: boolean;
  mpr_ready?: boolean;
  error: string | null;
  files: JobFiles | null;
}

export interface DicomSeriesInfo {
  uid: string;
  slices: number;
  axial: boolean;
  geometry_error?: string | null;
  rows: number;
  columns: number;
  kernel: string;
  thickness: string;
  recommended: boolean;
}

export interface InspectSeriesResponse {
  upload_id: string;
  kind: 'dicom_zip' | 'nifti_zip' | 'dicom_folder' | 'nifti_folder' | 'nifti';
  series: DicomSeriesInfo[];
  recommended_uid: string | null;
}

export interface FolderFileEntry {
  file: File;
  relativePath: string;
}

export type SelectedUploadInput =
  | {
      kind: 'file';
      file: File;
      rawName: string;
      totalSize: number;
    }
  | {
      kind: 'folder';
      folderName: string;
      rawName: string;
      files: FolderFileEntry[];
      totalSize: number;
    };

export interface LocalizedVertebraInfo {
  level: string;
  label_id: number;
  volume_mm3: number;
  touches_boundary?: boolean;
  centroid_lps_mm: [number, number, number];
  display_index_zyx?: [number, number, number];
}

export type MprAxis = 'axial' | 'sagittal' | 'coronal';

export interface MprMetadata {
  shape_zyx: [number, number, number];
  size_xyz: [number, number, number];
  spacing_xyz_mm: [number, number, number];
  vertebrae: LocalizedVertebraInfo[];
  warnings: string[];
  label_map: Record<string, string>;
  has_mask: boolean;
}

export interface MprSliceData {
  axis: MprAxis;
  index: number;
  width: number;
  height: number;
  spacingXMm: number;
  spacingYMm: number;
  hasMask: boolean;
  ctHu: Int16Array;
  mask: Uint8Array | null;
}

export interface RawMorphometryMetrics {
  delta_posterior_mm?: number;
  isp_ratio?: number;
  translation_mm?: number;
  relative_collapse_ratio?: number;
  ha_hp_ratio?: number;
  hm_hp_ratio?: number;
  anterior_disc_angle_deg?: number;
  disc_opening_ratio?: number;
}

export interface ConceptProbs {
  p_fracture?: number;
  p_pw?: number;
  p_ep2?: number;
  p_post_tb?: number;
  p_ant_tb?: number;
  p_trans?: number;
  p_anomaly?: number;
}

export interface PrototypeResult {
  p_anomaly?: number;
  predicted_class?: string;
  reference_level?: string;
  class_probabilities?: Record<string, number>;
}

export interface FusionDiagnostics {
  alpha_weights?: Record<string, number>;
  raw_p_rule?: ConceptProbs;
  raw_p_dl?: ConceptProbs;
  dl_probs?: ConceptProbs;
  fused_probs?: ConceptProbs;
  triggered_guards?: string[];
  q_seg?: number;
  prototype_result?: PrototypeResult;
  ai_mode?: 'full_3pillar' | 'regional_2pillar' | 'anatomical_reference' | string;
  spine_region?: string;
}

export interface VertebraResult {
  rank: number;
  level: string;
  predicted_class: string;
  secondary_subtype?: string | null;
  confidence: number;
  lesion_severity_score: number;
  localization_score?: number | null;
  is_indeterminate?: boolean;
  is_out_of_aospine_scope?: boolean;
  ai_mode?: 'full_3pillar' | 'regional_2pillar' | 'anatomical_reference' | string;
  spine_region?: string;
  modifiers?: string[];
  clinical_rationale_vi?: string;
  raw_metrics?: RawMorphometryMetrics;
  concept_probs?: ConceptProbs;
  fusion_diagnostics?: FusionDiagnostics;
}

export interface PatientSummary {
  primary_lesion_level: string;
  primary_aospine_class: string;
  confidence: number;
  severity_score: number;
  localization_score?: number | null;
  secondary_subtype?: string | null;
  top2_levels?: string[];
  has_surgical_instability: boolean;
  modifiers?: string[];
  is_indeterminate?: boolean;
  clinical_rationale_vi?: string;
}

export interface DiagnosisResult {
  job_id: string;
  patient_id: string;
  patient_name?: string | null;
  slug: string;
  category: string;
  series_uid: string;
  slices: number;
  mask_path: string;
  segmentation_mode?: string;
  top1_level: string;
  top1_class: string;
  top1_confidence: number;
  top2_levels: string[];
  patient_summary: PatientSummary;
  ranked_vertebrae: VertebraResult[];
  all_vertebrae?: LocalizedVertebraInfo[];
  localization_warnings?: string[];
  doctor_confirmed_class: string | null;
  doctor_note: string;
  confirmed_at: string | null;
  created_at: string;
}

export interface ConfirmResponse {
  status: string;
  job_id: string;
  doctor_confirmed_class: string | null;
  doctor_note: string;
  confirmed_at: string | null;
  diagnosis: DiagnosisResult;
}

export interface PlaneControls {
  offset_mm: number;
  yaw_deg: number;
  tilt_deg: number;
}

export interface BodyHeights {
  anterior_mm: number;
  middle_mm: number;
  posterior_mm: number;
  anterior_posterior_ratio: number;
  middle_posterior_ratio: number;
  definition?: string;
}

export interface BodyEllipse {
  major_length_mm: number;
  minor_length_mm: number;
  axis_ratio: number;
  angle_deg: number;
  orientation_reliable?: boolean;
  landmarks_orientation_locked?: boolean;
}

export interface BodyFeatures {
  area_mm2: number;
  pixel_count: number;
  component_count: number;
  centroid_xy_mm: [number, number];
  ellipse?: BodyEllipse;
  fill_ratio: number;
  solidity: number;
  height_width_ratio: number;
  warnings: string[];
}

export interface BodyRetropulsion {
  delta_posterior_mm: number;
  canal_encroachment_ratio: number;
  canal_line_points: [number, number][];
  reference_mode: string;
  max_retropulsion_point_xy_mm: [number, number] | null;
  retropulsed_pixel_count: number;
}

export interface BodyLevelSummary {
  level: string;
  predicted_class: string;
  reviewed: boolean;
  has_landmarks: boolean;
  severity_score: number;
  localization_score?: number | null;
  is_target_aospine: boolean;
  ai_mode?: 'full_3pillar' | 'regional_2pillar' | 'anatomical_reference' | string;
  doctor_confirmed_class?: string | null;
}

export interface BodyBlobCandidate {
  centre_xy_mm: [number, number];
  sigma_mm: number;
  display_radius_mm: number;
  response: number;
}

export interface BodyBlobDetection {
  method: string;
  candidates: BodyBlobCandidate[];
  config: {
    min_sigma_mm: number;
    max_sigma_mm: number;
    scales: number;
    threshold: number;
    max_candidates: number;
    window_hu: [number, number];
  };
  interpretation?: string;
}

export interface BodyMcPoint {
  samples: number;
  hits: number;
  fill_ratio: number;
  area_mm2: number;
  standard_error_mm2: number;
  sampling_interval95_mm2: [number, number];
  error_vs_pixel_area_mm2: number;
}

export interface BodyMcAreaReport {
  method: string;
  seed: number;
  box_area_mm2: number;
  reference_pixel_area_mm2: number;
  samples: number;
  hits: number;
  area_mm2: number;
  standard_error_mm2: number;
  sampling_interval95_mm2: [number, number];
  error_vs_pixel_area_mm2: number;
  elbow: BodyMcPoint;
  convergence: BodyMcPoint[];
  preview_points_xy_mm_hit: [number, number, number][];
  interpretation?: string;
}

export interface BodyMcResult {
  job_id: string;
  level: string;
  sampling_config: { samples: number; seed: number };
  features: BodyFeatures;
  heights: BodyHeights | null;
  heights_error?: string | null;
  monte_carlo_area: BodyMcAreaReport;
  normalization_transform?: Record<string, unknown>;
  normalized_png_b64: string;
}

export interface BodySessionPayload {
  job_id: string;
  level: string;
  source_kind: string;
  shape_hw: [number, number];
  spacing_xy_mm: [number, number];
  min_sigma_floor_mm: number;
  ct_b64: string;
  valid_b64: string;
  hint_b64: string;
  mask_b64: string;
  plane_controls: PlaneControls;
  landmarks: [number, number][];
  age_group: 'unspecified' | 'adult' | 'pediatric';
  reviewed: boolean;
  doctor_confirmed_class: string | null;
  heights: BodyHeights | null;
  heights_error: string | null;
  features: BodyFeatures | null;
  retropulsion: BodyRetropulsion;
  aospine: VertebraResult | null;
  patient_summary: PatientSummary;
  sampling_config: { samples: number; seed: number };
  candidates: BodyBlobDetection | null;
  available_levels: BodyLevelSummary[];
  diagnosis?: DiagnosisResult;
}
