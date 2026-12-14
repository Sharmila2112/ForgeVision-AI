// Mirrors backend/app/schemas/inspections.py. Keep these in step when the API changes.

export type ImageOut = {
  id: number;
  original_filename: string;
  content_type: string;
  width: number;
  height: number;
  byte_size: number;
  sha256: string;
};

export type PredictionOut = {
  id: number;
  task: "classify" | "anomaly" | "detect" | "segment";
  model_name: string;
  model_status: string;
  model_version: string;
  result: Record<string, unknown>;
  artifacts: Record<string, string>;
  inference_ms: number;
  created_at: string;
};

export type UnavailableTask = { task: string; reason: string };

export type InspectionSummary = {
  id: number;
  created_at: string;
  image: ImageOut;
  completed_tasks: string[];
  predicted_class: string | null;
  class_confidence: number | null;
  is_anomalous: boolean | null;
  anomaly_score: number | null;
  detection_count: number | null;
  defect_pixel_fraction: number | null;
  model_statuses: string[];
  report_count: number;
};

export type InspectionDetail = InspectionSummary & {
  predictions: PredictionOut[];
  unavailable_tasks: UnavailableTask[];
  report_count: number;
};

export type TaskOutcome = {
  task: string;
  status: "completed" | "unavailable" | "failed";
  reason: string | null;
};

export type InspectionCreated = InspectionDetail & { task_outcomes: TaskOutcome[] };

export type InspectionList = {
  items: InspectionSummary[];
  total: number;
  limit: number;
  offset: number;
};

export type Citation = {
  source_id: string;
  doc_id: string;
  title: string;
  section: string;
  license: string;
  score: number;
};

export type ReportOut = {
  id: number;
  inspection_id: number;
  provider: string;
  provider_model: string | null;
  text: string;
  grounded: boolean;
  fallback_reason: string | null;
  citations: Citation[];
  evidence: Record<string, unknown>;
  created_at: string;
};

export type ModelOut = {
  directory: string;
  model_name: string;
  task: string;
  architecture: string;
  status: string;
  dataset_id: string;
  dataset_version: string;
  checkpoint_sha256: string;
  available: boolean;
  unavailable_reason: string | null;
  class_names: string[];
  image_size: number | null;
  created_at: string | null;
  framework_version: string | null;
  license: string | null;
  split_sizes: Record<string, number> | null;
  test_metrics: Record<string, number | string> | null;
};

export type ModelList = {
  items: ModelOut[];
  ml_dependencies_installed: boolean;
  llm_provider: string;
};

export type ApiErrorBody = { error: { code: string; message: string } };

export type CountItem = { key: string; count: number };

export type StatsOut = {
  total_inspections: number;
  total_predictions: number;
  total_reports: number;
  grounded_reports: number;
  inspections_with_results: number;
  anomaly_flagged: number;
  anomaly_clear: number;
  predicted_classes: CountItem[];
  predictions_by_model_status: CountItem[];
  task_timings: { task: string; predictions: number; mean_inference_ms: number }[];
  inspections_per_day: { date: string; count: number }[];
};
