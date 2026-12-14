import type { ModelOut } from "./types";

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" }) + " UTC";
}

/** Read a numeric value from a result object, or null when it is absent or not a number. */
export function numberOf(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function bytesLabel(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function percent(value: number | null, digits = 1): string {
  return value === null ? "—" : `${(value * 100).toFixed(digits)}%`;
}

/** Plain-language description of a model's status. Synthetic models are pipeline checks, not benchmarks. */
export function statusLabel(status: string): { text: string; short: string; tone: "amber" | "emerald" | "slate" } {
  if (status === "synthetic_smoke") {
    return { text: "Synthetic smoke model: pipeline check only, not a benchmark", short: "Synthetic", tone: "amber" };
  }
  if (status === "real_dataset") return { text: "Trained on a real dataset", short: "Real data", tone: "emerald" };
  return { text: status, short: status, tone: "slate" };
}

export const TASK_LABELS: Record<string, string> = {
  classify: "Classification",
  anomaly: "Anomaly detection",
  detect: "Object detection",
  segment: "Segmentation",
  classification: "Classification",
  anomaly_detection: "Anomaly detection",
  detection: "Object detection",
  segmentation: "Segmentation",
};

/** API task name (classify) for a registry task (classification). */
export const REGISTRY_TO_API_TASK: Record<string, string> = {
  classification: "classify",
  anomaly_detection: "anomaly",
  detection: "detect",
  segmentation: "segment",
};

const STATUS_PREFERENCE: Record<string, number> = { real_dataset: 0, synthetic_smoke: 1 };

/**
 * The model the backend will actually use for an API task (classify, anomaly, ...).
 * Mirrors select_model() in backend/app/services/model_registry.py: available models only,
 * real-dataset models before synthetic ones, ties broken by directory name.
 */
export function servingModel(models: ModelOut[], apiTask: string): ModelOut | undefined {
  return models
    .filter((m) => m.available && REGISTRY_TO_API_TASK[m.task] === apiTask)
    .sort(
      (a, b) =>
        (STATUS_PREFERENCE[a.status] ?? 9) - (STATUS_PREFERENCE[b.status] ?? 9) ||
        (a.directory < b.directory ? -1 : a.directory > b.directory ? 1 : 0),
    )[0];
}

/** One serving model per task that has any available model. */
export function servingModels(models: ModelOut[]): ModelOut[] {
  const tasks = [...new Set(models.filter((m) => m.available).map((m) => REGISTRY_TO_API_TASK[m.task]))];
  return tasks.map((t) => servingModel(models, t)).filter((m): m is ModelOut => m !== undefined);
}
