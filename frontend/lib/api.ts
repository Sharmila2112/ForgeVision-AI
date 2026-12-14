/**
 * Backend access.
 *
 * Server components call the backend at FV_API_INTERNAL_URL (the compose service name in Docker).
 * Browser code (uploads, report generation, image URLs) calls NEXT_PUBLIC_FV_API_URL, which is
 * the address the browser can reach. Both default to localhost for local development.
 */
import type { ApiErrorBody, InspectionDetail, InspectionList, ModelList, ReportOut, StatsOut } from "./types";

export type BackendHealth =
  | { state: "ok"; version: string; environment: string }
  | { state: "unreachable"; reason: string };

const internalBase = process.env.FV_API_INTERNAL_URL ?? "http://localhost:8000";
export const publicApiBase = process.env.NEXT_PUBLIC_FV_API_URL ?? "http://localhost:8000";

/** Turn a path the backend returned (for example /api/v1/...) into a URL the browser can load. */
export function assetUrl(path: string): string {
  return path.startsWith("http") ? path : `${publicApiBase}${path}`;
}

export type Result<T> = { ok: true; data: T } | { ok: false; message: string };

async function serverGet<T>(path: string): Promise<Result<T>> {
  try {
    const response = await fetch(`${internalBase}${path}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) {
      const body = (await response.json().catch(() => null)) as ApiErrorBody | null;
      return { ok: false, message: body?.error?.message ?? `The backend answered HTTP ${response.status}.` };
    }
    return { ok: true, data: (await response.json()) as T };
  } catch {
    return { ok: false, message: "The backend cannot be reached right now." };
  }
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  try {
    const response = await fetch(`${internalBase}/api/v1/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(2000),
    });
    if (!response.ok) return { state: "unreachable", reason: `HTTP ${response.status}` };
    const body = (await response.json()) as { version: string; environment: string };
    return { state: "ok", version: body.version, environment: body.environment };
  } catch (error) {
    return { state: "unreachable", reason: error instanceof Error ? error.name : "unknown error" };
  }
}

export function getInspections(limit: number, offset: number, filters: { q?: string; task?: string } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (filters.q) params.set("q", filters.q);
  if (filters.task) params.set("task", filters.task);
  return serverGet<InspectionList>(`/api/v1/inspections?${params.toString()}`);
}

export const getStats = () => serverGet<StatsOut>("/api/v1/stats");

export const getReadiness = () => serverGet<{ status: string; database: string }>("/api/v1/health/ready");

export const getInspection = (id: number) => serverGet<InspectionDetail>(`/api/v1/inspections/${id}`);

export const getReports = (id: number) => serverGet<ReportOut[]>(`/api/v1/inspections/${id}/reports`);

export const getModels = () => serverGet<ModelList>("/api/v1/models");

/** Read an error envelope from a browser-side response, falling back to a generic message. */
export async function readApiError(response: Response): Promise<string> {
  const body = (await response.json().catch(() => null)) as ApiErrorBody | null;
  return body?.error?.message ?? `Request failed (HTTP ${response.status}).`;
}
