import type { BandAnswer, BandResult } from "@/types/band";
import type { FluencyResult } from "@/types/fluency";
import type { LanguageResult } from "@/types/language";
import type { PronunciationResult } from "@/types/pronunciation";
import type { SpeakingPart } from "@/types/questions";
import type { Transcript } from "@/types/transcript";

/** Base URL of the server, baked in at build time. */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

interface ValidationIssue {
  msg?: string;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail.map((issue: ValidationIssue) => issue.msg ?? "invalid request").join("; ");
      }
    }
  } catch {
    // not JSON: fall through
  }
  return `the server answered ${response.status}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(`cannot reach the server at ${API_URL}`, 0);
  }
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return (await response.json()) as T;
}

/**
 * Score the pronunciation of a recording: against `expectedText` when given, as free speech otherwise.
 * The result carries Parakeet's transcript, which the analysis is based on.
 */
export function analyzePronunciation(
  audio: Blob,
  filename: string,
  expectedText?: string,
  signal?: AbortSignal,
): Promise<PronunciationResult> {
  const form = new FormData();
  form.append("file", audio, filename);
  const text = expectedText?.trim();
  if (text) form.append("expected_text", text);
  return request<PronunciationResult>("/api/phonemes/analyze", { method: "POST", body: form, signal });
}

/** Vocabulary and grammar of a transcript, scored 0-10 each by Gemini on the server. */
export function analyzeLanguage(
  transcript: string,
  question?: string,
  signal?: AbortSignal,
): Promise<LanguageResult> {
  return request<LanguageResult>("/api/language/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ transcript, question: question ?? null }),
    signal,
  });
}

/**
 * Fluency of one answer (pauses, fillers, speed, repetitions), scored 0-1. Pass the `transcript` of its
 * pronunciation result so the server does not transcribe the recording again.
 */
export function analyzeFluency(
  audio: Blob,
  filename: string,
  options: { part?: SpeakingPart; transcript?: Transcript } = {},
  signal?: AbortSignal,
): Promise<FluencyResult> {
  const form = new FormData();
  form.append("file", audio, filename);
  if (options.part) form.append("part", String(options.part));
  if (options.transcript) form.append("transcript", JSON.stringify(options.transcript));
  return request<FluencyResult>("/api/fluency/analyze", { method: "POST", body: form, signal });
}

/**
 * Overall IELTS Speaking band of a test (XGBoost on the server), from every answer's pronunciation, fluency and
 * vocabulary/grammar results. Build each answer with `bandAnswer` in `@/lib/band`.
 */
export function predictBand(answers: BandAnswer[], signal?: AbortSignal): Promise<BandResult> {
  return request<BandResult>("/api/band/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answers }),
    signal,
  });
}

export interface Health {
  status: string;
  models: Record<string, boolean>;
}

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return request<Health>("/api/health", { signal });
}
