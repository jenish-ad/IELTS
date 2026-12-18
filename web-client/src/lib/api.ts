import type { PronunciationResult } from "@/types/pronunciation";
import type { GrammarVocabularyResult } from "@/types/grammar-vocab";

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

/** Score the pronunciation of a recording: against `expectedText` when given, as free speech otherwise. */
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

/** Evaluate grammar and vocabulary from a transcript, optionally predicting the overall IELTS band. */
export function analyzeGrammarVocabulary(
  transcript: string,
  pronunciationErrorRate?: number | null,
  signal?: AbortSignal,
): Promise<GrammarVocabularyResult> {
  return request<GrammarVocabularyResult>("/api/grammar-vocab/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      transcript,
      pronunciation_error_rate: pronunciationErrorRate ?? null,
    }),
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
