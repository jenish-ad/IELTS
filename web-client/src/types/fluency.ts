// Mirrors server/app/schemas/fluency.py (response of POST /api/fluency/analyze). Keep the two in step.

import type { Transcript } from "@/types/transcript";

export interface Pause {
  /** Seconds. */
  start: number;
  end: number;
  duration: number;
  /** "boundary": at a clause break; "mid_clause": inside a clause, a hesitation. */
  kind: "boundary" | "mid_clause";
  /** 1 s or more. */
  long: boolean;
  /** The word before the pause. */
  after: string;
}

export interface Filler {
  /** "um", "uh" and the like, as transcribed. */
  word: string;
  /** Seconds. */
  start: number;
}

export interface Repetition {
  /** The repeated word or phrase. */
  text: string;
  start: number;
  end: number;
}

export interface FluencyFeatures {
  /** Syllables per second, pauses left out. */
  articulation_rate: number;
  /** Syllables per second, pauses included. */
  speech_rate: number;
  /** Share of the answer spent in pauses, 0-1. */
  pause_ratio: number;
  /** Syllables between pauses and fillers. */
  mean_length_of_run: number;
  mid_clause_pauses_per_minute: number;
  boundary_pauses_per_minute: number;
  /** Pauses of 1 s or more. */
  long_pauses_per_minute: number;
  fillers_per_minute: number;
  repetitions_per_100_words: number;
  /** Part 2 only: share of the two minutes spoken, 0-1. */
  part2_coverage: number | null;
  word_count: number;
  syllable_count: number;
  /** From the first word to the last, seconds. */
  answer_seconds: number;
  /** answer_seconds without the pauses. */
  speaking_seconds: number;
}

export interface FluencyResult {
  /** 0-1, the weighted sub-scores; null without speech. */
  score: number | null;
  /** False for answers under 15 s or 30 words. */
  reliable: boolean;
  /** Every scored feature mapped to 0-1, 1 = fluent. Keys are FluencyFeatures names. */
  subscores: Partial<Record<keyof FluencyFeatures, number>>;
  features: FluencyFeatures | null;
  pauses: Pause[];
  fillers: Filler[];
  repetitions: Repetition[];
  warnings: string[];
  /** Parakeet's transcript, which the analysis used. */
  transcript: Transcript;
}

/** Where the fluency analysis of one answer stands, on the client. */
export type FluencyState =
  | { status: "pending" | "running" }
  | { status: "done"; result: FluencyResult }
  | { status: "failed"; message: string };
