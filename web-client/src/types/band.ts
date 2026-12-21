// Mirrors server/app/schemas/band.py (POST /api/band/predict). Keep the two in step.

export type BandCriterion = "fluency" | "pronunciation" | "vocabulary" | "grammar";

/** One answer of a test: its length, its transcript and what the other analyses returned for it. */
export interface BandAnswer {
  /** Length of the answer, seconds. */
  seconds: number;
  text: string;
  pronunciation: { scores: { total: number; accuracy: number; fluency: number; prosodic: number } | null; words: { unclear: boolean }[] } | null;
  fluency: { features: Record<string, number | null> | null } | null;
  language: { vocabulary: { score: number }; grammar: { score: number } } | null;
}

export interface BandResult {
  /** Overall IELTS Speaking band, to the nearest half band. */
  band: number;
  /** The prediction before rounding. */
  band_raw: number;
  /** The band predicted with no information: the training average. */
  baseline: number;
  /** Bands each criterion added to (positive) or took from (negative) the baseline. */
  criteria: Partial<Record<BandCriterion, number>>;
  features: Record<string, number | null>;
  contributions: Record<string, number>;
  reliable: boolean;
  warnings: string[];
}

/** Where the band prediction stands, on the client. */
export type BandState =
  | { status: "running" }
  | { status: "done"; result: BandResult }
  | { status: "failed"; message: string };
