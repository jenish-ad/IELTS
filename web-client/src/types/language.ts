// Mirrors server/app/schemas/language.py (response of POST /api/language/analyze). Keep the two in step.

export interface Correction {
  /** The phrase as the candidate said it, quoted from the transcript. */
  original: string;
  /** A corrected or stronger version. */
  suggestion: string;
  explanation: string;
}

export interface Criterion {
  /** 0-10. */
  score: number;
  feedback: string;
  /** Phrases from the transcript that show this criterion well. */
  strengths: string[];
  corrections: Correction[];
}

export interface LanguageResult {
  /** IELTS Lexical Resource. */
  vocabulary: Criterion;
  /** IELTS Grammatical Range and Accuracy. */
  grammar: Criterion;
  /** The Gemini model that graded. */
  model: string;
}

/** Where the grading of one answer stands, on the client. */
export type Grading =
  | { status: "pending" | "running" }
  | { status: "done"; grade: LanguageResult }
  | { status: "failed"; message: string };
