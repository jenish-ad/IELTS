import type { Transcript } from "@/types/transcript";

// Mirrors server/app/schemas/phonemes.py (response of POST /api/phonemes/analyze). Keep the two in step.

export interface Scores {
  /** 0-100, ten times the raters' 0-10 scale: a good learner reading sits around 80. */
  total: number;
  accuracy: number;
  fluency: number;
  prosodic: number;
}

export interface PhoneDetail {
  /** Expected sound (IPA). */
  expected: string;
  /** Sound heard instead; empty when nothing was heard, equal to `expected` when right. */
  heard: string;
  /** Probability that the sound is wrong, 0-1. */
  confidence: number;
  start: number | null;
  end: number | null;
}

export interface WordResult {
  word: string;
  position: number;
  /** Seconds, null when unknown. */
  start: number | null;
  end: number | null;
  /** Expected sounds (IPA). */
  expected: string;
  /** Sounds heard (IPA). */
  heard: string;
  /** Probability that the word is wrong, 0-1. */
  confidence: number;
  /** Read mode: the raters would likely reject the word. */
  mispronounced: boolean;
  /** Free mode: the word was hard to make out. */
  unclear: boolean;
  /** Read mode: the word was not said at all. */
  missing: boolean;
  /** Not in the dictionary: its expected sounds are a guess, never blamed. */
  guessed: boolean;
  phones: PhoneDetail[];
}

export interface ExtraSpeech {
  after: number | null;
  before: number | null;
  start: number;
  end: number;
  heard: string[];
}

export interface Alignment {
  reliable: boolean;
  sentence_probability: number | null;
  log_likelihood_per_phone: number;
  plausible_phone_ratio: number;
}

export interface Segment {
  start: number;
  end: number;
  transcribe: string;
  scores: Scores | null;
}

export type AudioIssue = "too_short" | "silent" | "too_quiet" | "clipped" | "noisy";

export interface AudioQuality {
  duration: number;
  level_db: number | null;
  clipping_ratio: number;
  snr_db: number | null;
  issues: AudioIssue[];
}

export interface PronunciationResult {
  mode: "read" | "free";
  expected_text: string | null;
  score: number | null;
  scores: Scores | null;
  /** What the word recognizer (Parakeet) heard. */
  transcribe: string;
  language: string;
  duration: number;
  words: WordResult[];
  /** Read mode: mispronounced or missing words. */
  words_with_errors: string[];
  /** Free mode: unclear words. */
  unclear_words: string[];
  extra: ExtraSpeech[];
  alignment: Alignment | null;
  phoneme_error_rate: number | null;
  word_error_rate: number | null;
  segments: Segment[];
  speech_duration: number | null;
  audio_quality: AudioQuality;
  /** False: the scores are returned but should not be shown as they are. */
  reliable: boolean;
  reasons: string[];
  /** Parakeet's transcript, with word timestamps, that the analysis used. */
  transcript: Transcript;
}
