// Mirrors server/app/schemas/parakeet.py (response of POST /api/parakeet/transcribe). Keep the two in step.

export interface TranscriptWord {
  /** The word with the punctuation that follows it, as in `text`. */
  word: string;
  /** Seconds. */
  start: number;
  end: number;
  /** The model's probability for the word, 0-1. */
  confidence: number | null;
}

export interface Transcript {
  /** What Parakeet heard, punctuated and capitalized. */
  text: string;
  words: TranscriptWord[];
  /** Seconds. */
  duration: number;
  model: string;
}
