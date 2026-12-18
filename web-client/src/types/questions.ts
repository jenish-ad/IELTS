// Mirrors public/question_set.json (and datasets/speaking/question_set.json). Keep the two in step.

export type SpeakingPart = 1 | 2 | 3;

export interface Question {
  /** `C005_P2_Q1`: set, part, question number. */
  id: string;
  part: SpeakingPart;
  topic?: string;
  question: string;
  /** Part 2 only: the bullet points of the cue card. */
  cue_card?: string[];
  /** Part 2 only: the closing "and explain…" line of the cue card. */
  cue_card_explain?: string;
  /** Part 2 only: preparation and speaking time. */
  prep_seconds?: number;
  speak_seconds?: number;
  /** Part 2 only: a short rounding-off question asked after the long turn. */
  follow_up?: boolean;
}
