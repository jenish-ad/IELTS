/** Mirrors server/app/schemas/grammar_vocab.py (POST /api/grammar-vocab/analyze). */
export interface GrammarVocabularyResult {
  /** IELTS Grammatical Range and Accuracy band, 0-9. */
  grammar_score: number;
  /** IELTS Lexical Resource band, 0-9. */
  vocabulary_score: number;
  grammar_feedback: string;
  vocabulary_feedback: string;
  grammar_strengths: string[];
  grammar_improvements: string[];
  vocabulary_strengths: string[];
  vocabulary_improvements: string[];
  /** Predicted overall IELTS Speaking band, 0-9; null until an XGBoost model is trained. */
  predicted_band: number | null;
  prediction_unavailable_reason: string | null;
}
