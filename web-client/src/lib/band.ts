import type { BandAnswer } from "@/types/band";
import type { FluencyResult } from "@/types/fluency";
import type { LanguageResult } from "@/types/language";
import type { PronunciationResult } from "@/types/pronunciation";

/**
 * One answer for `predictBand`, from the results of its analyses. Only what the band model reads is sent;
 * a missing fluency or language result is sent as null (the band is then predicted without it).
 */
export function bandAnswer(
  pronunciation: PronunciationResult,
  fluency: FluencyResult | null,
  language: LanguageResult | null,
): BandAnswer {
  return {
    // The fluency module's answer length (first word to last) is what the model was trained on.
    seconds: fluency?.features?.answer_seconds ?? pronunciation.duration,
    text: pronunciation.transcript.text,
    pronunciation: {
      scores: pronunciation.scores,
      words: pronunciation.words.map((word) => ({ unclear: word.unclear })),
    },
    fluency: fluency ? { features: fluency.features ? { ...fluency.features } : null } : null,
    language: language
      ? { vocabulary: { score: language.vocabulary.score }, grammar: { score: language.grammar.score } }
      : null,
  };
}
