import type { Question, SpeakingPart } from "@/types/questions";

/** Served from public/: replace that file to change the questions. */
const QUESTION_SET_URL = "/question_set.json";

export const PARTS: SpeakingPart[] = [1, 2, 3];

function isQuestion(value: unknown): value is Question {
  if (!value || typeof value !== "object") return false;
  const q = value as Record<string, unknown>;
  return typeof q.id === "string" && typeof q.question === "string" && (q.part === 1 || q.part === 2 || q.part === 3);
}

export async function loadQuestionSet(signal?: AbortSignal): Promise<Question[]> {
  const response = await fetch(QUESTION_SET_URL, { signal });
  if (!response.ok) throw new Error(`the question set could not be loaded (${response.status})`);
  const body: unknown = await response.json();
  if (!Array.isArray(body)) throw new Error("the question set is not a list of questions");
  return body.filter(isQuestion);
}

function pickOne<T>(items: T[]): T | undefined {
  return items[Math.floor(Math.random() * items.length)];
}

/**
 * One question per part, picked at random. Part 2 takes a cue card (never one of its
 * rounding-off follow-ups); the other parts take any of their questions.
 */
export function pickTest(questions: Question[]): Record<SpeakingPart, Question> {
  const choose = (part: SpeakingPart) => {
    const candidates = questions.filter((q) => q.part === part && !q.follow_up);
    const question = pickOne(part === 2 ? candidates.filter((q) => q.cue_card?.length) : candidates) ?? pickOne(candidates);
    if (!question) throw new Error(`the question set has no Part ${part} question`);
    return question;
  };
  return { 1: choose(1), 2: choose(2), 3: choose(3) };
}
