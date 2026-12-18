"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { Button, Spinner } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { analyzeGrammarVocabulary, ApiError } from "@/lib/api";
import type { GrammarVocabularyResult } from "@/types/grammar-vocab";

function messageOf(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 0) return `${error.message}. Is the server running?`;
    if (error.status === 503) return "Grammar and vocabulary scoring needs GEMINI_API_KEY configured on the server.";
    return `The assessment failed: ${error.message}.`;
  }
  return "The assessment failed. Please try again.";
}

function FeedbackList({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <div>
      <h4 className="text-sm font-semibold text-slate-800">{title}</h4>
      <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-slate-600">
        {items.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}
      </ul>
    </div>
  );
}

function Criterion({
  title,
  score,
  feedback,
  strengths,
  improvements,
}: {
  title: string;
  score: number;
  feedback: string;
  strengths: string[];
  improvements: string[];
}) {
  return (
    <div className="space-y-3 rounded-lg border border-slate-200 p-4">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="font-semibold text-slate-900">{title}</h3>
        <span className="text-lg font-semibold tabular-nums text-slate-900">{score.toFixed(1)} / 9</span>
      </div>
      <p className="text-sm text-slate-600">{feedback}</p>
      <FeedbackList title="Strengths" items={strengths} />
      <FeedbackList title="To improve" items={improvements} />
    </div>
  );
}

export function GrammarVocabularyAssessment({
  transcript: initialTranscript,
  pronunciationErrorRate,
}: {
  transcript: string;
  pronunciationErrorRate: number | null;
}) {
  const [transcript, setTranscript] = useState(initialTranscript);
  const [result, setResult] = useState<GrammarVocabularyResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const analysis = await analyzeGrammarVocabulary(transcript.trim(), pronunciationErrorRate, controller.signal);
      setResult(analysis);
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === "AbortError") return;
      setError(messageOf(caught));
    } finally {
      if (abortRef.current === controller) setLoading(false);
    }
  }

  return (
    <Card
      title="Grammar & vocabulary"
      description="Review the transcript before scoring. Gemini evaluates language only; an available XGBoost predictor combines these scores with the pronunciation error rate above."
    >
      <form onSubmit={onSubmit} className="space-y-4">
        <label htmlFor="grammar-vocabulary-transcript" className="block text-sm font-medium text-slate-700">
          Spoken-answer transcript
        </label>
        <textarea
          id="grammar-vocabulary-transcript"
          value={transcript}
          onChange={(event) => setTranscript(event.target.value)}
          maxLength={10_000}
          rows={5}
          required
          minLength={20}
          className="w-full resize-y rounded-lg border border-slate-300 p-3 text-slate-900 placeholder:text-slate-400 focus:border-slate-900 focus:outline-none"
        />
        {transcript.trim().length < 20 && (
          <p className="text-xs text-slate-500">Enter at least 20 characters to assess the transcript.</p>
        )}
        <div className="flex flex-wrap items-center gap-4">
          <Button type="submit" disabled={transcript.trim().length < 20} loading={loading}>
            {loading ? "Assessing language…" : "Assess grammar & vocabulary"}
          </Button>
          {loading && <span className="flex items-center gap-2 text-sm text-slate-500" aria-live="polite">
            <Spinner className="text-slate-400" />
            Gemini is assessing the transcript.
          </span>}
        </div>
        {error && <p role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">{error}</p>}
      </form>

      {result && (
        <div className="mt-6 space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <Criterion
              title="Grammatical Range and Accuracy"
              score={result.grammar_score}
              feedback={result.grammar_feedback}
              strengths={result.grammar_strengths}
              improvements={result.grammar_improvements}
            />
            <Criterion
              title="Lexical Resource"
              score={result.vocabulary_score}
              feedback={result.vocabulary_feedback}
              strengths={result.vocabulary_strengths}
              improvements={result.vocabulary_improvements}
            />
          </div>
          <div className="rounded-lg bg-slate-50 p-4">
            <h3 className="font-semibold text-slate-900">Overall IELTS Speaking band</h3>
            {result.predicted_band !== null ? (
              <p className="mt-1 text-2xl font-semibold text-slate-900">{result.predicted_band.toFixed(1)} <span className="text-sm font-normal text-slate-500">/ 9</span></p>
            ) : (
              <p className="mt-1 text-sm text-slate-600">{result.prediction_unavailable_reason}</p>
            )}
          </div>
          <p className="text-xs text-slate-500">
            AI-generated practice feedback is an estimate, not an official IELTS score.
          </p>
        </div>
      )}
    </Card>
  );
}
