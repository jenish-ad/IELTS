import { Spinner } from "@/components/ui/Button";
import { ApiError } from "@/lib/api";
import { Card } from "@/components/ui/Card";
import { scoreTone } from "@/components/ui/ScoreRing";
import type { Criterion, LanguageResult } from "@/types/language";

interface LanguageGradeProps {
  grade: LanguageResult | null;
  /** The grade is on its way. */
  loading?: boolean;
  error?: string | null;
}

/** What to tell the user when the grading request fails. */
export function languageErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 0) return `${error.message}. Is the server running?`;
    if (error.status === 503) return "Vocabulary and grammar grading is not set up: add GEMINI_API_KEY to .env.";
    return `The grading failed: ${error.message}.`;
  }
  return "The grading failed. Please try again.";
}

/** A 0-10 score, coloured like the 0-100 pronunciation scores. */
export function TenScore({ value, className = "" }: { value: number | null; className?: string }) {
  const tone = scoreTone(value === null ? null : value * 10);
  return (
    <span className={`font-semibold tabular-nums ${tone.text} ${className}`}>
      {value === null ? "–" : Number.isInteger(value) ? value : value.toFixed(1)}
      <span className="text-sm font-normal text-slate-400"> / 10</span>
    </span>
  );
}

function CriterionDetail({ title, criterion }: { title: string; criterion: Criterion }) {
  return (
    <div className="space-y-3">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="font-medium text-slate-900">{title}</h3>
        <TenScore value={criterion.score} className="text-2xl" />
      </div>
      <p className="text-sm text-slate-700">{criterion.feedback}</p>
      {criterion.strengths.length > 0 && (
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Good</p>
          <ul className="mt-1 flex flex-wrap gap-1.5">
            {criterion.strengths.map((phrase) => (
              <li key={phrase} className="rounded bg-emerald-50 px-2 py-0.5 text-sm text-emerald-800">
                {phrase}
              </li>
            ))}
          </ul>
        </div>
      )}
      {criterion.corrections.length > 0 && (
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">To improve</p>
          <ul className="mt-1 space-y-2">
            {criterion.corrections.map((correction, index) => (
              <li key={index} className="text-sm">
                <span className="text-rose-700 line-through decoration-rose-300">{correction.original}</span>
                <span className="text-slate-400"> → </span>
                <span className="font-medium text-emerald-800">{correction.suggestion}</span>
                <p className="text-slate-500">{correction.explanation}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** Vocabulary and grammar of one answer, scored by Gemini from the transcript. */
export function LanguageGrade({ grade, loading = false, error = null }: LanguageGradeProps) {
  return (
    <Card title="Vocabulary and grammar" description="Scored from the transcript, out of 10 each.">
      {loading ? (
        <p className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner className="text-slate-400" /> Grading your language…
        </p>
      ) : error ? (
        <p role="alert" className="text-sm text-rose-700">
          {error}
        </p>
      ) : grade ? (
        <div className="grid gap-6 md:grid-cols-2">
          <CriterionDetail title="Vocabulary" criterion={grade.vocabulary} />
          <CriterionDetail title="Grammar" criterion={grade.grammar} />
        </div>
      ) : (
        <p className="text-sm text-slate-500">Not graded.</p>
      )}
    </Card>
  );
}
