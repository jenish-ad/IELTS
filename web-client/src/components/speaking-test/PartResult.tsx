"use client";

import { useState } from "react";

import { FluencyReport } from "@/components/fluency/FluencyReport";
import { LanguageGrade } from "@/components/language/LanguageGrade";
import { PhoneDetail } from "@/components/pronunciation/PhoneDetail";
import { ScoreSummary } from "@/components/pronunciation/ScoreSummary";
import { isProblem, WordList } from "@/components/pronunciation/WordList";
import { TranscriptCard } from "@/components/transcript/TranscriptCard";
import { Card } from "@/components/ui/Card";
import type { FluencyState } from "@/types/fluency";
import type { Grading } from "@/types/language";
import type { PronunciationResult } from "@/types/pronunciation";
import type { Question } from "@/types/questions";

interface PartResultProps {
  question: Question;
  audioUrl: string | null;
  result: PronunciationResult | null;
  error: string | null;
  grading: Grading;
  fluency: FluencyState;
}

/** The analysis of one part: the question, the answer to replay, its scores, its fluency, its words and its language. */
export function PartResult({ question, audioUrl, result, error, grading, fluency }: PartResultProps) {
  const [selected, setSelected] = useState<number | null>(() => result?.words.find(isProblem)?.position ?? null);
  const selectedWord = result?.words.find((word) => word.position === selected) ?? null;
  const problems = result ? result.words.filter(isProblem).length : 0;

  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-xl font-semibold tracking-tight text-slate-900">Part {question.part}</h2>
        <p className="mt-1 text-slate-600">{question.question}</p>
      </div>
      {audioUrl && <audio controls src={audioUrl} className="h-10 w-full max-w-xl" />}
      {error && (
        <p role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">
          {error}
        </p>
      )}
      {result && (
        <>
          <ScoreSummary result={result} />
          <FluencyReport state={fluency} />
          <TranscriptCard transcript={result.transcript} />
          <LanguageGrade
            grade={grading.status === "done" ? grading.grade : null}
            loading={grading.status === "pending" || grading.status === "running"}
            error={grading.status === "failed" ? grading.message : null}
          />
          <Card
            title="Word by word"
            description={
              problems
                ? `${problems} word${problems > 1 ? "s" : ""} to work on. Click a word to see its sounds.`
                : "No word stands out. Click a word to see its sounds."
            }
          >
            <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
              <WordList words={result.words} selected={selected} onSelect={setSelected} />
              <div className="rounded-lg border border-slate-200 p-4">
                {selectedWord ? (
                  <PhoneDetail word={selectedWord} />
                ) : (
                  <p className="text-sm text-slate-500">Select a word to see its sounds.</p>
                )}
              </div>
            </div>
          </Card>
        </>
      )}
    </section>
  );
}
