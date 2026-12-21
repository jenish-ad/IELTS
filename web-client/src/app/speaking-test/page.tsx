"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

import { Recorder } from "@/components/audio/Recorder";
import { averageMeasures, fluencyErrorMessage, MeasureList } from "@/components/fluency/FluencyReport";
import { languageErrorMessage, TenScore } from "@/components/language/LanguageGrade";
import { PartResult } from "@/components/speaking-test/PartResult";
import { Button, Spinner } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { ScoreRing } from "@/components/ui/ScoreRing";
import type { Recording } from "@/hooks/useRecorder";
import { analyzeFluency, analyzePronunciation, ApiError, analyzeLanguage } from "@/lib/api";
import { loadQuestionSet, PARTS, pickTest } from "@/lib/questions";
import type { FluencyResult, FluencyState } from "@/types/fluency";
import type { Grading, LanguageResult } from "@/types/language";
import type { PronunciationResult, Scores } from "@/types/pronunciation";
import type { Question, SpeakingPart } from "@/types/questions";
import type { Transcript } from "@/types/transcript";

/** Longest answer per part, in seconds. Part 2 uses the cue card's own time when it has one. */
const MAX_SECONDS: Record<SpeakingPart, number> = { 1: 60, 2: 120, 3: 90 };
const DEFAULT_PREP_SECONDS = 60;

const PART_INTROS: Record<SpeakingPart, string> = {
  1: "Introduction and interview: a short question about yourself. Answer in a few sentences.",
  2: "Long turn: read the cue card, prepare, then speak for up to two minutes.",
  3: "Discussion: a broader question linked to Part 2. Give your opinion and explain it.",
};

type Stage =
  | { kind: "loading" }
  | { kind: "load-error"; message: string }
  | { kind: "intro" }
  | { kind: "part"; part: SpeakingPart; preparing: boolean }
  | { kind: "analysing" }
  | { kind: "results" };

type Analysis =
  | { status: "pending" | "running" }
  | { status: "done"; result: PronunciationResult }
  | { status: "failed"; message: string };

type PerPart<T> = Record<SpeakingPart, T>;

const EMPTY_RECORDINGS: PerPart<Recording | null> = { 1: null, 2: null, 3: null };
const EMPTY_URLS: PerPart<string | null> = { 1: null, 2: null, 3: null };
const PENDING: PerPart<Analysis> = { 1: { status: "pending" }, 2: { status: "pending" }, 3: { status: "pending" } };
const PENDING_GRADES: PerPart<Grading> = { 1: { status: "pending" }, 2: { status: "pending" }, 3: { status: "pending" } };
const PENDING_FLUENCY: PerPart<FluencyState> = { 1: { status: "pending" }, 2: { status: "pending" }, 3: { status: "pending" } };

function messageOf(error: unknown): string {
  if (error instanceof ApiError) {
    return error.status === 0 ? `${error.message}. Is the server running?` : `The analysis failed: ${error.message}.`;
  }
  return "The analysis failed. Please try again.";
}

/** Mean of a criterion over the graded parts; null when none was. */
function averageGrade(grades: LanguageResult[], key: "vocabulary" | "grammar"): number | null {
  if (grades.length === 0) return null;
  return grades.reduce((sum, g) => sum + g[key].score, 0) / grades.length;
}

/** Mean 0-1 fluency score over the parts that have one; null when none has. */
function averageFluency(results: FluencyResult[]): number | null {
  const scores = results.map((r) => r.score).filter((s): s is number => s !== null);
  return scores.length === 0 ? null : scores.reduce((sum, s) => sum + s, 0) / scores.length;
}

function clock(seconds: number): string {
  const whole = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

/** Mean of each score over the parts that were scored; null when none was. */
function averageScores(results: PronunciationResult[]): Scores | null {
  const scored = results.map((r) => r.scores).filter((s): s is Scores => s !== null);
  if (scored.length === 0) return null;
  const mean = (key: keyof Scores) => scored.reduce((sum, s) => sum + s[key], 0) / scored.length;
  return { total: mean("total"), accuracy: mean("accuracy"), fluency: mean("fluency"), prosodic: mean("prosodic") };
}

/** Part 2 preparation countdown; calls `onDone` once when it reaches zero. */
function PrepTimer({ seconds, onDone }: { seconds: number; onDone: () => void }) {
  const [left, setLeft] = useState(seconds);
  useEffect(() => {
    const endsAt = performance.now() + seconds * 1000;
    const timer = window.setInterval(() => {
      const remaining = (endsAt - performance.now()) / 1000;
      setLeft(remaining);
      if (remaining <= 0) {
        window.clearInterval(timer);
        onDone();
      }
    }, 200);
    return () => window.clearInterval(timer);
  }, [seconds, onDone]);
  return (
    <div className="flex flex-wrap items-center gap-4">
      <span className="text-3xl font-semibold tabular-nums text-slate-900" aria-live="polite">
        {clock(left)}
      </span>
      <span className="text-sm text-slate-500">to prepare. Make notes if you like.</span>
      <Button variant="secondary" onClick={onDone}>
        Start speaking now
      </Button>
    </div>
  );
}

function CueCard({ question }: { question: Question }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-5">
      <p className="text-lg font-medium text-slate-900">{question.question}</p>
      {question.cue_card && question.cue_card.length > 0 && (
        <>
          <p className="mt-3 text-sm text-slate-600">You should say:</p>
          <ul className="mt-1 list-disc space-y-0.5 pl-5 text-slate-800">
            {question.cue_card.map((point) => (
              <li key={point}>{point}</li>
            ))}
          </ul>
        </>
      )}
      {question.cue_card_explain && <p className="mt-2 text-slate-800">{question.cue_card_explain}</p>}
    </div>
  );
}

function StepIndicator({ current }: { current: SpeakingPart | "results" }) {
  const steps: (SpeakingPart | "results")[] = [...PARTS, "results"];
  const index = steps.indexOf(current);
  return (
    <ol className="flex flex-wrap gap-2 text-sm">
      {steps.map((step, i) => (
        <li
          key={step}
          className={`rounded-full px-3 py-1 ${
            i === index ? "bg-slate-900 text-white" : i < index ? "bg-slate-200 text-slate-700" : "bg-slate-100 text-slate-400"
          }`}
        >
          {step === "results" ? "Results" : `Part ${step}`}
        </li>
      ))}
    </ol>
  );
}

export default function SpeakingTestPage() {
  const [questions, setQuestions] = useState<Question[]>([]);
  const [test, setTest] = useState<PerPart<Question> | null>(null);
  const [stage, setStage] = useState<Stage>({ kind: "loading" });
  const [recordings, setRecordings] = useState<PerPart<Recording | null>>(EMPTY_RECORDINGS);
  const [analyses, setAnalyses] = useState<PerPart<Analysis>>(PENDING);
  const [grades, setGrades] = useState<PerPart<Grading>>(PENDING_GRADES);
  const [fluency, setFluency] = useState<PerPart<FluencyState>>(PENDING_FLUENCY);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    loadQuestionSet(controller.signal)
      .then((loaded) => {
        setQuestions(loaded);
        setTest(pickTest(loaded));
        setStage({ kind: "intro" });
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setStage({ kind: "load-error", message: error instanceof Error ? error.message : String(error) });
      });
    return () => controller.abort();
  }, []);

  useEffect(() => () => abortRef.current?.abort(), []);

  // Playable URLs of the answers, freed when they change.
  const [audioUrls, setAudioUrls] = useState<PerPart<string | null>>(EMPTY_URLS);
  useEffect(() => {
    const urls: PerPart<string | null> = { ...EMPTY_URLS };
    for (const part of PARTS) {
      const recording = recordings[part];
      if (recording) urls[part] = URL.createObjectURL(recording.blob);
    }
    setAudioUrls(urls);
    return () => PARTS.forEach((part) => urls[part] && URL.revokeObjectURL(urls[part]));
  }, [recordings]);

  const currentPart = stage.kind === "part" ? stage.part : null;
  const onRecorded = useCallback(
    (recording: Recording | null) => {
      if (currentPart === null) return;
      setRecordings((current) => ({ ...current, [currentPart]: recording }));
    },
    [currentPart],
  );
  const endPreparation = useCallback(() => setStage({ kind: "part", part: 2, preparing: false }), []);

  function startPart(part: SpeakingPart) {
    setStage({ kind: "part", part, preparing: part === 2 });
  }

  function restart(newQuestions: boolean) {
    abortRef.current?.abort();
    if (newQuestions) setTest(pickTest(questions));
    setRecordings(EMPTY_RECORDINGS);
    setAnalyses(PENDING);
    setGrades(PENDING_GRADES);
    setFluency(PENDING_FLUENCY);
    setStage({ kind: "intro" });
  }

  /** Grades the vocabulary and grammar of one answer in the background; the results show it when it arrives. */
  function grade(part: SpeakingPart, transcript: string, signal: AbortSignal) {
    if (!transcript.trim()) {
      setGrades((current) => ({ ...current, [part]: { status: "failed", message: "No speech was recognized to grade." } }));
      return;
    }
    setGrades((current) => ({ ...current, [part]: { status: "running" } }));
    analyzeLanguage(transcript, test?.[part].question, signal)
      .then((result) => setGrades((current) => ({ ...current, [part]: { status: "done", grade: result } })))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setGrades((current) => ({ ...current, [part]: { status: "failed", message: languageErrorMessage(error) } }));
      });
  }

  /** Measures the fluency of one answer in the background, reusing the transcript of its pronunciation analysis. */
  function measureFluency(part: SpeakingPart, recording: Recording, transcript: Transcript, signal: AbortSignal) {
    setFluency((current) => ({ ...current, [part]: { status: "running" } }));
    analyzeFluency(recording.blob, recording.filename, { part, transcript }, signal)
      .then((result) => setFluency((current) => ({ ...current, [part]: { status: "done", result } })))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setFluency((current) => ({ ...current, [part]: { status: "failed", message: fluencyErrorMessage(error) } }));
      });
  }

  /**
   * Analyses the pronunciation of the three answers one after another (the models are shared), then shows the
   * results. As soon as an answer's transcript is ready, its vocabulary and grammar are graded and its fluency is
   * measured, in the background.
   */
  async function analyseAll() {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setAnalyses(PENDING);
    setGrades(PENDING_GRADES);
    setFluency(PENDING_FLUENCY);
    setStage({ kind: "analysing" });
    for (const part of PARTS) {
      const recording = recordings[part];
      if (!recording) {
        setAnalyses((current) => ({ ...current, [part]: { status: "failed", message: "No answer was recorded." } }));
        setGrades((current) => ({ ...current, [part]: { status: "failed", message: "No answer was recorded." } }));
        setFluency((current) => ({ ...current, [part]: { status: "failed", message: "No answer was recorded." } }));
        continue;
      }
      setAnalyses((current) => ({ ...current, [part]: { status: "running" } }));
      try {
        const result = await analyzePronunciation(recording.blob, recording.filename, undefined, controller.signal);
        setAnalyses((current) => ({ ...current, [part]: { status: "done", result } }));
        grade(part, result.transcript.text, controller.signal);
        measureFluency(part, recording, result.transcript, controller.signal);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setAnalyses((current) => ({ ...current, [part]: { status: "failed", message: messageOf(error) } }));
        setGrades((current) => ({ ...current, [part]: { status: "failed", message: "No transcript to grade." } }));
        setFluency((current) => ({ ...current, [part]: { status: "failed", message: "The answer could not be analysed." } }));
      }
    }
    if (abortRef.current === controller) setStage({ kind: "results" });
  }

  const header = (
    <div>
      <Link href="/" className="text-sm text-slate-500 hover:text-slate-900">
        ← All assessments
      </Link>
      <h1 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">Speaking test</h1>
      <p className="mt-1 max-w-2xl text-slate-600">
        One question from each part of the IELTS Speaking test. Record your answers, then get your pronunciation,
        fluency, vocabulary and grammar assessed for all three at once.
      </p>
    </div>
  );

  if (stage.kind === "loading") {
    return (
      <div className="space-y-6">
        {header}
        <p className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner className="text-slate-400" /> Loading the questions…
        </p>
      </div>
    );
  }

  if (stage.kind === "load-error" || !test) {
    return (
      <div className="space-y-6">
        {header}
        <p role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">
          {stage.kind === "load-error" ? `Sorry, ${stage.message}.` : "No test could be made from the question set."}
        </p>
      </div>
    );
  }

  if (stage.kind === "intro") {
    return (
      <div className="space-y-6">
        {header}
        <Card title="How it works">
          <ol className="list-decimal space-y-2 pl-5 text-slate-700">
            {PARTS.map((part) => (
              <li key={part}>
                <span className="font-medium text-slate-900">Part {part}.</span> {PART_INTROS[part]}
              </li>
            ))}
            <li>
              <span className="font-medium text-slate-900">Results.</span> Your three answers are analysed together.
            </li>
          </ol>
          <p className="mt-4 text-sm text-slate-500">Find a quiet place and allow the browser to use your microphone.</p>
          <div className="mt-5">
            <Button onClick={() => startPart(1)} className="px-6 py-2.5">
              Start the test
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  if (stage.kind === "part") {
    const { part, preparing } = stage;
    const question = test[part];
    const recording = recordings[part];
    const maxSeconds = part === 2 ? (question.speak_seconds ?? MAX_SECONDS[2]) : MAX_SECONDS[part];
    const isLast = part === 3;
    return (
      <div className="space-y-6">
        {header}
        <StepIndicator current={part} />
        <Card title={`Part ${part}`} description={PART_INTROS[part]}>
          <div className="space-y-5">
            {part === 2 ? (
              <CueCard question={question} />
            ) : (
              <p className="text-lg font-medium text-slate-900">{question.question}</p>
            )}
            {preparing ? (
              <PrepTimer seconds={question.prep_seconds ?? DEFAULT_PREP_SECONDS} onDone={endPreparation} />
            ) : (
              <>
                <Recorder key={part} onRecorded={onRecorded} maxSeconds={maxSeconds} />
                {recording && audioUrls[part] && (
                  <audio controls src={audioUrls[part]} className="h-10 w-full max-w-xl" />
                )}
                <div className="flex flex-wrap items-center gap-3">
                  <Button
                    onClick={() => (isLast ? void analyseAll() : startPart((part + 1) as SpeakingPart))}
                    disabled={!recording}
                    className="px-6 py-2.5"
                  >
                    {isLast ? "Finish and analyse" : `Next: Part ${part + 1}`}
                  </Button>
                  {!recording && <span className="text-sm text-slate-500">Record your answer to continue.</span>}
                </div>
              </>
            )}
          </div>
        </Card>
      </div>
    );
  }

  if (stage.kind === "analysing") {
    return (
      <div className="space-y-6">
        {header}
        <StepIndicator current="results" />
        <Card title="Analysing your answers" description="This takes a few seconds per answer, longer for the first.">
          <ul className="space-y-2" aria-live="polite">
            {PARTS.map((part) => {
              const analysis = analyses[part];
              return (
                <li key={part} className="flex items-center gap-3 text-sm">
                  {analysis.status === "running" ? (
                    <Spinner className="text-slate-500" />
                  ) : (
                    <span
                      aria-hidden="true"
                      className={`inline-block size-4 rounded-full ${
                        analysis.status === "done" ? "bg-emerald-500" : analysis.status === "failed" ? "bg-rose-500" : "bg-slate-200"
                      }`}
                    />
                  )}
                  <span className="text-slate-700">Part {part}</span>
                  <span className="text-slate-500">
                    {analysis.status === "running"
                      ? "analysing…"
                      : analysis.status === "done"
                        ? "done"
                        : analysis.status === "failed"
                          ? "failed"
                          : "waiting"}
                  </span>
                </li>
              );
            })}
          </ul>
        </Card>
      </div>
    );
  }

  // Results
  const done = PARTS.flatMap((part) => (analyses[part].status === "done" ? [analyses[part].result] : []));
  const overall = averageScores(done);
  const unreliable = done.filter((r) => !r.reliable).length;
  const failed = PARTS.filter((part) => analyses[part].status === "failed");
  const graded = PARTS.flatMap((part) => (grades[part].status === "done" ? [grades[part].grade] : []));
  const grading = PARTS.some((part) => grades[part].status === "running");
  const gradingFailed = PARTS.flatMap((part) => (grades[part].status === "failed" ? [grades[part].message] : []));
  const measured = PARTS.flatMap((part) => (fluency[part].status === "done" ? [fluency[part].result] : []));
  const fluencyScore = averageFluency(measured);
  const measuring = PARTS.some((part) => fluency[part].status === "running");

  return (
    <div className="space-y-8">
      {header}
      <StepIndicator current="results" />
      <Card
        title="Overall pronunciation"
        description={`Average of the ${done.length === 3 ? "three" : done.length} part${done.length === 1 ? "" : "s"} that could be scored.`}
        action={
          <div className="flex gap-2">
            <Button variant="secondary" onClick={() => restart(false)}>
              Retry same questions
            </Button>
            <Button onClick={() => restart(true)}>New questions</Button>
          </div>
        }
      >
        {overall ? (
          <div className="flex flex-col items-center gap-6 sm:flex-row sm:justify-around">
            <ScoreRing value={overall.total} label="Overall" size={148} muted={unreliable === done.length} />
            <div className="grid grid-cols-3 gap-4 sm:gap-8">
              <ScoreRing value={overall.accuracy} label="Accuracy" size={88} muted={unreliable === done.length} />
              <ScoreRing value={overall.fluency} label="Fluency" size={88} muted={unreliable === done.length} />
              <ScoreRing value={overall.prosodic} label="Prosody" size={88} muted={unreliable === done.length} />
            </div>
          </div>
        ) : (
          <p className="text-sm text-slate-600">None of the answers could be scored. Try again with longer answers.</p>
        )}
        <div className="mt-5 grid gap-3 sm:grid-cols-3">
          {PARTS.map((part) => {
            const analysis = analyses[part];
            const score = analysis.status === "done" ? analysis.result.scores?.total ?? null : null;
            return (
              <div key={part} className="rounded-lg bg-slate-50 p-3">
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Part {part}</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                  {score === null ? "–" : Math.round(score)}
                </p>
                {analysis.status === "done" && !analysis.result.reliable && (
                  <p className="text-xs text-amber-700">may not be reliable</p>
                )}
                {analysis.status === "failed" && <p className="text-xs text-rose-700">not analysed</p>}
              </div>
            );
          })}
        </div>
        {(unreliable > 0 || failed.length > 0) && (
          <p className="mt-4 text-sm text-amber-800">
            {failed.length > 0 && `Part ${failed.join(" and ")} could not be analysed. `}
            {unreliable > 0 && `${unreliable} answer${unreliable > 1 ? "s" : ""} may not be scored reliably: see below.`}
          </p>
        )}
        <p className="mt-4 text-xs text-slate-500">
          Scores run from 0 to 100 and cover pronunciation only, not grammar, vocabulary or what you said.
        </p>
      </Card>

      <Card
        title="Fluency features"
        description="Pauses, fillers, speed and repetitions, measured from your recordings: the average of the parts measured, out of 100. Separate from the pronunciation scores above."
      >
        <div className="flex flex-col items-center gap-6 sm:flex-row sm:justify-around">
          <ScoreRing
            value={fluencyScore === null ? null : fluencyScore * 100}
            label="Fluency features"
            size={120}
            muted={measured.length > 0 && measured.every((r) => !r.reliable)}
          />
          <div className="grid w-full max-w-md grid-cols-3 gap-3">
            {PARTS.map((part) => {
              const state = fluency[part];
              const score = state.status === "done" ? state.result.score : null;
              return (
                <div key={part} className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Part {part}</p>
                  <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                    {score === null ? "–" : Math.round(score * 100)}
                  </p>
                  {state.status === "done" && !state.result.reliable && (
                    <p className="text-xs text-amber-700">short answer</p>
                  )}
                  {state.status === "failed" && <p className="text-xs text-rose-700">not measured</p>}
                  {state.status === "running" && <p className="text-xs text-slate-500">measuring…</p>}
                </div>
              );
            })}
          </div>
        </div>
        {measuring && (
          <p className="mt-4 flex items-center gap-2 text-sm text-slate-500">
            <Spinner className="text-slate-400" /> Measuring…
          </p>
        )}
        {measured.length > 0 && (
          <div className="mt-6">
            <p className="mb-3 text-xs font-medium uppercase tracking-wide text-slate-500">
              Across your answers (longer answers count more)
            </p>
            <MeasureList {...averageMeasures(measured)} />
          </div>
        )}
        <p className="mt-4 text-xs text-slate-500">
          A guide, not an IELTS band. It covers how smoothly you speak, not what you say. See each part below for where
          you paused and what to work on.
        </p>
      </Card>

      <Card
        title="Vocabulary and grammar"
        description={
          graded.length > 0
            ? `Out of 10, the average of the ${graded.length === 3 ? "three" : graded.length} part${graded.length === 1 ? "" : "s"} graded from your transcripts.`
            : "Out of 10, graded from your transcripts."
        }
      >
        <div className="flex flex-wrap items-center gap-x-12 gap-y-4">
          <div>
            <p className="text-sm font-medium text-slate-600">Vocabulary</p>
            <TenScore value={averageGrade(graded, "vocabulary")} className="text-4xl" />
          </div>
          <div>
            <p className="text-sm font-medium text-slate-600">Grammar</p>
            <TenScore value={averageGrade(graded, "grammar")} className="text-4xl" />
          </div>
          {grading && (
            <p className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner className="text-slate-400" /> Grading…
            </p>
          )}
        </div>
        {!grading && gradingFailed.length > 0 && (
          <p className="mt-4 text-sm text-amber-800">
            {gradingFailed.length === 3 ? gradingFailed[0] : `${gradingFailed.length} part${gradingFailed.length > 1 ? "s" : ""} could not be graded: see below.`}
          </p>
        )}
      </Card>

      {PARTS.map((part) => {
        const analysis = analyses[part];
        return (
          <PartResult
            key={part}
            question={test[part]}
            audioUrl={audioUrls[part]}
            result={analysis.status === "done" ? analysis.result : null}
            error={analysis.status === "failed" ? analysis.message : null}
            grading={grades[part]}
            fluency={fluency[part]}
          />
        );
      })}
    </div>
  );
}
