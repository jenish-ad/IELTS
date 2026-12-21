"use client";

import Link from "next/link";
import { type ChangeEvent, type FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { Recorder } from "@/components/audio/Recorder";
import { BandEstimate, bandErrorMessage } from "@/components/band/BandEstimate";
import { FluencyReport, fluencyErrorMessage } from "@/components/fluency/FluencyReport";
import { LanguageGrade, languageErrorMessage } from "@/components/language/LanguageGrade";
import { PhoneDetail } from "@/components/pronunciation/PhoneDetail";
import { ScoreSummary } from "@/components/pronunciation/ScoreSummary";
import { isProblem, WordList } from "@/components/pronunciation/WordList";
import { TranscriptCard } from "@/components/transcript/TranscriptCard";
import { Button, Spinner } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import type { Recording } from "@/hooks/useRecorder";
import { analyzeFluency, analyzeLanguage, analyzePronunciation, ApiError, predictBand } from "@/lib/api";
import { bandAnswer } from "@/lib/band";
import type { BandState } from "@/types/band";
import type { FluencyState } from "@/types/fluency";
import type { Grading } from "@/types/language";
import type { PronunciationResult } from "@/types/pronunciation";
import type { Transcript } from "@/types/transcript";

const ACCEPTED = [".webm", ".wav", ".mp3", ".m4a"];
const MAX_UPLOAD_MB = 20;
const EXAMPLES = [
  "I usually spend my weekends reading and walking in the park.",
  "The city where I grew up has changed a lot in the last ten years.",
  "Learning a new language takes patience, practice and a lot of listening.",
];

interface Clip {
  blob: Blob;
  filename: string;
  source: "recorded" | "uploaded";
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) {
    return error.status === 0
      ? `${error.message}. Is the server running?`
      : `The analysis failed: ${error.message}.`;
  }
  return "The analysis failed. Please try again.";
}

export default function PronunciationPage() {
  const [clip, setClip] = useState<Clip | null>(null);
  const [clipUrl, setClipUrl] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PronunciationResult | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  /** Vocabulary and grammar: free speech only (read aloud, the words are the given sentence's, not the speaker's). */
  const [grading, setGrading] = useState<Grading | null>(null);
  /** Fluency features of the same clip, measured once the pronunciation result (and its transcript) is in. */
  const [fluency, setFluency] = useState<FluencyState | null>(null);
  /** Estimated IELTS band, free speech only: requested once fluency and grading have both finished (or failed). */
  const [band, setBand] = useState<BandState | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // A playable URL for the current clip, freed when the clip changes.
  useEffect(() => {
    if (!clip) {
      setClipUrl(null);
      return;
    }
    const url = URL.createObjectURL(clip.blob);
    setClipUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [clip]);

  useEffect(() => () => abortRef.current?.abort(), []);

  // The band model reads every analysis of the clip, so it runs last. A failed fluency or grading result is
  // sent as missing: the band is still estimated, and flagged as less reliable.
  useEffect(() => {
    if (!result || result.mode !== "free" || band !== null || !fluency || !grading) return;
    const settled = (status: string) => status === "done" || status === "failed";
    if (!settled(fluency.status) || !settled(grading.status)) return;
    const signal = abortRef.current?.signal;
    const answer = bandAnswer(
      result,
      fluency.status === "done" ? fluency.result : null,
      grading.status === "done" ? grading.grade : null,
    );
    setBand({ status: "running" });
    predictBand([answer], signal)
      .then((estimate) => setBand({ status: "done", result: estimate }))
      .catch((caught: unknown) => {
        if (caught instanceof DOMException && caught.name === "AbortError") return;
        setBand({ status: "failed", message: bandErrorMessage(caught) });
      });
  }, [result, fluency, grading, band]);

  const onRecorded = useCallback((recording: Recording | null) => {
    if (recording) {
      setClip({ blob: recording.blob, filename: recording.filename, source: "recorded" });
      setError(null);
    } else {
      setClip((current) => (current?.source === "recorded" ? null : current));
    }
  }, []);

  function onUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ACCEPTED.includes(extension)) {
      setError(`Unsupported file: send ${ACCEPTED.join(", ")}.`);
      return;
    }
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setError(`The file is larger than ${MAX_UPLOAD_MB} MB.`);
      return;
    }
    setClip({ blob: file, filename: file.name, source: "uploaded" });
    setError(null);
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!clip) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError(null);
    setResult(null);
    setSelected(null);
    setGrading(null);
    setFluency(null);
    setBand(null);
    try {
      const analysis = await analyzePronunciation(clip.blob, clip.filename, text, controller.signal);
      setResult(analysis);
      setSelected(analysis.words.find(isProblem)?.position ?? null);
      measureFluency(clip, analysis.transcript, controller.signal);
      if (analysis.mode === "free") gradeLanguage(analysis.transcript.text, controller.signal);
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === "AbortError") return;
      setError(messageOf(caught));
    } finally {
      if (abortRef.current === controller) setLoading(false);
    }
  }

  /** Measures the fluency features of the clip in the background, reusing the pronunciation transcript. */
  function measureFluency(source: Clip, transcript: Transcript, signal: AbortSignal) {
    setFluency({ status: "running" });
    analyzeFluency(source.blob, source.filename, { transcript }, signal)
      .then((result) => setFluency({ status: "done", result }))
      .catch((caught: unknown) => {
        if (caught instanceof DOMException && caught.name === "AbortError") return;
        setFluency({ status: "failed", message: fluencyErrorMessage(caught) });
      });
  }

  /** Grades the vocabulary and grammar of a free-speech transcript in the background. */
  function gradeLanguage(transcript: string, signal: AbortSignal) {
    if (!transcript.trim()) {
      setGrading({ status: "failed", message: "No speech was recognized to grade." });
      return;
    }
    setGrading({ status: "running" });
    analyzeLanguage(transcript, undefined, signal)
      .then((grade) => setGrading({ status: "done", grade }))
      .catch((caught: unknown) => {
        if (caught instanceof DOMException && caught.name === "AbortError") return;
        setGrading({ status: "failed", message: languageErrorMessage(caught) });
      });
  }

  const selectedWord = result?.words.find((word) => word.position === selected) ?? null;
  const problems = result ? result.words.filter(isProblem).length : 0;

  return (
    <div className="space-y-6">
      <div>
        <Link href="/" className="text-sm text-slate-500 hover:text-slate-900">
          ← All assessments
        </Link>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">Pronunciation</h1>
        <p className="mt-1 max-w-2xl text-slate-600">
          Record yourself or upload a clip. Type the sentence you read to have every word checked against it, or leave it
          empty to assess free speech, such as an answer to a Part 2 cue card. Every clip also gets its fluency features
          measured (pauses, fillers, speed, repetitions); free speech also gets its vocabulary and grammar scored and an
          estimated IELTS band.
        </p>
      </div>

      <form onSubmit={onSubmit} className="space-y-6">
        <Card title="1. Your recording" description="webm, wav, mp3 or m4a, up to 2 minutes">
          <div className="space-y-4">
            <Recorder onRecorded={onRecorded} disabled={loading} />
            <div className="flex flex-wrap items-center gap-3 text-sm text-slate-500">
              <span>or</span>
              <Button variant="secondary" onClick={() => fileInputRef.current?.click()} disabled={loading}>
                Upload a file
              </Button>
              <input
                ref={fileInputRef}
                type="file"
                accept={`${ACCEPTED.join(",")},audio/webm,audio/wav,audio/mpeg,audio/mp4`}
                onChange={onUpload}
                className="hidden"
              />
            </div>
            {clip && clipUrl && (
              <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-50 p-3">
                <audio controls src={clipUrl} className="h-10 max-w-full flex-1" />
                <span className="text-sm text-slate-600">
                  {clip.source === "recorded" ? "Your recording" : clip.filename}
                </span>
                <Button variant="ghost" onClick={() => setClip(null)} disabled={loading}>
                  Remove
                </Button>
              </div>
            )}
          </div>
        </Card>

        <Card title="2. The sentence you read (optional)" description="Leave empty for free speech.">
          <textarea
            value={text}
            onChange={(event) => setText(event.target.value)}
            maxLength={1000}
            rows={3}
            placeholder="e.g. The city where I grew up has changed a lot in the last ten years."
            className="w-full resize-y rounded-lg border border-slate-300 p-3 text-slate-900 placeholder:text-slate-400 focus:border-slate-900 focus:outline-none"
          />
          <div className="mt-2 flex flex-wrap gap-2">
            {EXAMPLES.map((example) => (
              <button
                key={example}
                type="button"
                onClick={() => setText(example)}
                className="rounded-full border border-slate-200 px-3 py-1 text-xs text-slate-600 hover:border-slate-400 hover:text-slate-900"
              >
                {example}
              </button>
            ))}
          </div>
        </Card>

        <div className="flex flex-wrap items-center gap-4">
          <Button type="submit" disabled={!clip} loading={loading} className="px-6 py-2.5">
            {loading ? "Analysing…" : "Analyse pronunciation"}
          </Button>
          {loading && (
            <span className="flex items-center gap-2 text-sm text-slate-500" aria-live="polite">
              <Spinner className="text-slate-400" />
              This takes a few seconds, longer for the first analysis.
            </span>
          )}
          {!clip && !loading && <span className="text-sm text-slate-500">Record or upload a clip first.</span>}
        </div>
        {error && (
          <p role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">
            {error}
          </p>
        )}
      </form>

      {result && (
        <div className="space-y-6">
          {band && <BandEstimate state={band} />}
          <ScoreSummary result={result} />
          {fluency && <FluencyReport state={fluency} />}
          <TranscriptCard transcript={result.transcript} />
          {grading && (
            <LanguageGrade
              grade={grading.status === "done" ? grading.grade : null}
              loading={grading.status === "pending" || grading.status === "running"}
              error={grading.status === "failed" ? grading.message : null}
            />
          )}
          <Card
            title={result.mode === "read" ? "Your sentence" : "Word by word"}
            description={
              problems
                ? `${problems} word${problems > 1 ? "s" : ""} to work on. Click a word to compare the expected and heard sounds.`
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
        </div>
      )}
    </div>
  );
}
