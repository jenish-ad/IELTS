"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type RecorderStatus = "idle" | "requesting" | "recording";

export interface Recording {
  blob: Blob;
  /** File name with an extension the server accepts (webm or m4a). */
  filename: string;
  seconds: number;
}

/** Formats the server accepts, in order of preference: Chrome and Firefox record webm, Safari mp4. */
const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];

function pickMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  return MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
}

function extensionOf(mimeType: string): string {
  return mimeType.includes("mp4") ? "m4a" : "webm";
}

/**
 * Microphone recording with a live input level (0-1) and elapsed time.
 * Stops on its own after `maxSeconds`.
 */
export function useRecorder({ maxSeconds = 120 }: { maxSeconds?: number } = {}) {
  const [status, setStatus] = useState<RecorderStatus>("idle");
  const [level, setLevel] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [error, setError] = useState<string | null>(null);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const frameRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);

  const release = useCallback(() => {
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    if (timerRef.current !== null) window.clearInterval(timerRef.current);
    frameRef.current = null;
    timerRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    void contextRef.current?.close();
    contextRef.current = null;
    setLevel(0);
  }, []);

  const stop = useCallback(() => {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }, []);

  const start = useCallback(async () => {
    setError(null);
    const mimeType = pickMimeType();
    if (!navigator.mediaDevices?.getUserMedia || mimeType === undefined) {
      setError("This browser cannot record audio here. Upload a file instead.");
      return;
    }
    setStatus("requesting");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setStatus("idle");
      setError("Microphone access was refused. Allow it in the browser, or upload a file instead.");
      return;
    }
    streamRef.current = stream;

    // Live level: RMS of the waveform, drawn on every animation frame.
    const context = new AudioContext();
    contextRef.current = context;
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const draw = () => {
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (const value of samples) sum += value * value;
      setLevel(Math.min(1, Math.sqrt(sum / samples.length) * 5));
      frameRef.current = requestAnimationFrame(draw);
    };
    draw();

    const chunks: Blob[] = [];
    const recorder = new MediaRecorder(stream, { mimeType });
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    recorder.onstop = () => {
      const seconds = (performance.now() - startedAtRef.current) / 1000;
      const type = recorder.mimeType || mimeType;
      setRecording({ blob: new Blob(chunks, { type }), filename: `recording.${extensionOf(type)}`, seconds });
      setStatus("idle");
      release();
    };

    setRecording(null);
    setElapsed(0);
    startedAtRef.current = performance.now();
    recorder.start(250);
    setStatus("recording");
    timerRef.current = window.setInterval(() => {
      const seconds = (performance.now() - startedAtRef.current) / 1000;
      setElapsed(seconds);
      if (seconds >= maxSeconds) stop();
    }, 200);
  }, [maxSeconds, release, stop]);

  const reset = useCallback(() => {
    setRecording(null);
    setElapsed(0);
    setError(null);
  }, []);

  // Free the microphone if the component goes away mid-recording.
  useEffect(
    () => () => {
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        recorder.onstop = null;
        recorder.stop();
      }
      release();
    },
    [release],
  );

  return { status, level, elapsed, recording, error, start, stop, reset, maxSeconds };
}
