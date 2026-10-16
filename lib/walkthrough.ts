/**
 * Video walkthrough core: a screen recording with spoken commentary becomes a
 * deterministic "bundle" that an agent reads; the agent writes findings.json
 * (validated by `checkFindings`), rendered to TASKS.md (`renderTasks`) and
 * BRIEF.md (`renderBrief`).
 *
 * Extraction pipeline: proxy encode -> speech map (silence detection in TS) ->
 * Whisper on speech only -> hallucination filter -> one scene-score pass ->
 * stability-snapped, visually de-duplicated screenshots (from the original) ->
 * optional condensed review clip.
 *
 * All steps are no-throw: results carry `{ ok, reasons, ... }`. External
 * binaries (ffmpeg, whisper-cli) run through async `Bun.spawn` with argv arrays
 * and timeouts that kill the child, so this can run inside a server.
 */
import { createHash } from "node:crypto";
import { existsSync, statSync } from "node:fs";
import { mkdir, readdir, rm, writeFile } from "node:fs/promises";
import { availableParallelism, homedir } from "node:os";
import { basename, dirname, extname, join, resolve } from "node:path";
import fullConfig from "../config.json" with { type: "json" };
import { hashFile, probeMedia } from "./media.ts";

const config = { walkthrough: fullConfig };
export type WalkthroughConfig = typeof fullConfig;

// ---------------------------------------------------------------- types

export type Interval = { startMs: number; endMs: number };
export type KeepWindow = { fromMs: number; toMs: number; condensedAtMs: number };

export type WalkthroughManifest = {
  schemaVersion: 1;
  createdAt: string;
  source: {
    file: string;
    /** Absolute path of the video at extraction time (absent in older bundles). */
    path?: string;
    sha256: string;
    bytes: number;
    durationMs: number;
    width: number;
    height: number;
    videoCodec: string;
    hasAudio: boolean;
  };
  transcription: {
    engine: "whisper.cpp" | "groq";
    model: string;
    language: string;
    status: "ok" | "silent" | "no_audio" | "failed";
    reason?: string;
    /** True when audio left the machine. */
    remote?: boolean;
    disclosure?: string;
    fallbackFrom?: "groq";
    fallbackReason?: string;
  };
  proxy?: { file: string; width: number; height: number; fps: number; bytes: number };
  speech?: {
    thresholdDb: number;
    floorDb: number;
    speechDb: number;
    /** Padded speech intervals (what is kept before condensing). */
    intervals: Interval[];
    /** Unpadded speech intervals (used by the hallucination filter). */
    coreIntervals: Interval[];
    keep: KeepWindow[];
    cutMs: number;
  };
  condensed?: { file: string; durationMs: number; bytes: number };
  segments: { id: string; startMs: number; endMs: number; text: string; sceneId: string; frameIds: string[]; timing?: "uncertain" }[];
  droppedSegments?: { startMs: number; endMs: number; text: string; reason: string }[];
  scenes: { id: string; startMs: number; endMs: number; frameId: string }[];
  frames: {
    id: string;
    atMs: number;
    file: string;
    kinds: ("scene" | "segment" | "manual")[];
    sceneId: string;
    segmentIds: string[];
    /** Scene-change score at the frame (lower = more stable). */
    score?: number;
    why?: string;
  }[];
  timingsMs?: Record<string, number>;
  toolchain?: {
    ffmpeg: string;
    whisperCpp?: string;
    modelSha256?: string;
    groqModel?: string;
    whisperThreads?: number;
    configSha256: string;
    extractorVersion: number;
  };
  /** sha256 over source, transcript, scenes, frames (pixels) and toolchain; stable across identical extractions. */
  contentKey?: string;
  /** Present on audio-phase bundles only. */
  phase?: "audio";
  warnings: string[];
};

export const FINDING_KINDS = ["bug", "ux", "visual", "copy", "feature", "performance", "question"] as const;
export const FINDING_SEVERITIES = ["blocker", "major", "minor", "cosmetic"] as const;
const CONFIDENCES = ["high", "medium", "low"] as const;
const EXPECTED_SOURCES = ["stated", "inferred"] as const;

export type WalkthroughFinding = {
  id: string;
  title: string;
  kind: (typeof FINDING_KINDS)[number];
  severity: (typeof FINDING_SEVERITIES)[number];
  screen: string;
  observed: string;
  expected: string;
  expectedSource: "stated" | "inferred";
  quote: string;
  segmentIds: string[];
  frameIds: string[];
  startMs: number;
  endMs: number;
  acceptanceCriteria: string[];
  confidence: "high" | "medium" | "low";
  needsClarification?: string;
};

export type WalkthroughBrief = {
  title: string;
  app: string;
  goal: string;
  context: string;
  themes: { name: string; findingIds: string[] }[];
  priorities: string;
  keep: { note: string; segmentIds: string[] }[];
  openQuestions: { question: string; recommended: string; findingIds: string[] }[];
  alsoNoticed: { note: string; frameIds: string[] }[];
  outOfScope: string[];
};

export type WalkthroughFindings = {
  schemaVersion: 1;
  videoSha256: string;
  summary: string;
  brief: WalkthroughBrief;
  findings: WalkthroughFinding[];
  ignoredSegments: { segmentId: string; reason: string }[];
};

export type RawSegment = { startMs: number; endMs: number; text: string; timing?: "uncertain" };
export type SceneSpan = { startMs: number; endMs: number };

export type ExtractOptions = {
  outDir?: string;
  model?: string;
  language?: string;
  prompt?: string;
  threads?: number;
  /** Build condensed.mp4 (default true). */
  condense?: boolean;
  /** "audio": stop after the speech map (windows/*.flac + windows.json). "finish": resume from that bundle with `transcript`. */
  phase?: "audio" | "finish";
  transcript?: TranscribeResult;
  transcriber?: Transcriber;
  engine?: EngineChoice;
  /** Stage boundary notifications (progress only; never throws into the pipeline). */
  onStage?: (stage: WalkthroughStage, detail?: string) => void;
};
export type WalkthroughStage = "probe" | "proxy" | "speech" | "transcribe" | "frames" | "condense";

export type ExtractResult = {
  ok: boolean;
  reasons: string[];
  warnings: string[];
  bundleDir: string;
  manifest?: WalkthroughManifest;
  /** Audio phase: the windows to transcribe. */
  windows?: WindowInfo[];
};

export type CheckResult = { ok: boolean; reasons: string[]; warnings: string[] };

// ---------------------------------------------------------------- helpers

export const fmtTime = (ms: number): string => {
  const tenths = Math.floor(Math.max(0, ms) / 100);
  const minutes = Math.floor(tenths / 600);
  const seconds = ((tenths % 600) / 10).toFixed(1).padStart(4, "0");
  return `${String(minutes).padStart(2, "0")}:${seconds}`;
};

const pad = (n: number, width: number) => String(n).padStart(width, "0");

const tsToMs = (ts: string): number => {
  const m = /^(\d+):(\d+):(\d+)[,.](\d+)$/.exec(ts.trim());
  return m ? ((Number(m[1]) * 60 + Number(m[2])) * 60 + Number(m[3])) * 1000 + Number(m[4].padEnd(3, "0").slice(0, 3)) : 0;
};

// ---------------------------------------------------------------- pure parsers

const NON_SPEECH = /^(\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪\s]+)$/u;

/** Parse whisper.cpp `-oj` output. Never throws; returns empty on garbage. */
export const parseWhisperJson = (raw: string): { language?: string; segments: RawSegment[] } => {
  let data: any;
  try {
    data = JSON.parse(raw);
  } catch {
    return { segments: [] };
  }
  const segments: RawSegment[] = [];
  for (const item of Array.isArray(data?.transcription) ? data.transcription : []) {
    const text = String(item?.text ?? "").trim();
    if (!text || NON_SPEECH.test(text)) continue;
    const startMs = Number.isFinite(item?.offsets?.from) ? Number(item.offsets.from) : tsToMs(String(item?.timestamps?.from ?? ""));
    const endRaw = Number.isFinite(item?.offsets?.to) ? Number(item.offsets.to) : tsToMs(String(item?.timestamps?.to ?? ""));
    segments.push({ startMs, endMs: Math.max(endRaw, startMs + 1), text });
  }
  segments.sort((a, b) => a.startMs - b.startMs);
  const language = typeof data?.result?.language === "string" && data.result.language ? data.result.language : undefined;
  return { language, segments };
};

/** Scenes from cut times; scenes shorter than minSceneMs merge into the previous one. */
export const buildScenes = (cutsMs: number[], durationMs: number, minSceneMs: number): SceneSpan[] => {
  const bounds = [0, ...[...new Set(cutsMs)].filter((c) => c > 0 && c < durationMs).sort((a, b) => a - b), durationMs];
  const out: SceneSpan[] = [];
  for (let i = 0; i < bounds.length - 1; i++) {
    const startMs = bounds[i];
    const endMs = bounds[i + 1];
    if (endMs <= startMs) continue;
    const prev = out[out.length - 1];
    if (prev && endMs - startMs < minSceneMs) prev.endMs = endMs;
    else out.push({ startMs, endMs });
  }
  if (out.length > 1 && out[0].endMs - out[0].startMs < minSceneMs) {
    out[1].startMs = out[0].startMs;
    out.shift();
  }
  if (!out.length) out.push({ startMs: 0, endMs: Math.max(durationMs, 1) });
  return out;
};

// ---------------------------------------------------------------- WAV

/** Parse a RIFF/WAVE pcm_s16le buffer (walks chunks; never assumes a 44-byte header). */
export const parseWav = (buf: Uint8Array): { rate: number; channels: number; samples: Int16Array } | undefined => {
  if (buf.length < 12) return undefined;
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (o: number) => String.fromCharCode(buf[o], buf[o + 1], buf[o + 2], buf[o + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return undefined;
  let rate = 0;
  let channels = 0;
  let bits = 0;
  let off = 12;
  while (off + 8 <= buf.length) {
    const id = tag(off);
    const size = dv.getUint32(off + 4, true);
    const body = off + 8;
    if (id === "fmt " && body + 16 <= buf.length) {
      channels = dv.getUint16(body + 2, true);
      rate = dv.getUint32(body + 4, true);
      bits = dv.getUint16(body + 14, true);
    } else if (id === "data") {
      if (bits !== 16 || !rate) return undefined;
      const n = Math.floor(Math.min(size, buf.length - body) / 2); // streamed WAVs may carry a bogus size
      const samples = new Int16Array(n);
      for (let i = 0; i < n; i++) samples[i] = dv.getInt16(body + 2 * i, true);
      return { rate, channels, samples };
    }
    off = body + size + (size & 1);
  }
  return undefined;
};

export const encodeWav = (samples: Int16Array, rate: number): Uint8Array => {
  const out = new Uint8Array(44 + samples.length * 2);
  const dv = new DataView(out.buffer);
  const put = (o: number, s: string) => [...s].forEach((c, i) => (out[o + i] = c.charCodeAt(0)));
  put(0, "RIFF");
  dv.setUint32(4, 36 + samples.length * 2, true);
  put(8, "WAVEfmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, rate, true);
  dv.setUint32(28, rate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  put(36, "data");
  dv.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) dv.setInt16(44 + 2 * i, samples[i], true);
  return out;
};

// ---------------------------------------------------------------- speech map

export type SpeechCfg = Pick<WalkthroughConfig, "silenceMinDb" | "silenceMaxDb" | "silenceMinMs" | "speechPadMs">;
export type SpeechMap = {
  thresholdDb: number;
  floorDb: number;
  speechDb: number;
  /** Speech padded by speechPadMs (merged, clipped to the audio). */
  speech: Interval[];
  /** Speech without padding. */
  core: Interval[];
  /** Complement of `speech`. */
  silence: Interval[];
};

const WINDOW_MS = 30;
const BLIP_MS = 250;
const HYSTERESIS_DB = 3;

const mergeIntervals = (xs: Interval[], maxGapMs: number): Interval[] => {
  const out: Interval[] = [];
  for (const x of [...xs].sort((a, b) => a.startMs - b.startMs)) {
    const prev = out[out.length - 1];
    if (prev && x.startMs - prev.endMs < maxGapMs) prev.endMs = Math.max(prev.endMs, x.endMs);
    else out.push({ ...x });
  }
  return out;
};

export const complement = (xs: Interval[], totalMs: number): Interval[] => {
  const out: Interval[] = [];
  let at = 0;
  for (const x of xs) {
    if (x.startMs > at) out.push({ startMs: at, endMs: x.startMs });
    at = Math.max(at, x.endMs);
  }
  if (at < totalMs) out.push({ startMs: at, endMs: totalMs });
  return out;
};

/** Pure speech/silence map from int16 PCM samples (adaptive threshold + hysteresis). */
export const speechMap = (samples: ArrayLike<number>, rate: number, cfg: SpeechCfg = config.walkthrough): SpeechMap => {
  const totalMs = Math.round((samples.length / rate) * 1000);
  const win = Math.max(1, Math.round((rate * WINDOW_MS) / 1000));
  const n = Math.ceil(samples.length / win);
  if (!n) return { thresholdDb: cfg.silenceMinDb, floorDb: -120, speechDb: -120, speech: [], core: [], silence: [] };
  const db = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const from = i * win;
    const to = Math.min(samples.length, from + win);
    let sum = 0;
    for (let j = from; j < to; j++) sum += samples[j] * samples[j];
    const rms = Math.sqrt(sum / (to - from)) / 32768;
    db[i] = rms > 0 ? Math.max(-120, 20 * Math.log10(rms)) : -120;
  }
  const sorted = Array.from(db).sort((a, b) => a - b);
  const pct = (q: number) => sorted[Math.min(n - 1, Math.floor(q * (n - 1)))];
  const floorDb = pct(0.1);
  const speechDb = pct(0.9);
  const thresholdDb = Math.min(cfg.silenceMaxDb, Math.max(cfg.silenceMinDb, floorDb + 0.35 * (speechDb - floorDb)));

  const raw: Interval[] = [];
  let start = -1;
  for (let i = 0; i < n; i++) {
    if (start < 0 && db[i] > thresholdDb) start = i;
    else if (start >= 0 && db[i] < thresholdDb - HYSTERESIS_DB) {
      raw.push({ startMs: start * WINDOW_MS, endMs: Math.min(totalMs, i * WINDOW_MS) });
      start = -1;
    }
  }
  if (start >= 0) raw.push({ startMs: start * WINDOW_MS, endMs: totalMs });

  const core = mergeIntervals(raw, cfg.silenceMinMs).filter((x) => x.endMs - x.startMs >= BLIP_MS);
  const speech = mergeIntervals(
    core.map((x) => ({ startMs: Math.max(0, x.startMs - cfg.speechPadMs), endMs: Math.min(totalMs, x.endMs + cfg.speechPadMs) })),
    1,
  );
  return { thresholdDb, floorDb, speechDb, speech, core, silence: complement(speech, totalMs) };
};

/** Keep windows: padded speech merged across gaps < condenseMinGapMs; the rest is cut. */
export const buildKeepMap = (speech: Interval[], durationMs: number, condenseMinGapMs: number): { keep: KeepWindow[]; cutMs: number } => {
  const merged = mergeIntervals(speech, condenseMinGapMs);
  let at = 0;
  const keep = merged.map((m) => {
    const w = { fromMs: m.startMs, toMs: Math.min(m.endMs, durationMs), condensedAtMs: at };
    at += w.toMs - w.fromMs;
    return w;
  });
  return { keep, cutMs: Math.max(0, durationMs - at) };
};

/**
 * Whisper runs once per keep window, so segment times are local to the window:
 * original time = window start + local time, clamped to the window. A loop or
 * a timestamp slip can therefore never leak outside its own window.
 */
export const offsetSegment = (seg: RawSegment, win: { fromMs: number; toMs: number }): RawSegment => {
  const startMs = Math.min(win.toMs - 1, Math.max(win.fromMs, win.fromMs + seg.startMs));
  const endMs = Math.max(startMs + 1, Math.min(win.toMs, win.fromMs + seg.endMs));
  return { startMs, endMs, text: seg.text };
};

// ---------------------------------------------------------------- hallucination filter

/** Phrases Whisper emits on silence/outros. Matched normalized + case-insensitive (substring). */
export const WHISPER_BOILERPLATE = [
  "sous-titres réalisés par la communauté d'amara.org",
  "sous-titrage st' 501",
  "merci d'avoir regardé cette vidéo",
  "thank you for watching",
  "thanks for watching",
  "subtitles by the amara.org community",
  "i'll see you next time",
  "see you in the next video",
  "please subscribe to my channel",
  "이 영상은 제작지원에 참여해주신 분들께 진심으로 감사드립니다",
  "字幕由amara.org社群提供",
] as const;

const overlapMs = (a: Interval, b: Interval) => Math.max(0, Math.min(a.endMs, b.endMs) - Math.max(a.startMs, b.startMs));

/** Whole-text fillers Whisper emits on near-silence; dropped only when they sit outside detected speech. */
const FILLER_HALLUCINATIONS = ["thank you", "thanks", "you", "bye", "merci", "okay", "ok"];

export type DroppedSegment = { startMs: number; endMs: number; text: string; reason: string };

const words = (t: string) => normalizeQuote(t).split(" ").filter(Boolean);

/** Shortest period p (<= 12 words) such that the whole word list is that phrase repeated >= 3 times (a partial tail is allowed). */
export const internalRepeat = (text: string): { phrase: string; times: number } | undefined => {
  const w = words(text);
  for (let p = 1; p <= Math.min(12, Math.floor(w.length / 3)); p++) {
    let ok = true;
    for (let i = p; i < w.length && ok; i++) ok = w[i] === w[i % p];
    const times = Math.floor(w.length / p);
    if (ok && times >= 3) return { phrase: w.slice(0, p).join(" "), times };
  }
  return undefined;
};

/** Deterministic loop collapse: identical consecutive segments merge into one; internally repeated phrases shrink to one copy. */
export const collapseRepetitions = (segsIn: RawSegment[]): { kept: RawSegment[]; dropped: DroppedSegment[]; loops: number } => {
  const segs = [...segsIn].sort((a, b) => a.startMs - b.startMs);
  const kept: RawSegment[] = [];
  const dropped: DroppedSegment[] = [];
  let loops = 0;
  for (const s of segs) {
    const prev = kept[kept.length - 1];
    const n = normalizeQuote(s.text);
    if (prev && n && normalizeQuote(prev.text) === n) {
      prev.endMs = Math.max(prev.endMs, s.endMs);
      dropped.push({ ...s, reason: "repetition loop" });
      loops++;
      continue;
    }
    const rep = internalRepeat(s.text);
    if (rep) {
      dropped.push({ ...s, reason: `internal repetition (${rep.times}x "${rep.phrase}") collapsed to one copy` });
      kept.push({ ...s, text: s.text.split(/\s+/).slice(0, rep.phrase.split(" ").length).join(" ") });
      loops++;
    } else kept.push({ ...s });
  }
  return { kept, dropped, loops };
};

/**
 * Re-time segments against the acoustic speech map. Whisper's own segment bounds snap to 30 s chunks and token
 * timestamps smear across pauses, so: trim each segment to the speech it overlaps (+- padMs), and split it at
 * pauses >= minGapMs, sharing its words between the parts in proportion to their speech duration.
 */
export const alignSegmentsToSpeech = (segs: RawSegment[], core: Interval[], opts: { minGapMs?: number; padMs?: number } = {}): RawSegment[] => {
  const minGap = opts.minGapMs ?? 2500;
  const pad = opts.padMs ?? 200;
  const out: RawSegment[] = [];
  for (const seg of segs) {
    const hits = core
      .map((c) => ({ startMs: Math.max(c.startMs, seg.startMs), endMs: Math.min(c.endMs, seg.endMs) }))
      .filter((c) => c.endMs - c.startMs > 0);
    if (!hits.length) {
      out.push(seg);
      continue;
    }
    const parts: Interval[][] = [[hits[0]]];
    for (const h of hits.slice(1)) {
      const last = parts[parts.length - 1];
      if (h.startMs - last[last.length - 1].endMs >= minGap) parts.push([h]);
      else last.push(h);
    }
    const bounds = parts.map((g) => ({ startMs: Math.max(seg.startMs, g[0].startMs - pad), endMs: Math.min(seg.endMs, g[g.length - 1].endMs + pad), speech: g.reduce((a, c) => a + c.endMs - c.startMs, 0) }));
    const ws = seg.text.split(/\s+/).filter(Boolean);
    if (bounds.length === 1 || ws.length < bounds.length) {
      out.push({ ...seg, startMs: bounds[0].startMs, endMs: bounds[bounds.length - 1].endMs });
      continue;
    }
    const total = bounds.reduce((a, b) => a + b.speech, 0);
    let used = 0;
    let acc = 0;
    bounds.forEach((b, i) => {
      acc += b.speech;
      const upto = i === bounds.length - 1 ? ws.length : Math.min(ws.length - (bounds.length - 1 - i), Math.max(used + 1, Math.round((ws.length * acc) / total)));
      out.push({ ...seg, startMs: b.startMs, endMs: b.endMs, text: ws.slice(used, upto).join(" ") });
      used = upto;
    });
  }
  return out;
};

/** Join neighbouring segments separated by short pauses into utterance-sized segments (bounded in duration and length). */
export const mergeNeighbours = (segsIn: RawSegment[], opts: { maxGapMs?: number; maxDurMs?: number; maxChars?: number } = {}): RawSegment[] => {
  const maxGap = opts.maxGapMs ?? 2500;
  const maxDur = opts.maxDurMs ?? 15000;
  const maxChars = opts.maxChars ?? 400;
  const out: RawSegment[] = [];
  for (const s of [...segsIn].sort((a, b) => a.startMs - b.startMs)) {
    const prev = out[out.length - 1];
    if (prev && s.startMs - prev.endMs < maxGap && s.endMs - prev.startMs <= maxDur && prev.text.length + s.text.length < maxChars) {
      prev.endMs = Math.max(prev.endMs, s.endMs);
      prev.text = `${prev.text} ${s.text}`;
      if (s.timing) prev.timing = s.timing;
    } else out.push({ ...s });
  }
  return out;
};

/** True when a window's raw segments show a loop (>= 3 identical in a row, or an internal repeat). */
export const hasLoop = (segs: RawSegment[]): boolean => {
  let run = 1;
  for (let i = 0; i < segs.length; i++) {
    if (internalRepeat(segs[i].text)) return true;
    run = i > 0 && normalizeQuote(segs[i].text) === normalizeQuote(segs[i - 1].text) ? run + 1 : 1;
    if (run >= 3) return true;
  }
  return false;
};

/**
 * Hallucination handling. Drops: known boilerplate; whole-text fillers ("thank you") that lie outside detected
 * speech. Low overlap with detected speech never drops real words: it only flags `timing: "uncertain"`.
 */
export const filterHallucinations = (
  segs: RawSegment[],
  core: Interval[],
  minOverlap = 0.3,
): { kept: RawSegment[]; dropped: DroppedSegment[]; uncertain: number } => {
  const bad = WHISPER_BOILERPLATE.map(normalizeQuote);
  const kept: RawSegment[] = [];
  const dropped: DroppedSegment[] = [];
  let uncertain = 0;
  for (const s of segs) {
    const norm = normalizeQuote(s.text);
    const dur = Math.max(1, s.endMs - s.startMs);
    const frac = core.reduce((acc, c) => acc + overlapMs(s, c), 0) / dur;
    if (bad.some((b) => norm.includes(b))) dropped.push({ ...s, reason: "known Whisper boilerplate" });
    else if (FILLER_HALLUCINATIONS.includes(norm) && frac < 0.5) dropped.push({ ...s, reason: `filler hallucination outside speech (${Math.round(frac * 100)}% overlap)` });
    else if (frac < minOverlap) {
      uncertain++;
      kept.push({ ...s, timing: "uncertain" });
    } else kept.push(s);
  }
  return { kept, dropped, uncertain };
};

// ---------------------------------------------------------------- scene scores / frame planning

export type ScoreSample = { atMs: number; score: number };

/** Parse `metadata=print:file=-` output (`pts_time:` line then `lavfi.scene_score=` line). */
export const parseSceneScores = (text: string): ScoreSample[] => {
  const out: ScoreSample[] = [];
  let at: number | undefined;
  for (const line of text.split(/\r?\n/)) {
    const t = /pts_time:([\d.]+)/.exec(line);
    if (t) at = Math.round(Number(t[1]) * 1000);
    const s = /lavfi\.scene_score=([\d.eE+-]+)/.exec(line);
    if (s && at !== undefined) {
      out.push({ atMs: at, score: Number(s[1]) });
      at = undefined;
    }
  }
  return out;
};

export const THUMB_W = 64;
export const THUMB_H = 48;
export const THUMB_BYTES = THUMB_W * THUMB_H;
export const SAMPLE_MS = 200;

/** Fraction of 8x8 blocks (of a 64x48 gray thumbnail) whose mean absolute pixel difference exceeds `blockDiff`. */
export const blockChangeFraction = (a: Uint8Array, b: Uint8Array, blockDiff: number): number => {
  if (a.length !== THUMB_BYTES || b.length !== THUMB_BYTES) return 1;
  let changed = 0;
  for (let by = 0; by < THUMB_H / 8; by++) {
    for (let bx = 0; bx < THUMB_W / 8; bx++) {
      let sum = 0;
      for (let y = 0; y < 8; y++) {
        const row = (by * 8 + y) * THUMB_W + bx * 8;
        for (let x = 0; x < 8; x++) sum += Math.abs(a[row + x] - b[row + x]);
      }
      if (sum / 64 > blockDiff) changed++;
    }
  }
  return changed / ((THUMB_W / 8) * (THUMB_H / 8));
};

/** Raw gray 64x48 frames at 5 fps (concatenated) -> per-sample change score (fraction of changed blocks) + thumbnails. */
export const thumbSeries = (raw: Uint8Array, blockDiff: number): { samples: ScoreSample[]; thumbs: Uint8Array[] } => {
  const n = Math.floor(raw.length / THUMB_BYTES);
  const thumbs = Array.from({ length: n }, (_, i) => raw.subarray(i * THUMB_BYTES, (i + 1) * THUMB_BYTES));
  const samples = thumbs.map((t, i) => ({ atMs: i * SAMPLE_MS, score: i === 0 ? 0 : blockChangeFraction(thumbs[i - 1], t, blockDiff) }));
  return { samples, thumbs };
};

export const cutsFromScores = (samples: ScoreSample[], threshold: number): number[] =>
  samples.filter((s) => s.atMs > 0 && s.score > threshold).map((s) => s.atMs);

export type FrameCandidate = {
  atMs: number;
  sceneIdx: number;
  kinds: Set<"scene" | "segment">;
  segIdx: Set<number>;
  score: number;
  why: string[];
  silent: boolean;
  /** Segment ranges this frame must stay within (+-1 s) so every segment cites a frame inside its own time span. */
  need: Interval[];
};
export type FramePlan = { cands: FrameCandidate[]; sceneCand: FrameCandidate[]; segCand: FrameCandidate[] };
export type PlanCfg = Pick<WalkthroughConfig, "settleMs" | "stableScore" | "stabilityWindowMs" | "frameDedupeMs" | "blockDiff" | "dedupeBlockFraction" | "maxFrames" | "maxSilentSceneFrames">;

const STABLE_RUN_MS = 400;

/** Candidates: a settle frame per scene, the most stable frame per segment; all snapped to stable samples. */
export const planFrames = (
  scenes: SceneSpan[],
  segmentsIn: RawSegment[],
  samples: ScoreSample[],
  cutRanges: Interval[],
  cfg: PlanCfg = config.walkthrough,
): FramePlan => {
  const segs = [...segmentsIn].sort((a, b) => a.startMs - b.startMs);
  const N = samples.length;
  const sceneIndexAt = (ms: number) => {
    const i = scenes.findIndex((s) => ms >= s.startMs && ms < s.endMs);
    return i >= 0 ? i : ms < scenes[0].startMs ? 0 : scenes.length - 1;
  };
  const lowerBound = (ms: number) => {
    let lo = 0;
    let hi = N;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (samples[mid].atMs < ms) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const inCut = (ms: number) => cutRanges.some((r) => ms >= r.startMs && ms < r.endMs);

  /** First sample after the cut where the score stays under stableScore for >= 400 ms; else the calmest sample. */
  const settleIdx = (startMs: number, endMs: number): number => {
    const i0 = lowerBound(startMs);
    const from = startMs <= 0 ? i0 : i0 + 1;
    let best = -1;
    for (let i = from; i < N && samples[i].atMs < endMs; i++) {
      if (best < 0 || samples[i].score < samples[best].score) best = i;
      if (samples[i].score >= cfg.stableScore) continue;
      let j = i;
      while (j + 1 < N && samples[j + 1].atMs < endMs && samples[j + 1].score < cfg.stableScore && samples[j].atMs - samples[i].atMs < STABLE_RUN_MS) j++;
      if (samples[j].atMs - samples[i].atMs >= STABLE_RUN_MS) return i;
    }
    return best;
  };

  /** Lowest-score sample within +-stabilityWindowMs inside the same scene (ties: nearest). */
  const snap = (atMs: number, sceneIdx: number, bounds?: Interval): { atMs: number; score: number } => {
    const sc = scenes[sceneIdx];
    let best: ScoreSample | undefined;
    for (let i = lowerBound(atMs - cfg.stabilityWindowMs); i < N && samples[i].atMs <= atMs + cfg.stabilityWindowMs; i++) {
      const s = samples[i];
      if (bounds && (s.atMs < bounds.startMs || s.atMs > bounds.endMs)) continue;
      if (s.atMs < sc.startMs || s.atMs >= sc.endMs || (sceneIdx > 0 && s.atMs === sc.startMs)) continue;
      if (!best || s.score < best.score || (s.score === best.score && Math.abs(s.atMs - atMs) < Math.abs(best.atMs - atMs))) best = s;
    }
    return best ? { atMs: best.atMs, score: best.score } : { atMs: Math.min(atMs, sc.endMs - 1), score: 0 };
  };

  const cands: FrameCandidate[] = [];
  const make = (atMs: number, sceneIdx: number, kind: "scene" | "segment", why: string, bounds?: Interval): FrameCandidate => {
    const s = snap(atMs, sceneIdx, bounds);
    const c: FrameCandidate = { atMs: s.atMs, sceneIdx, kinds: new Set([kind]), segIdx: new Set(), score: s.score, why: [why], silent: inCut(s.atMs), need: [] };
    cands.push(c);
    return c;
  };

  const sceneCand = scenes.map((sc, i) => {
    const idx = settleIdx(sc.startMs, sc.endMs);
    const at = idx >= 0 ? samples[idx].atMs : Math.min(sc.startMs + cfg.settleMs, Math.floor((sc.startMs + sc.endMs) / 2));
    return make(at, i, "scene", i === 0 ? "scene start, settled" : `settle after cut ${fmtTime(sc.startMs)}`);
  });

  const segCand = segs.map((seg, j) => {
    const id = `S${pad(j + 1, 3)}`;
    const mid = Math.floor((seg.startMs + seg.endMs) / 2);
    const si = sceneIndexAt(mid);
    const lo = Math.max(seg.startMs, scenes[si].startMs);
    const hi = Math.min(seg.endMs, scenes[si].endMs);
    const half = Math.max(1, (hi - lo) / 2);
    const m2 = Math.floor((lo + hi) / 2);
    let pick: number | undefined;
    let bestCost = Infinity;
    for (let i = lowerBound(lo); i < N && samples[i].atMs <= hi; i++) {
      const cost = samples[i].score + (0.005 * Math.abs(samples[i].atMs - m2)) / half;
      if (cost < bestCost) {
        bestCost = cost;
        pick = samples[i].atMs;
      }
    }
    const c = make(pick ?? mid, si, "segment", `${id} most-stable`, { startMs: seg.startMs, endMs: seg.endMs });
    c.segIdx.add(j);
    c.need.push({ startMs: seg.startMs, endMs: seg.endMs });
    scenes.forEach((sc, k) => {
      if (k > 0 && sc.startMs >= seg.startMs && sc.startMs <= seg.endMs) sceneCand[k].why.push(`${id} cut ${fmtTime(sc.startMs)}`);
    });
    return c;
  });

  return { cands, sceneCand, segCand };
};

/** Merge candidates of the same scene that are close in time or visually near-identical; the more stable one wins. */
export const dedupeCandidates = (
  plan: FramePlan,
  thumb: (c: FrameCandidate) => Uint8Array | undefined,
  cfg: Pick<PlanCfg, "frameDedupeMs" | "blockDiff" | "dedupeBlockFraction">,
): FramePlan => {
  const parent = new Map<FrameCandidate, FrameCandidate>();
  const find = (c: FrameCandidate): FrameCandidate => {
    let x = c;
    while (parent.has(x)) x = parent.get(x)!;
    return x;
  };
  const kept: FrameCandidate[] = [];
  for (const c of [...plan.cands].sort((a, b) => a.atMs - b.atMs)) {
    let merged = false;
    for (let ki = 0; ki < kept.length && !merged; ki++) {
      const k = kept[ki];
      if (k.sceneIdx !== c.sceneIdx) continue;
      const tc = thumb(c);
      const tk = thumb(k);
      const similar = tc && tk ? blockChangeFraction(tc, tk, cfg.blockDiff) < cfg.dedupeBlockFraction : Math.abs(k.atMs - c.atMs) <= cfg.frameDedupeMs;
      if (!similar) continue;
      // The survivor must still lie inside (+-1 s of) every segment span that either candidate served.
      const need = [...c.need, ...k.need];
      const fits = (x: FrameCandidate) => need.every((r) => x.atMs >= r.startMs - 1000 && x.atMs <= r.endMs + 1000);
      const order = c.score < k.score ? [c, k] : [k, c];
      const win = order.find(fits);
      if (!win) continue;
      const lose = win === c ? k : c;
      need.forEach((r) => !win.need.includes(r) && win.need.push(r));
      lose.kinds.forEach((x) => win.kinds.add(x));
      lose.segIdx.forEach((x) => win.segIdx.add(x));
      lose.why.forEach((w) => !win.why.includes(w) && win.why.push(w));
      win.silent = win.silent && lose.silent;
      parent.set(lose, win);
      kept[ki] = win;
      merged = true;
    }
    if (!merged) kept.push(c);
  }
  return { cands: kept, sceneCand: plan.sceneCand.map(find), segCand: plan.segCand.map(find) };
};

export type FrameSelection = {
  scenes: WalkthroughManifest["scenes"];
  segments: WalkthroughManifest["segments"];
  frames: WalkthroughManifest["frames"];
  warnings: string[];
};

/** Budget (segment frames first), chronological F### ids, references. */
export const selectFrames = (
  scenes: SceneSpan[],
  segmentsIn: RawSegment[],
  plan: FramePlan,
  cfg: Pick<PlanCfg, "maxFrames" | "maxSilentSceneFrames"> = config.walkthrough,
): FrameSelection => {
  const warnings: string[] = [];
  const segs = [...segmentsIn].sort((a, b) => a.startMs - b.startMs);
  let kept = new Set<FrameCandidate>(plan.cands);
  if (cfg.maxSilentSceneFrames === 0) {
    const next = new Set([...kept].filter((c) => !(c.silent && !c.segIdx.size)));
    if (next.size) kept = next;
  }
  if (kept.size > cfg.maxFrames) {
    const total = kept.size;
    const withSeg = [...kept].filter((c) => c.segIdx.size).sort((a, b) => a.atMs - b.atMs);
    const next = new Set<FrameCandidate>();
    if (withSeg.length > cfg.maxFrames) {
      const n = withSeg.length;
      for (let i = 0; i < cfg.maxFrames; i++) next.add(withSeg[cfg.maxFrames === 1 ? Math.floor((n - 1) / 2) : Math.round((i * (n - 1)) / (cfg.maxFrames - 1))]);
      warnings.push(`${n} segment frames exceed the cap of ${cfg.maxFrames}; kept ${next.size} evenly spaced segment frames and dropped all scene-only frames`);
    } else {
      withSeg.forEach((c) => next.add(c));
      const sceneOnly = [...kept]
        .filter((c) => !c.segIdx.size)
        .sort((a, b) => scenes[b.sceneIdx].endMs - scenes[b.sceneIdx].startMs - (scenes[a.sceneIdx].endMs - scenes[a.sceneIdx].startMs));
      for (const c of sceneOnly) if (next.size < cfg.maxFrames) next.add(c);
      warnings.push(`frame cap ${cfg.maxFrames} reached: dropped ${total - next.size} shorter-scene frame(s)`);
    }
    kept = next;
  }

  const nearest = (at: number, sceneIdx: number): FrameCandidate => {
    const all = [...kept];
    const inScene = all.filter((d) => d.sceneIdx === sceneIdx);
    const pool = inScene.length ? inScene : all;
    return pool.reduce((a, b) => (Math.abs(b.atMs - at) < Math.abs(a.atMs - at) ? b : a));
  };
  const resolve_ = (d: FrameCandidate) => (kept.has(d) ? d : nearest(d.atMs, d.sceneIdx));

  const ordered = [...kept].sort((a, b) => a.atMs - b.atMs || a.sceneIdx - b.sceneIdx);
  const idOf = new Map(ordered.map((d, i) => [d, `F${pad(i + 1, 3)}`]));
  const outScenes = scenes.map((s, i) => ({ id: `C${pad(i + 1, 2)}`, startMs: s.startMs, endMs: s.endMs, frameId: idOf.get(resolve_(plan.sceneCand[i]))! }));
  const outSegments = segs.map((seg, j) => {
    const own = plan.segCand[j];
    const refs = [own];
    scenes.forEach((sc, k) => {
      if (k !== own.sceneIdx && seg.startMs < sc.endMs && seg.endMs > sc.startMs && !refs.includes(plan.sceneCand[k])) refs.push(plan.sceneCand[k]);
    });
    const resolved = [...new Set(refs.map((d) => resolve_(d)))];
    // Every segment must cite a frame inside [start, end] (or within 1 s of it): add the most stable kept one if the merge moved it away.
    if (!resolved.some((d) => d.atMs >= seg.startMs - 1000 && d.atMs <= seg.endMs + 1000)) {
      const inRange = ordered.filter((d) => d.atMs >= seg.startMs && d.atMs <= seg.endMs).sort((a, b) => a.score - b.score)[0];
      const pick = inRange ?? nearest((seg.startMs + seg.endMs) / 2, own.sceneIdx);
      if (!resolved.includes(pick)) resolved.unshift(pick);
    }
    return {
      id: `S${pad(j + 1, 3)}`,
      startMs: seg.startMs,
      endMs: seg.endMs,
      text: seg.text,
      sceneId: outScenes[own.sceneIdx].id,
      frameIds: resolved.map((d) => idOf.get(d)!),
      ...(seg.timing ? { timing: seg.timing } : {}),
    };
  });
  const outFrames = ordered.map((d) => ({
    id: idOf.get(d)!,
    atMs: d.atMs,
    file: `frames/${idOf.get(d)}-${pad(d.atMs, 9)}.jpg`,
    kinds: (["scene", "segment"] as const).filter((k) => d.kinds.has(k)),
    sceneId: outScenes[d.sceneIdx].id,
    segmentIds: outSegments.filter((s) => s.frameIds.includes(idOf.get(d)!)).map((s) => s.id),
    score: Math.round(d.score * 10000) / 10000,
    why: d.why.join("; "),
  }));
  return { scenes: outScenes, segments: outSegments, frames: outFrames, warnings };
};

// ---------------------------------------------------------------- TIMELINE.md

const fmtMb = (bytes: number) => `${(bytes / 1048576).toFixed(1)} MB`;

export const renderTimeline = (m: WalkthroughManifest): string => {
  const fileOf = (id: string) => m.frames.find((f) => f.id === id)?.file ?? id;
  const dur = m.source.durationMs;
  const speechPct = m.speech ? Math.round((m.speech.coreIntervals.reduce((a, x) => a + x.endMs - x.startMs, 0) / Math.max(1, dur)) * 100) : undefined;
  const lines: string[] = [
    `# Walkthrough timeline — ${m.source.file}`,
    "",
    `Duration original ${fmtTime(dur)}${m.condensed ? ` → condensed ${fmtTime(m.condensed.durationMs)}` : ""}${speechPct !== undefined ? ` · speech ${speechPct}%` : ""} · language ${m.transcription.language} · ${m.scenes.length} scenes · ${m.segments.length} segments · ${m.frames.length} frames`,
  ];
  if (m.proxy) lines.push(`Proxy ${m.proxy.width}x${m.proxy.height}@${Math.round(m.proxy.fps)}fps ${fmtMb(m.proxy.bytes)} vs original ${fmtMb(m.source.bytes)}`);
  lines.push(
    `Engine: ${m.transcription.engine} ${m.transcription.model} (${m.transcription.remote ? `remote: ${m.transcription.disclosure ?? "audio sent to a third party"}` : "local"})${m.transcription.fallbackFrom ? ` · fell back from ${m.transcription.fallbackFrom}: ${m.transcription.fallbackReason}` : ""}`,
    `Transcription: ${m.transcription.status}${m.transcription.reason ? ` (${m.transcription.reason})` : ""}${m.droppedSegments?.length ? ` · ${m.droppedSegments.length} hallucinated segment(s) dropped` : ""}`,
    `sha256 ${m.source.sha256}`,
  );
  if (m.warnings.length) lines.push("", "Warnings:", ...m.warnings.map((w) => `- ${w}`));

  type Item = { at: number; order: number; text: string };
  const items: Item[] = [];
  for (const sc of m.scenes) items.push({ at: sc.startMs, order: 0, text: `\n## ${sc.id} · ${fmtTime(sc.startMs)}–${fmtTime(sc.endMs)} · ${fileOf(sc.frameId)}` });
  if (m.speech) {
    let at = 0;
    const gaps: Interval[] = [];
    for (const k of m.speech.keep) {
      if (k.fromMs > at) gaps.push({ startMs: at, endMs: k.fromMs });
      at = k.toMs;
    }
    if (at < dur) gaps.push({ startMs: at, endMs: dur });
    for (const g of gaps.filter((x) => x.endMs - x.startMs >= 1000)) {
      items.push({ at: g.startMs, order: 1, text: `- ⏭ ${fmtTime(g.startMs)}–${fmtTime(g.endMs)} silent (cut, ${((g.endMs - g.startMs) / 1000).toFixed(1)} s)` });
    }
  }
  for (const s of m.segments) items.push({ at: s.startMs, order: 2, text: `- ${s.id} [${fmtTime(s.startMs)}–${fmtTime(s.endMs)}] "${s.text}" → ${s.frameIds.join(", ")}` });
  for (const f of m.frames.filter((x) => x.kinds.includes("manual"))) items.push({ at: f.atMs, order: 3, text: `- ${f.id} (manual frame) ${fmtTime(f.atMs)} ${f.file}` });
  items.sort((a, b) => a.at - b.at || a.order - b.order);
  lines.push(...items.map((i) => i.text));
  if (!m.segments.length) lines.push("", "_(no speech)_");
  lines.push("", "## Frames", "");
  for (const f of [...m.frames].sort((a, b) => a.atMs - b.atMs)) lines.push(`- ${f.id} ${fmtTime(f.atMs)} ${f.sceneId}${f.why ? ` (${f.why})` : ""} ${f.file}`);
  return `${lines.join("\n")}\n`;
};

// ---------------------------------------------------------------- process runner

type Run = { code: number | null; stdout: string; stdoutBytes: Uint8Array; stderr: string; timedOut: boolean };

/** Child processes never see GROQ_API_KEY. */
const childEnv = (): Record<string, string> => {
  const { GROQ_API_KEY: _drop, ...rest } = process.env;
  return rest as Record<string, string>;
};

const run = async (argv: string[], timeoutMs: number, binary = false, signal?: AbortSignal): Promise<Run> => {
  try {
    const proc = Bun.spawn(argv, { stdout: "pipe", stderr: "pipe", stdin: "ignore", env: childEnv() });
    signal?.addEventListener("abort", () => proc.kill("SIGKILL"), { once: true });
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      proc.kill("SIGKILL");
    }, timeoutMs);
    const [buf, stderr, code] = await Promise.all([new Response(proc.stdout).arrayBuffer(), new Response(proc.stderr).text(), proc.exited]);
    clearTimeout(timer);
    const stdoutBytes = new Uint8Array(buf);
    return { code: timedOut ? null : code, stdout: binary ? "" : new TextDecoder().decode(stdoutBytes), stdoutBytes, stderr, timedOut };
  } catch (error) {
    return { code: null, stdout: "", stdoutBytes: new Uint8Array(), stderr: String((error as Error)?.message ?? error), timedOut: false };
  }
};

let x264Available: boolean | undefined;
const hasX264 = async () => (x264Available ??= (await run(["ffmpeg", "-hide_banner", "-encoders"], 30_000)).stdout.includes("libx264"));
const videoEncoder = (x264: boolean, crf: number, preset = "veryfast") =>
  x264 ? ["-c:v", "libx264", "-preset", preset, "-crf", String(crf), "-pix_fmt", "yuv420p"] : ["-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p"];

/** Downscaled, fps-capped analysis copy. Long edge <= proxyMaxEdge, even dimensions. */
const encodeProxy = async (video: string, out: string, opts: { sourceFps?: number; hasAudio: boolean; durationMs: number }) => {
  const cfg = config.walkthrough;
  const x264 = await hasX264();
  const E = cfg.proxyMaxEdge;
  let vf = `scale=w='if(gte(iw,ih),min(iw,${E}),-2)':h='if(gte(iw,ih),-2,min(ih,${E}))',scale=trunc(iw/2)*2:trunc(ih/2)*2`;
  if (opts.sourceFps !== undefined && opts.sourceFps > cfg.proxyMaxFps) vf += `,fps=${cfg.proxyMaxFps}`;
  const audio = opts.hasAudio ? ["-c:a", "aac", "-b:a", "64k", "-ac", "1"] : ["-an"];
  const r = await run(
    ["ffmpeg", "-y", "-hide_banner", "-i", video, "-vf", vf, ...videoEncoder(x264, cfg.proxyCrf), ...audio, "-movflags", "+faststart", out],
    120_000 + opts.durationMs * 2,
  );
  return { ok: r.code === 0 && existsSync(out), x264, error: r.timedOut ? "timeout" : r.stderr.slice(-200).trim() };
};

/** condensed.mp4: only the keep windows of the proxy (trim/atrim + concat filter keeps A/V in sync). */
const encodeCondensed = async (proxy: string, out: string, keep: KeepWindow[], keptMs: number) => {
  const x264 = await hasX264();
  const f = (ms: number) => (ms / 1000).toFixed(3);
  const parts = keep.map(
    (k, i) =>
      `[0:v]trim=start=${f(k.fromMs)}:end=${f(k.toMs)},setpts=PTS-STARTPTS[v${i}];[0:a]atrim=start=${f(k.fromMs)}:end=${f(k.toMs)},asetpts=PTS-STARTPTS[a${i}]`,
  );
  const graph = `${parts.join(";")};${keep.map((_, i) => `[v${i}][a${i}]`).join("")}concat=n=${keep.length}:v=1:a=1[v][a]`;
  const r = await run(
    ["ffmpeg", "-y", "-hide_banner", "-i", proxy, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", ...videoEncoder(x264, config.walkthrough.proxyCrf, "ultrafast"), "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", out],
    120_000 + keptMs * 3,
  );
  return r.code === 0 && existsSync(out) ? undefined : `condensed encode failed${r.timedOut ? " (timeout)" : ""}: ${r.stderr.slice(-200).trim()}`;
};

/** Grab one JPEG, trying each source in order (original first, proxy as fallback). Returns the index used, or -1. */
const grabFrame = async (videos: string[], atMs: number, durationMs: number, outPath: string, maxWidth: number): Promise<number> => {
  for (let v = 0; v < videos.length; v++) {
    // The last timestamps of a stream can lie past the final frame; retry slightly earlier.
    for (const back of [0, 250, 1000]) {
      const at = Math.max(0, Math.min(atMs, durationMs - 1) - back);
      const r = await run(
        ["ffmpeg", "-y", "-hide_banner", "-ss", (at / 1000).toFixed(3), "-i", videos[v], "-frames:v", "1", "-vf", `scale='min(${maxWidth},iw)':-2`, "-q:v", "3", outPath],
        60_000,
      );
      if (r.code === 0 && existsSync(outPath)) return v;
    }
  }
  return -1;
};

const pool = async <T>(items: T[], size: number, fn: (item: T) => Promise<void>) => {
  const queue = [...items];
  await Promise.all(Array.from({ length: Math.min(size, queue.length) }, async () => {
    for (let x = queue.shift(); x !== undefined; x = queue.shift()) await fn(x);
  }));
};

// ---------------------------------------------------------------- whisper resolution

export const resolveWhisper = (
  opts: { model?: string } = {},
  cfg: Pick<WalkthroughConfig, "whisperModel"> = config.walkthrough,
): { bin?: string; model?: string; reasons: string[] } => {
  const reasons: string[] = [];
  const bin = process.env.WHISPER_CLI || Bun.which("whisper-cli") || (existsSync("/usr/bin/whisper-cli") ? "/usr/bin/whisper-cli" : undefined);
  if (!bin) reasons.push("whisper-cli not found (set WHISPER_CLI or install whisper.cpp)");
  const dataHome = process.env.XDG_DATA_HOME || join(homedir(), ".local", "share");
  const explicit = opts.model || process.env.WHISPER_MODEL;
  const candidates = explicit ? [explicit] : [`/usr/share/whisper/${cfg.whisperModel}`, join(dataHome, "whisper", cfg.whisperModel)];
  const model = candidates.find((p) => existsSync(p));
  if (!model) reasons.push(`whisper model not found (looked in ${candidates.join(", ")})`);
  return { bin, model, reasons };
};

// ---------------------------------------------------------------- transcribers

/** Bump on behaviour changes: it is part of the manifest toolchain and therefore of contentKey. */
export const EXTRACTOR_VERSION = 5;

export type TranscribeWindow = { id: string; audioPath: string; offsetMs: number; durationMs: number };
export type TranscribedSegment = { startMs: number; endMs: number; text: string; noSpeechProb?: number; compressionRatio?: number; avgLogprob?: number };
export type TranscribeOptions = { language: string; prompt?: string; signal?: AbortSignal };
/** Segment times are ORIGINAL video time (window offset applied, clamped to the window). */
export type TranscribeResult = {
  ok: boolean;
  reasons: string[];
  language: string;
  segments: TranscribedSegment[];
  warnings?: string[];
  engine?: "whisper.cpp" | "groq";
  model?: string;
  remote?: boolean;
  fallbackFrom?: "groq";
  fallbackReason?: string;
  /** Local engine only: model file (for the toolchain hash) and thread count. */
  modelPath?: string;
  threads?: number;
};
export type Transcriber = {
  engine: "whisper.cpp" | "groq";
  model: string;
  remote: boolean;
  transcribe: (windows: TranscribeWindow[], opts: TranscribeOptions) => Promise<TranscribeResult>;
};
export type EngineChoice = "local" | "groq" | "auto";

const LANGUAGE_CODES: Record<string, string> = Object.fromEntries(
  `afrikaans af,arabic ar,armenian hy,azerbaijani az,belarusian be,bosnian bs,bulgarian bg,catalan ca,chinese zh,croatian hr,czech cs,danish da,dutch nl,english en,estonian et,finnish fi,french fr,galician gl,german de,greek el,hebrew he,hindi hi,hungarian hu,icelandic is,indonesian id,italian it,japanese ja,kannada kn,kazakh kk,korean ko,latvian lv,lithuanian lt,macedonian mk,malay ms,marathi mr,maori mi,nepali ne,norwegian no,persian fa,polish pl,portuguese pt,romanian ro,russian ru,serbian sr,slovak sk,slovenian sl,spanish es,swahili sw,swedish sv,tagalog tl,tamil ta,thai th,turkish tr,ukrainian uk,urdu ur,vietnamese vi,welsh cy`
    .split(",")
    .map((p) => p.split(" ")),
);

/** Whisper APIs may answer with a language name ("french"); normalize to ISO-639-1 ("fr"). */
export const normalizeLanguage = (raw: unknown, fallback = "unknown"): string => {
  if (typeof raw !== "string" || !raw.trim()) return fallback;
  const v = raw.trim().toLowerCase();
  if (/^[a-z]{2}(-[a-z]+)?$/.test(v)) return v;
  return LANGUAGE_CODES[v] ?? fallback;
};

/** Quality gates for engines that report per-segment statistics. */
export const filterByQuality = (segs: TranscribedSegment[]): { kept: RawSegment[]; dropped: DroppedSegment[] } => {
  const kept: RawSegment[] = [];
  const dropped: DroppedSegment[] = [];
  for (const s of segs) {
    const base = { startMs: s.startMs, endMs: s.endMs, text: s.text };
    if (s.compressionRatio !== undefined && s.compressionRatio > 2.4) dropped.push({ ...base, reason: "repetition loop (compression ratio)" });
    else if (s.noSpeechProb !== undefined && s.avgLogprob !== undefined && s.noSpeechProb > 0.6 && s.avgLogprob < -1) dropped.push({ ...base, reason: "no speech (no_speech_prob > 0.6 and avg_logprob < -1)" });
    else kept.push(base);
  }
  return { kept, dropped };
};

export const MAX_WINDOW_MS = 600_000;

/** Split keep windows longer than maxMs at the middle of the longest speech pause near each target (hard cut when none). */
export const planWindows = (keep: { fromMs: number; toMs: number }[], core: Interval[], maxMs = MAX_WINDOW_MS): { fromMs: number; toMs: number }[] => {
  const out: { fromMs: number; toMs: number }[] = [];
  for (const k of keep) {
    const len = k.toMs - k.fromMs;
    if (len <= maxMs) {
      out.push({ fromMs: k.fromMs, toMs: k.toMs });
      continue;
    }
    const parts = Math.ceil(len / (maxMs * 0.8));
    const step = len / parts;
    const tol = (maxMs - step) / 2; // keeps every part <= maxMs even when cuts shift to a pause
    const cuts: number[] = [];
    const inside = core.filter((c) => c.endMs > k.fromMs && c.startMs < k.toMs);
    for (let i = 1; i < parts; i++) {
      const target = k.fromMs + step * i;
      let best: { mid: number; gap: number } | undefined;
      for (let j = 1; j < inside.length; j++) {
        const gap = inside[j].startMs - inside[j - 1].endMs;
        const mid = (inside[j].startMs + inside[j - 1].endMs) / 2;
        if (gap > 0 && Math.abs(mid - target) <= tol && (!best || gap > best.gap)) best = { mid, gap };
      }
      cuts.push(Math.round(best?.mid ?? target));
    }
    const bounds = [k.fromMs, ...cuts.sort((a, b) => a - b), k.toMs];
    for (let i = 0; i < bounds.length - 1; i++) if (bounds[i + 1] > bounds[i]) out.push({ fromMs: bounds[i], toMs: bounds[i + 1] });
  }
  return out;
};

const hardWindow = (w: TranscribeWindow) => ({ fromMs: w.offsetMs, toMs: w.offsetMs + w.durationMs });

/** whisper.cpp, one process for all windows (one model load); -nf = greedy decoding (reproducible); loops retried with --max-context 0. */
export const localTranscriber = (whisper: { bin: string; model: string }, o: { threads?: number } = {}): Transcriber => ({
  engine: "whisper.cpp",
  model: basename(whisper.model),
  remote: false,
  transcribe: async (windows, opts) => {
    const threads = o.threads ?? Math.max(1, Math.min(8, availableParallelism()));
    const totalMs = windows.reduce((a, w) => a + w.durationMs, 0);
    const timeoutMs = Math.min(config.walkthrough.transcribeTimeoutSeconds * 1000, Math.max(300_000, totalMs * 3));
    const base = [whisper.bin, "-m", whisper.model, "-l", opts.language, "-oj", "-np", "-t", String(threads), "-sns", "-nf", "-ml", "60", "-sow"];
    if (opts.prompt) base.push("--prompt", opts.prompt);
    const batch = (subset: TranscribeWindow[], extra: string[]) => run([...base, ...extra, ...subset.flatMap((w) => ["-f", w.audioPath])], timeoutMs, false, opts.signal);
    const read = (w: TranscribeWindow) => Bun.file(`${w.audioPath}.json`).text().then(parseWhisperJson, () => undefined);
    const fail = (r: Run): TranscribeResult => ({
      ok: false,
      reasons: [`whisper-cli ${r.timedOut ? "timed out" : `exited ${r.code}`}: ${r.stderr.slice(-200).trim()}`],
      language: opts.language,
      segments: [],
    });
    const first = await batch(windows, []);
    let parsed = await Promise.all(windows.map(read));
    if (first.code !== 0 || parsed.every((x) => !x)) return fail(first);
    const warnings: string[] = [];
    const loopy = windows.filter((_, i) => parsed[i] && hasLoop(parsed[i]!.segments));
    if (loopy.length) {
      await batch(loopy, ["-mc", "0"]);
      parsed = await Promise.all(windows.map(read));
      warnings.push(`${loopy.length} window(s) showed a repetition loop and were re-transcribed with --max-context 0`);
    }
    const missing = parsed.filter((x) => !x).length;
    if (missing) warnings.push(`${missing} window(s) produced no transcript`);
    const segments = windows.flatMap((w, i) => (parsed[i]?.segments ?? []).map((s) => offsetSegment(s, hardWindow(w))));
    return {
      ok: true,
      reasons: [],
      language: parsed.find((x) => x?.language)?.language ?? opts.language,
      segments,
      warnings,
      modelPath: whisper.model,
      threads,
    };
  },
});

const GROQ_ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions";
const GROQ_MAX_FILE_BYTES = 24 * 1024 * 1024;
const GROQ_PROMPT_CHARS = 800;

/** True when a Groq key is configured. The key itself is only ever read inside the Groq transcriber. */
export const groqAvailable = (): boolean => Boolean(process.env.GROQ_API_KEY);

/** `apiKey` (explicit, e.g. from coordinator config) takes precedence; otherwise GROQ_API_KEY from the environment. */
export const groqTranscriber = (o: { model?: string; endpoint?: string; backoffMs?: number; apiKey?: string } = {}): Transcriber => {
  const model = o.model ?? config.walkthrough.groqModel;
  return {
    engine: "groq",
    model,
    remote: true,
    transcribe: async (windows, opts) => {
      const key = o.apiKey ?? process.env.GROQ_API_KEY;
      const redact = (s: string) => (key ? s.split(key).join("[redacted]") : s);
      const fail = (reason: string): TranscribeResult => ({ ok: false, reasons: [redact(reason)], language: opts.language, segments: [] });
      if (!key) return fail("GROQ_API_KEY is not set");
      const endpoint = o.endpoint ?? GROQ_ENDPOINT;
      const backoff = o.backoffMs ?? 1000;
      const results = new Map<string, { language?: string; segments: TranscribedSegment[] }>();
      let failure: string | undefined;

      const send = async (w: TranscribeWindow, lang: string): Promise<void> => {
        const bytes = new Uint8Array(await Bun.file(w.audioPath).arrayBuffer());
        if (bytes.length > GROQ_MAX_FILE_BYTES) return void (failure ??= `window ${w.id} is ${bytes.length} bytes (> ${GROQ_MAX_FILE_BYTES})`);
        for (let attempt = 0; attempt <= 3; attempt++) {
          const fd = new FormData();
          fd.set("file", new File([bytes], `${w.id}.flac`, { type: "audio/flac" }));
          fd.set("model", model);
          fd.set("response_format", "verbose_json");
          fd.append("timestamp_granularities[]", "segment");
          fd.set("temperature", "0");
          if (lang && lang !== "auto") fd.set("language", lang);
          if (opts.prompt) fd.set("prompt", opts.prompt.slice(0, GROQ_PROMPT_CHARS));
          const signals = [AbortSignal.timeout(120_000), ...(opts.signal ? [opts.signal] : [])];
          let res: Response | undefined;
          let netError: string | undefined;
          try {
            res = await fetch(endpoint, { method: "POST", headers: { Authorization: `Bearer ${key}` }, body: fd, signal: AbortSignal.any(signals) });
          } catch (error) {
            netError = redact(String((error as Error)?.message ?? error));
            if (opts.signal?.aborted) return void (failure ??= "aborted");
          }
          if (res?.ok) {
            const json = (await res.json().catch(() => undefined)) as any;
            if (!json || !Array.isArray(json.segments)) return void (failure ??= `window ${w.id}: unexpected response shape`);
            const win = hardWindow(w);
            const segments = json.segments
              .map((s: any) => {
                const seg = offsetSegment({ startMs: Math.round(Number(s.start) * 1000), endMs: Math.round(Number(s.end) * 1000), text: String(s.text ?? "").trim() }, win);
                return {
                  ...seg,
                  ...(Number.isFinite(s.no_speech_prob) ? { noSpeechProb: Number(s.no_speech_prob) } : {}),
                  ...(Number.isFinite(s.compression_ratio) ? { compressionRatio: Number(s.compression_ratio) } : {}),
                  ...(Number.isFinite(s.avg_logprob) ? { avgLogprob: Number(s.avg_logprob) } : {}),
                };
              })
              .filter((s: TranscribedSegment) => s.text);
            results.set(w.id, { language: typeof json.language === "string" ? json.language : undefined, segments });
            return;
          }
          const retryable = !res || res.status === 429 || res.status >= 500;
          if (!retryable || attempt === 3) {
            const body = res ? redact((await res.text().catch(() => "")).slice(0, 200)) : "";
            return void (failure ??= res ? `groq HTTP ${res.status}${body ? `: ${body}` : ""}` : `groq request failed: ${netError}`);
          }
          const ra = Number(res?.headers.get("retry-after"));
          await Bun.sleep(Number.isFinite(ra) && ra > 0 ? Math.min(ra * 1000, 60_000) : backoff * 2 ** attempt);
        }
      };
      // Language "auto": detect on the longest window only, then pin it for the rest (per-window detection flips on short clips).
      let lang = opts.language;
      let rest = windows;
      if ((!lang || lang === "auto") && windows.length > 1) {
        const longest = windows.reduce((a, b) => (b.durationMs > a.durationMs ? b : a));
        await send(longest, "auto");
        const detected = normalizeLanguage(results.get(longest.id)?.language, "");
        if (detected) lang = detected;
        rest = windows.filter((w) => w !== longest);
      }
      await pool(rest, 3, (w) => send(w, lang));
      if (failure) return fail(failure);
      const ordered = windows.map((w) => results.get(w.id));
      const finalLang = normalizeLanguage(ordered.find((r) => r?.language)?.language, opts.language === "auto" ? "unknown" : opts.language);
      return { ok: true, reasons: [], language: finalLang, segments: ordered.flatMap((r) => r?.segments ?? []) };
    },
  };
};

const parseEngine = (v: string | undefined): EngineChoice | undefined => (v === "local" || v === "groq" || v === "auto" ? v : undefined);

/** Precedence: opts.transcriber > opts.engine > env WALKTHROUGH_TRANSCRIBE > auto. groq is always followed by local as a fallback. */
export const buildTranscriberChain = (opts: { transcriber?: Transcriber; engine?: EngineChoice; model?: string; threads?: number }): { chain: Transcriber[]; reasons: string[] } => {
  if (opts.transcriber) return { chain: [opts.transcriber], reasons: [] };
  const choice = opts.engine ?? parseEngine(process.env.WALKTHROUGH_TRANSCRIBE) ?? "auto";
  const chain: Transcriber[] = [];
  const reasons: string[] = [];
  if (choice === "groq" || (choice === "auto" && groqAvailable())) {
    if (groqAvailable()) chain.push(groqTranscriber());
    else reasons.push("GROQ_API_KEY is not set");
  }
  const w = resolveWhisper({ model: opts.model });
  if (w.bin && w.model) chain.push(localTranscriber({ bin: w.bin, model: w.model }, { threads: opts.threads }));
  else reasons.push(...w.reasons);
  return { chain, reasons };
};

/** Run the chain; a failed first engine falls back to the next one, recording why. Never throws. */
export const transcribeWithFallback = async (chain: Transcriber[], windows: TranscribeWindow[], opts: TranscribeOptions): Promise<TranscribeResult> => {
  const failures: string[] = [];
  const warnings: string[] = [];
  for (let i = 0; i < chain.length; i++) {
    const t = chain[i];
    let r: TranscribeResult;
    try {
      r = await t.transcribe(windows, opts);
    } catch (error) {
      r = { ok: false, reasons: [String((error as Error)?.message ?? error)], language: opts.language, segments: [] };
    }
    if (r.ok) {
      const fell = failures.length > 0 && chain[0].engine === "groq";
      if (fell) warnings.push(`groq transcription failed (${failures[0]}); fell back to ${t.engine}`);
      return {
        ...r,
        warnings: [...warnings, ...(r.warnings ?? [])],
        engine: t.engine,
        model: t.model,
        remote: t.remote,
        ...(fell ? { fallbackFrom: "groq" as const, fallbackReason: failures[0] } : {}),
      };
    }
    failures.push(`${t.engine}: ${r.reasons.join("; ")}`);
  }
  const last = chain[chain.length - 1];
  return { ok: false, reasons: failures.length ? failures : ["no transcription engine available"], language: opts.language, segments: [], engine: last?.engine, model: last?.model, remote: last?.remote };
};

// ---------------------------------------------------------------- toolchain, content key, caches

export const canonicalJson = (v: unknown): string => {
  const sort = (x: unknown): unknown =>
    Array.isArray(x) ? x.map(sort) : x && typeof x === "object" ? Object.fromEntries(Object.entries(x as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([k, val]) => [k, sort(val)])) : x;
  return JSON.stringify(sort(v));
};
const sha256Hex = (s: string | Uint8Array) => createHash("sha256").update(s).digest("hex");

export const cacheRoot = (): string => join(process.env.XDG_CACHE_HOME || join(homedir(), ".cache"), "video-feedback");

let ffmpegVersionCache: string | undefined;
const ffmpegVersion = async () => (ffmpegVersionCache ??= (await run(["ffmpeg", "-version"], 15_000)).stdout.split("\n")[0].trim());

/** sha256 of a (large) model file, cached by path + size + mtime so it is not re-hashed on every run. */
export const modelSha256 = async (path: string): Promise<string | undefined> => {
  try {
    const st = statSync(path);
    const file = join(cacheRoot(), "model-hashes.json");
    let db: Record<string, { size: number; mtimeMs: number; sha256: string }> = {};
    try {
      db = JSON.parse(await Bun.file(file).text());
    } catch {
      /* first run */
    }
    const hit = db[path];
    if (hit && hit.size === st.size && hit.mtimeMs === st.mtimeMs) return hit.sha256;
    const sha256 = await hashFile(path);
    db[path] = { size: st.size, mtimeMs: st.mtimeMs, sha256 };
    await mkdir(dirname(file), { recursive: true });
    await writeFile(file, JSON.stringify(db, null, 1), { mode: 0o600 });
    return sha256;
  } catch {
    return undefined;
  }
};

export const buildToolchain = async (tr: { engine?: string; model?: string; modelPath?: string; threads?: number } | undefined): Promise<NonNullable<WalkthroughManifest["toolchain"]>> => {
  const bin = process.env.WHISPER_CLI || Bun.which("whisper-cli");
  const local = tr?.engine === "whisper.cpp";
  const v = local && bin ? await run([bin, "--version"], 15_000) : undefined;
  return {
    ffmpeg: await ffmpegVersion(),
    ...(v ? { whisperCpp: `${v.stdout}${v.stderr}`.split("\n").map((l) => l.trim()).find(Boolean) ?? "unknown" } : {}),
    ...(local && tr?.modelPath ? { modelSha256: await modelSha256(tr.modelPath) } : {}),
    ...(tr?.engine === "groq" ? { groqModel: tr.model } : {}),
    ...(local && tr?.threads ? { whisperThreads: tr.threads } : {}),
    configSha256: sha256Hex(canonicalJson(config.walkthrough)),
    extractorVersion: EXTRACTOR_VERSION,
  };
};

/** Deterministic identity of an extraction: same content key = same transcript, scenes, frames (by pixels) and toolchain. */
export const computeContentKey = async (m: WalkthroughManifest, bundleDir: string): Promise<string> => {
  const frames = await Promise.all(
    m.frames.map(async (f) => ({
      id: f.id,
      atMs: f.atMs,
      kinds: f.kinds,
      sceneId: f.sceneId,
      segmentIds: f.segmentIds,
      sha256: existsSync(join(bundleDir, f.file)) ? await hashFile(join(bundleDir, f.file)) : "",
    })),
  );
  return sha256Hex(
    canonicalJson({
      source: m.source.sha256,
      transcription: { engine: m.transcription.engine, model: m.transcription.model, language: m.transcription.language },
      segments: m.segments.map((s) => ({ id: s.id, startMs: s.startMs, endMs: s.endMs, text: s.text, sceneId: s.sceneId, frameIds: s.frameIds, timing: s.timing ?? null })),
      scenes: m.scenes,
      frames,
      keep: m.speech?.keep ?? [],
      toolchain: m.toolchain ?? null,
    }),
  );
};

// ---------------------------------------------------------------- extraction

export const defaultBundleDir = (videoPath: string): string =>
  join(dirname(resolve(videoPath)), `${basename(videoPath, extname(videoPath))}.walkthrough`);

type Ctx = {
  warnings: string[];
  timings: Record<string, number>;
  timed: <T>(name: string, fn: () => Promise<T>) => Promise<T>;
  stage: (name: WalkthroughStage, detail?: string) => void;
};

export type WindowInfo = { id: string; file: string; offsetMs: number; durationMs: number };

export const extractWalkthrough = async (videoPath: string, opts: ExtractOptions = {}): Promise<ExtractResult> => {
  const cfg = config.walkthrough;
  const bundleDir = resolve(opts.outDir ?? defaultBundleDir(videoPath));
  const fail = (...reasons: string[]): ExtractResult => ({ ok: false, reasons, warnings: [], bundleDir });
  const timings: Record<string, number> = {};
  const timed = async <T>(name: string, fn: () => Promise<T>): Promise<T> => {
    const t = Date.now();
    try {
      return await fn();
    } finally {
      timings[name] = (timings[name] ?? 0) + (Date.now() - t);
    }
  };
  const tStart = Date.now();
  const stage = (name: WalkthroughStage, detail?: string) => {
    try { opts.onStage?.(name, detail); } catch { /* progress observers must not break extraction */ }
  };
  const warnings: string[] = [];
  const phase = opts.phase;
  try {
    if (!existsSync(videoPath)) return fail(`video not found: ${videoPath}`);
    stage("probe");
    const probe = await timed("probe", () => probeMedia(videoPath));
    if (!probe.hasVideo) return fail("no video stream");
    if (!probe.durationSeconds || probe.durationSeconds <= 0) return fail("duration unreadable or zero");
    const capReasons: string[] = [];
    if (probe.durationSeconds > cfg.maxVideoSeconds) capReasons.push(`duration ${probe.durationSeconds.toFixed(1)}s exceeds ${cfg.maxVideoSeconds}s cap`);
    if (probe.bytes > cfg.maxBytes) capReasons.push(`size ${probe.bytes} exceeds ${cfg.maxBytes} byte cap`);
    if (capReasons.length) return fail(...capReasons);
    const durationMs = Math.round(probe.durationSeconds * 1000);

    const proxyPath = join(bundleDir, "proxy.mp4");
    const wavPath = join(bundleDir, "audio.wav");
    const condensedPath = join(bundleDir, "condensed.mp4");
    const windowsDir = join(bundleDir, "windows");

    // ------------------------------------------------------------ resolve the transcription chain (not in the "finish" phase)
    const { chain, reasons: chainReasons } =
      phase === "audio" || phase === "finish" ? { chain: [] as Transcriber[], reasons: [] as string[] } : buildTranscriberChain({ transcriber: opts.transcriber, engine: opts.engine, model: opts.model, threads: opts.threads });
    if (!phase && probe.hasAudio && !chain.length) return fail(...chainReasons);

    let partial: WalkthroughManifest;
    let windows: WindowInfo[] = [];
    let sha256: string;
    let keepInfo: { keep: KeepWindow[]; cutMs: number };
    let map: { thresholdDb: number; floorDb: number; speechDb: number; speech: Interval[]; core: Interval[] } | undefined;
    let proxyP: ReturnType<typeof startProxy> | undefined;

    const startProxy = () => ({
      hashP: timed("hash", () => hashFile(videoPath)),
      proxy: timed("proxy", () => encodeProxy(videoPath, proxyPath, { sourceFps: probe.fps, hasAudio: probe.hasAudio, durationMs })),
    });

    if (phase === "finish") {
      // ---------------------------------------------------------- resume from the audio-phase bundle
      const mp = join(bundleDir, "manifest.json");
      if (!existsSync(mp)) return fail(`finish phase needs the audio-phase bundle (manifest.json missing in ${bundleDir})`);
      partial = (await Bun.file(mp).json()) as WalkthroughManifest;
      if (partial.phase !== "audio") return fail("manifest.json is not an audio-phase bundle");
      windows = existsSync(join(bundleDir, "windows.json")) ? ((await Bun.file(join(bundleDir, "windows.json")).json()) as WindowInfo[]) : [];
      proxyP = (stage("proxy", `${durationMs}ms`), startProxy());
      sha256 = await proxyP.hashP;
      if (sha256 !== partial.source.sha256) return fail("video sha256 does not match the audio-phase manifest; refusing to finish");
      keepInfo = { keep: partial.speech?.keep ?? [], cutMs: partial.speech?.cutMs ?? 0 };
      map = partial.speech ? { ...partial.speech, speech: partial.speech.intervals, core: partial.speech.coreIntervals } : undefined;
      warnings.push(...partial.warnings);
      Object.assign(timings, partial.timingsMs ?? {});
    } else {
      // ---------------------------------------------------------- audio half
      await mkdir(join(bundleDir, "frames"), { recursive: true });
      for (const stale of await readdir(join(bundleDir, "frames"))) await rm(join(bundleDir, "frames", stale), { force: true });
      for (const f of [proxyPath, condensedPath, join(bundleDir, "speech.wav"), join(bundleDir, "transcript.json"), join(bundleDir, "windows.json")]) await rm(f, { force: true });
      await rm(join(bundleDir, "transcript"), { recursive: true, force: true });
      await rm(windowsDir, { recursive: true, force: true });

      // Whisper needs only the WAV; in a one-shot run the proxy encode overlaps transcription.
      stage("proxy", `${durationMs}ms`);
      if (!phase) proxyP = startProxy();
      const hashP = proxyP?.hashP ?? timed("hash", () => hashFile(videoPath));
      const wavRes = await timed("audio", async () =>
        probe.hasAudio
          ? run(["ffmpeg", "-y", "-hide_banner", "-i", videoPath, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wavPath], 60_000 + durationMs)
          : undefined,
      );
      let status: WalkthroughManifest["transcription"]["status"] = "no_audio";
      let reason: string | undefined = "source has no audio stream";
      keepInfo = { keep: [], cutMs: 0 };
      if (probe.hasAudio) {
        stage("speech");
        if (!wavRes || wavRes.code !== 0) {
          status = "failed";
          reason = `audio extraction failed${wavRes?.timedOut ? " (timeout)" : ""}: ${wavRes?.stderr.slice(-200).trim()}`;
        } else {
          const sp = await timed("speechMap", async () => {
            const parsed = parseWav(new Uint8Array(await Bun.file(wavPath).arrayBuffer()));
            if (!parsed) return undefined;
            const m = speechMap(parsed.samples, parsed.rate, cfg);
            return { m, k: buildKeepMap(m.speech, durationMs, cfg.condenseMinGapMs) };
          });
          if (!sp) {
            status = "failed";
            reason = "audio.wav could not be parsed";
          } else {
            map = sp.m;
            keepInfo = sp.k;
            if (!sp.m.speech.length) {
              status = "silent";
              reason = "no speech detected in the audio track";
            } else {
              status = "ok"; // refined after transcription
              reason = undefined;
            }
          }
        }
        if (status === "failed") warnings.push(`transcription failed: ${reason}`);
      }
      // One FLAC per transcription window (keep windows, split when very long).
      if (status === "ok") {
        await mkdir(windowsDir, { recursive: true });
        const plan = planWindows(keepInfo.keep, map!.core);
        windows = plan.map((w, i) => ({ id: `w${pad(i + 1, plan.length > 99 ? 3 : 2)}`, file: `windows/w${pad(i + 1, plan.length > 99 ? 3 : 2)}.flac`, offsetMs: w.fromMs, durationMs: w.toMs - w.fromMs }));
        const failedWin: string[] = [];
        await pool(windows, 4, async (w) => {
          const r = await run(["ffmpeg", "-y", "-hide_banner", "-i", wavPath, "-ss", (w.offsetMs / 1000).toFixed(3), "-t", (w.durationMs / 1000).toFixed(3), "-ac", "1", "-ar", "16000", "-c:a", "flac", join(bundleDir, w.file)], 120_000);
          if (r.code !== 0 || !existsSync(join(bundleDir, w.file))) failedWin.push(w.id);
        });
        if (failedWin.length) {
          status = "failed";
          reason = `window audio encode failed for ${failedWin.join(", ")}`;
          warnings.push(`transcription failed: ${reason}`);
          windows = [];
        } else await writeFile(join(bundleDir, "windows.json"), `${JSON.stringify(windows, null, 2)}\n`);
      }
      sha256 = await hashP;
      partial = {
        schemaVersion: 1,
        createdAt: new Date().toISOString(),
        source: { file: basename(videoPath), path: resolve(videoPath), sha256, bytes: probe.bytes, durationMs, width: probe.width ?? 0, height: probe.height ?? 0, videoCodec: probe.videoCodec ?? "unknown", hasAudio: probe.hasAudio },
        transcription: { engine: "whisper.cpp", model: cfg.whisperModel, language: (opts.language || cfg.whisperLanguage) === "auto" ? "unknown" : opts.language || cfg.whisperLanguage, status, ...(reason ? { reason } : {}) },
        ...(map
          ? {
              speech: {
                thresholdDb: Math.round(map.thresholdDb * 10) / 10,
                floorDb: Math.round(map.floorDb * 10) / 10,
                speechDb: Math.round(map.speechDb * 10) / 10,
                intervals: map.speech,
                coreIntervals: map.core,
                keep: keepInfo.keep,
                cutMs: keepInfo.cutMs,
              },
            }
          : {}),
        segments: [],
        scenes: [],
        frames: [],
        phase: "audio",
        timingsMs: timings,
        warnings,
      };
      if (phase === "audio") {
        timings.total = Date.now() - tStart;
        await writeFile(join(bundleDir, "manifest.json"), `${JSON.stringify(partial, null, 2)}\n`);
        return { ok: true, reasons: [], warnings, bundleDir, manifest: partial, windows };
      }
    }

    // ------------------------------------------------------------ transcription (one-shot) or the supplied transcript (finish phase)
    const tWindows: TranscribeWindow[] = windows.map((w) => ({ id: w.id, audioPath: join(bundleDir, w.file), offsetMs: w.offsetMs, durationMs: w.durationMs }));
    const transcribeP: Promise<TranscribeResult | undefined> =
      partial.transcription.status !== "ok"
        ? Promise.resolve(undefined)
        : phase === "finish"
          ? Promise.resolve(opts.transcript)
          : (() => {
              stage("transcribe", `${keepInfo.keep.reduce((a, k) => a + k.toMs - k.fromMs, 0)}ms of speech`);
              return timed("whisper", () => transcribeWithFallback(chain, tWindows, { language: opts.language || cfg.whisperLanguage, prompt: opts.prompt }));
            })();

    // ------------------------------------------------------------ finish half
    const px = proxyP ?? (stage("proxy", `${durationMs}ms`), startProxy());
    const proxyRes = await px.proxy;
    let analysis = videoPath;
    let proxyInfo: WalkthroughManifest["proxy"];
    if (proxyRes.ok) {
      analysis = proxyPath;
      const pp = await probeMedia(proxyPath);
      proxyInfo = { file: "proxy.mp4", width: pp.width ?? 0, height: pp.height ?? 0, fps: pp.fps ?? 0, bytes: pp.bytes };
      if (!proxyRes.x264) warnings.push("libx264 unavailable: proxy/condensed encoded with mpeg4 -q:v 4");
    } else {
      await rm(proxyPath, { force: true });
      warnings.push(`proxy encode failed (${proxyRes.error}); analysis reads the original`);
    }

    let samples: ScoreSample[] = [];
    let thumbs: Uint8Array[] = [];
    const score = async () => {
      // One pass over the proxy: 64x48 gray thumbnails at 5 fps. Change score = fraction of 8x8 blocks that changed.
      const r = await run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-i", analysis, "-an", "-vf", `fps=5,scale=${THUMB_W}:${THUMB_H}:flags=area,format=gray`, "-f", "rawvideo", "-"],
        Math.max(120_000, durationMs * 2),
        true,
      );
      if (r.code !== 0) return void warnings.push(`change detection failed${r.timedOut ? " (timeout)" : ""}; using a single scene`);
      const series = thumbSeries(r.stdoutBytes, cfg.blockDiff);
      samples = series.samples;
      thumbs = series.thumbs;
    };
    const [tr] = await Promise.all([transcribeP, timed("score", score)]);

    // Transcript -> segments.
    let status = partial.transcription.status;
    let reason = partial.transcription.reason;
    let language = partial.transcription.language;
    let rawSegments: RawSegment[] = [];
    let dropped: NonNullable<WalkthroughManifest["droppedSegments"]> = [];
    if (status === "ok") {
      if (!tr) {
        status = "failed";
        reason = "finish phase was called without a transcript";
        warnings.push(`transcription failed: ${reason}`);
      } else if (!tr.ok) {
        status = "failed";
        reason = tr.reasons.join("; ").slice(0, 400);
        warnings.push(`transcription failed: ${reason}`);
      } else {
        const core = partial.speech?.coreIntervals ?? [];
        language = tr.language && tr.language !== "unknown" ? tr.language : language;
        warnings.push(...(tr.warnings ?? []));
        const q = filterByQuality(tr.segments);
        const collapsed = collapseRepetitions(q.kept);
        const f = filterHallucinations(alignSegmentsToSpeech(collapsed.kept, core), core);
        rawSegments = mergeNeighbours(f.kept);
        dropped = [...q.dropped, ...collapsed.dropped, ...f.dropped].sort((a, b) => a.startMs - b.startMs);
        if (q.dropped.length) warnings.push(`${q.dropped.length} segment(s) dropped by engine quality statistics (see droppedSegments)`);
        if (collapsed.loops) warnings.push(`${collapsed.loops} repetition loop(s) collapsed (see droppedSegments)`);
        if (f.dropped.length) warnings.push(`${f.dropped.length} hallucinated/boilerplate segment(s) dropped (see droppedSegments)`);
        if (f.uncertain) warnings.push(`${f.uncertain} segment(s) have timing: "uncertain" (little overlap with detected speech); kept`);
        if (tr.fallbackFrom) warnings.push(`transcription fell back from ${tr.fallbackFrom} to local: ${tr.fallbackReason}`);
        if (!rawSegments.length) {
          status = "silent";
          reason = "no speech segments after the hallucination filter";
        }
      }
    }

    const keep = keepInfo.keep;
    const out: { condensed?: WalkthroughManifest["condensed"] } = {};
    const condense = async () => {
      if (opts.condense === false || !proxyRes.ok || !keep.length || !probe.hasAudio) return;
      if (keepInfo.cutMs < 1000) return;
      if (keep.length > 120) return void warnings.push(`${keep.length} keep windows; condensed clip skipped`);
      const keptMs = durationMs - keepInfo.cutMs;
      stage("condense", `${keptMs}ms`);
      const err = await encodeCondensed(proxyPath, condensedPath, keep, keptMs);
      if (err) return void warnings.push(err);
      const cp = await probeMedia(condensedPath);
      out.condensed = { file: "condensed.mp4", durationMs: Math.round((cp.durationSeconds ?? 0) * 1000), bytes: cp.bytes };
    };

    // scenes -> candidates -> visual de-dupe -> budget.
    stage("frames");
    const scenes = buildScenes(cutsFromScores(samples, cfg.sceneThreshold), durationMs, cfg.minSceneMs);
    const cutRanges = keep.length ? complement(keep.map((k) => ({ startMs: k.fromMs, endMs: k.toMs })), durationMs) : [];
    let plan = planFrames(scenes, rawSegments, samples, cutRanges, cfg);
    plan = dedupeCandidates(plan, (c) => thumbs[Math.min(thumbs.length - 1, Math.round(c.atMs / SAMPLE_MS))], cfg);
    const selection = selectFrames(scenes, rawSegments, plan, cfg);
    warnings.push(...selection.warnings);

    // Screenshots from the ORIGINAL (proxy as fallback). The condensed encode is CPU-heavy: it overlaps only these light grabs.
    const failedFrames: string[] = [];
    let fallbacks = 0;
    await Promise.all([
      timed("frames", () =>
        pool(selection.frames, 4, async (f) => {
          const used = await grabFrame(proxyRes.ok ? [videoPath, proxyPath] : [videoPath], f.atMs, durationMs, join(bundleDir, f.file), cfg.frameMaxWidth);
          if (used < 0) failedFrames.push(f.id);
          else if (used > 0) fallbacks++;
        }),
      ),
      timed("condensed", condense),
    ]);
    if (failedFrames.length) return { ...fail(`frame extraction failed for ${failedFrames.sort().join(", ")}`), warnings };
    if (fallbacks) warnings.push(`${fallbacks} screenshot(s) taken from the proxy because the original grab failed`);

    const engine = tr?.engine ?? partial.transcription.engine;
    const model = tr?.model ?? partial.transcription.model;
    const remote = tr?.remote ?? false;
    const toolchain = await buildToolchain({ engine, model, modelPath: tr?.modelPath, threads: tr?.threads });
    timings.total = Date.now() - tStart;
    const { phase: _phase, ...rest } = partial;
    const manifest: WalkthroughManifest = {
      ...rest,
      createdAt: new Date().toISOString(),
      transcription: {
        engine,
        model,
        language,
        status,
        ...(reason ? { reason } : {}),
        ...(tr ? { remote, ...(remote ? { disclosure: "audio windows sent to api.groq.com" } : {}) } : {}),
        ...(tr?.fallbackFrom ? { fallbackFrom: tr.fallbackFrom, fallbackReason: tr.fallbackReason } : {}),
      },
      ...(proxyInfo ? { proxy: proxyInfo } : {}),
      ...(out.condensed ? { condensed: out.condensed } : {}),
      segments: selection.segments,
      droppedSegments: dropped,
      scenes: selection.scenes,
      frames: selection.frames,
      toolchain,
      timingsMs: timings,
      warnings,
    };
    manifest.contentKey = await computeContentKey(manifest, bundleDir);
    await writeFile(join(bundleDir, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
    await writeFile(join(bundleDir, "TIMELINE.md"), renderTimeline(manifest));
    return { ok: true, reasons: [], warnings, bundleDir, manifest };
  } catch (error) {
    return fail(`unexpected error: ${(error as Error)?.message ?? error}`);
  }
};

// ---------------------------------------------------------------- on-demand frames

export const MAX_MANUAL_FRAMES = 60;

/** Parse a CLI time: `mm:ss.s`, `h:mm:ss.s`, `ss.s` (seconds) or `NNNms`. Returns ms, or undefined. */
export const parseTimeArg = (arg: string): number | undefined => {
  const t = arg.trim();
  let m = /^(\d+(?:\.\d+)?)ms$/i.exec(t);
  if (m) return Math.round(Number(m[1]));
  m = /^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$/.exec(t);
  if (m) return Math.round(((Number(m[1] ?? 0) * 60 + Number(m[2])) * 60 + Number(m[3])) * 1000);
  m = /^(\d+(?:\.\d+)?)$/.exec(t);
  return m ? Math.round(Number(m[1]) * 1000) : undefined;
};

/**
 * Grab frames at arbitrary moments. Ids are stable: existing F### ids never
 * change, new frames get M### (so agent citations stay valid); order by atMs
 * when presenting. Source video is verified against manifest.source.sha256.
 */
export const addFrames = async (
  bundleDir: string,
  times: number[],
  video?: string,
): Promise<{ ok: boolean; reasons: string[]; frames: { id: string; atMs: number; file: string }[] }> => {
  const cfg = config.walkthrough;
  const fail = (reason: string) => ({ ok: false, reasons: [reason], frames: [] });
  try {
    const dir = resolve(bundleDir);
    const manifestPath = join(dir, "manifest.json");
    if (!existsSync(manifestPath)) return fail(`manifest.json not found in ${dir}`);
    const manifest = (await Bun.file(manifestPath).json()) as WalkthroughManifest;
    if (!times.length || times.some((t) => !Number.isFinite(t))) return fail("times must be a non-empty list of numbers (ms)");
    const source = video ?? manifest.source.path;
    if (!source) return fail("manifest has no source.path; pass the video path explicitly");
    if (!existsSync(source)) return fail(`source video not found: ${source}`);
    if ((await hashFile(source)) !== manifest.source.sha256) return fail("video sha256 does not match manifest.source.sha256; refusing to extract");

    const durationMs = manifest.source.durationMs;
    const clamp = (t: number) => Math.min(Math.max(0, Math.round(t)), durationMs - 1);
    const planned: { id: string; atMs: number; file: string; isNew: boolean }[] = [];
    const known = manifest.frames.map((f) => ({ id: f.id, atMs: f.atMs, file: f.file }));
    let nextM = Math.max(0, ...manifest.frames.map((f) => (/^M(\d+)$/.test(f.id) ? Number(f.id.slice(1)) : 0))) + 1;
    let manualCount = manifest.frames.filter((f) => f.kinds.includes("manual")).length;
    for (const raw of times) {
      const at = clamp(raw);
      const hit = [...known].sort((a, b) => Math.abs(a.atMs - at) - Math.abs(b.atMs - at))[0];
      if (hit && Math.abs(hit.atMs - at) <= cfg.frameDedupeMs) {
        planned.push({ ...hit, isNew: false });
        continue;
      }
      if (manualCount >= MAX_MANUAL_FRAMES) return fail(`manual frame cap of ${MAX_MANUAL_FRAMES} per bundle exceeded`);
      manualCount++;
      const id = `M${pad(nextM++, 3)}`;
      const entry = { id, atMs: at, file: `frames/${id}-${pad(at, 9)}.jpg` };
      known.push(entry);
      planned.push({ ...entry, isNew: true });
    }

    await mkdir(join(dir, "frames"), { recursive: true });
    const created: typeof planned = [];
    for (const f of planned.filter((p) => p.isNew)) {
      if ((await grabFrame(existsSync(join(dir, "proxy.mp4")) ? [source, join(dir, "proxy.mp4")] : [source], f.atMs, durationMs, join(dir, f.file), cfg.frameMaxWidth)) < 0) {
        for (const c of created) await rm(join(dir, c.file), { force: true });
        return fail(`frame extraction failed at ${f.atMs}ms`);
      }
      created.push(f);
      const scene = manifest.scenes.find((s) => f.atMs >= s.startMs && f.atMs < s.endMs) ?? manifest.scenes[manifest.scenes.length - 1];
      manifest.frames.push({
        id: f.id,
        atMs: f.atMs,
        file: f.file,
        kinds: ["manual"],
        why: "manual",
        sceneId: scene.id,
        segmentIds: manifest.segments.filter((sg) => f.atMs >= sg.startMs && f.atMs <= sg.endMs).map((sg) => sg.id),
      });
    }
    if (created.length) {
      manifest.frames.sort((a, b) => a.atMs - b.atMs || a.id.localeCompare(b.id));
      await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
      await writeFile(join(dir, "TIMELINE.md"), renderTimeline(manifest));
    }
    return { ok: true, reasons: [], frames: planned.map(({ id, atMs, file }) => ({ id, atMs, file })) };
  } catch (error) {
    return fail(`unexpected error: ${(error as Error)?.message ?? error}`);
  }
};

// ---------------------------------------------------------------- findings validation

export const normalizeQuote = (s: string): string =>
  s.normalize("NFKC").toLowerCase().replace(/[\p{P}]/gu, " ").replace(/\s+/g, " ").trim();

const isObj = (v: unknown): v is Record<string, any> => typeof v === "object" && v !== null && !Array.isArray(v);
const nonEmpty = (v: unknown): v is string => typeof v === "string" && v.trim().length > 0;
const strArray = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === "string");

export const checkFindings = (manifest: WalkthroughManifest, input: unknown): CheckResult => {
  const reasons: string[] = [];
  const warnings: string[] = [];
  if (!isObj(input)) return { ok: false, reasons: ["findings must be a JSON object"], warnings };
  if (input.schemaVersion !== 1) reasons.push("schemaVersion must be 1");
  if (input.videoSha256 !== manifest.source.sha256) reasons.push("videoSha256 does not match manifest.source.sha256");
  if (!nonEmpty(input.summary)) reasons.push("summary must be a non-empty string");
  if (!Array.isArray(input.findings)) {
    reasons.push("findings must be an array");
    return { ok: false, reasons, warnings };
  }

  const segById = new Map(manifest.segments.map((s) => [s.id, s]));
  const frameById = new Map(manifest.frames.map((f) => [f.id, f]));
  const noSegments = manifest.segments.length === 0;
  const seenIds = new Set<string>();
  const cited = new Set<string>();

  input.findings.forEach((raw: unknown, i: number) => {
    const label = isObj(raw) && nonEmpty(raw.id) ? raw.id : `findings[${i}]`;
    const err = (msg: string) => reasons.push(`${label}: ${msg}`);
    if (!isObj(raw)) return err("must be an object");
    const f = raw;

    if (!nonEmpty(f.id) || !/^WT-\d{2,3}$/.test(f.id)) err("id must match WT-NN or WT-NNN");
    else if (seenIds.has(f.id)) err("duplicate id");
    else seenIds.add(f.id);
    for (const key of ["title", "screen", "observed", "expected"] as const) if (!nonEmpty(f[key])) err(`${key} must be a non-empty string`);
    if (nonEmpty(f.title) && f.title.length > 100) err(`title is ${f.title.length} chars (max 100)`);
    if (!(FINDING_KINDS as readonly unknown[]).includes(f.kind)) err(`kind must be one of ${FINDING_KINDS.join("|")}`);
    if (!(FINDING_SEVERITIES as readonly unknown[]).includes(f.severity)) err(`severity must be one of ${FINDING_SEVERITIES.join("|")}`);
    if (!(EXPECTED_SOURCES as readonly unknown[]).includes(f.expectedSource)) err("expectedSource must be stated|inferred");
    if (!(CONFIDENCES as readonly unknown[]).includes(f.confidence)) err("confidence must be high|medium|low");
    if (f.needsClarification !== undefined && !nonEmpty(f.needsClarification)) err("needsClarification must be a non-empty string when present");

    // Segments, quote.
    const segIds = strArray(f.segmentIds) ? f.segmentIds : undefined;
    if (!segIds) err("segmentIds must be an array of strings");
    else {
      if (!segIds.length && !noSegments) err("segmentIds must cite at least one segment");
      const unknown = segIds.filter((id) => !segById.has(id));
      if (unknown.length) err(`unknown segmentIds: ${unknown.join(", ")}`);
      segIds.forEach((id) => segById.has(id) && cited.add(id));
    }
    if (typeof f.quote !== "string") err("quote must be a string");
    else if (segIds && segIds.every((id) => segById.has(id))) {
      if (!segIds.length) {
        if (noSegments && f.quote.trim() !== "") err("quote must be empty when the transcript has no segments");
      } else if (!nonEmpty(f.quote)) err("quote must be a non-empty string");
      else {
        const haystack = normalizeQuote(
          segIds.map((id) => segById.get(id)!).sort((a, b) => a.startMs - b.startMs).map((s) => s.text).join(" "),
        );
        const needle = normalizeQuote(f.quote);
        if (!needle) err("quote is empty after normalization");
        else if (!haystack.includes(needle)) err("quote is not a substring of the cited segments' text");
      }
    }

    // Frames.
    const frameIds = strArray(f.frameIds) ? f.frameIds : undefined;
    if (!frameIds) err("frameIds must be an array of strings");
    else {
      if (!frameIds.length) err("frameIds must cite at least one frame");
      const unknown = frameIds.filter((id) => !frameById.has(id));
      if (unknown.length) err(`unknown frameIds: ${unknown.join(", ")}`);
    }

    // Time range.
    const { startMs, endMs } = f;
    if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) err("startMs and endMs must be numbers");
    else {
      if (!(startMs >= 0 && startMs < endMs && endMs <= manifest.source.durationMs)) {
        err(`need 0 <= startMs < endMs <= ${manifest.source.durationMs} (got ${startMs}..${endMs})`);
      } else if (frameIds?.length) {
        const near = frameIds.some((id) => {
          const fr = frameById.get(id);
          return fr && fr.atMs >= startMs - 3000 && fr.atMs <= endMs + 3000;
        });
        if (!near && frameIds.every((id) => frameById.has(id))) warnings.push(`${label}: none of the cited frames lies within 3s of ${fmtTime(startMs)}–${fmtTime(endMs)}`);
      }
    }

    if (!strArray(f.acceptanceCriteria) || !f.acceptanceCriteria.some((c: string) => c.trim())) {
      err("acceptanceCriteria must contain at least one non-empty string");
    } else if (f.acceptanceCriteria.some((c: string) => !c.trim())) err("acceptanceCriteria must not contain empty strings");
  });

  // Ignored segments + coverage.
  const ignored = new Set<string>();
  if (!Array.isArray(input.ignoredSegments)) reasons.push("ignoredSegments must be an array");
  else {
    input.ignoredSegments.forEach((raw: unknown, i: number) => {
      if (!isObj(raw)) return reasons.push(`ignoredSegments[${i}] must be an object`);
      const id = raw.segmentId;
      if (typeof id !== "string" || !segById.has(id)) return reasons.push(`ignoredSegments[${i}]: unknown segmentId ${String(id)}`);
      if (!nonEmpty(raw.reason)) reasons.push(`ignoredSegments[${i}] (${id}): reason must be non-empty`);
      else {
        ignored.add(id);
        if (cited.has(id)) warnings.push(`${id} is both cited by a finding and listed in ignoredSegments`);
      }
    });
  }
  const uncovered = manifest.segments.filter((s) => !cited.has(s.id) && !ignored.has(s.id)).map((s) => s.id);
  if (uncovered.length) reasons.push(`uncovered segments (cite them in a finding or list them in ignoredSegments with a reason): ${uncovered.join(", ")}`);

  checkBrief(manifest, input.brief, seenIds, ignored, reasons, warnings);

  return { ok: reasons.length === 0, reasons, warnings };
};

const checkBrief = (
  manifest: WalkthroughManifest,
  raw: unknown,
  findingIds: Set<string>,
  ignored: Set<string>,
  reasons: string[],
  warnings: string[],
) => {
  if (!isObj(raw)) return void reasons.push("brief must be an object");
  const err = (m: string) => reasons.push(`brief: ${m}`);
  for (const key of ["title", "app", "goal", "context", "priorities"] as const) if (!nonEmpty(raw[key])) err(`${key} must be a non-empty string`);
  const segIds = new Set(manifest.segments.map((s) => s.id));
  const frameIds = new Set(manifest.frames.map((f) => f.id));

  const themed = new Set<string>();
  if (!Array.isArray(raw.themes)) err("themes must be an array");
  else {
    raw.themes.forEach((t: unknown, i: number) => {
      if (!isObj(t) || !nonEmpty(t.name) || !strArray(t.findingIds)) return err(`themes[${i}] needs a name and findingIds`);
      const unknown = t.findingIds.filter((id) => !findingIds.has(id));
      if (unknown.length) err(`themes[${i}] (${t.name}): unknown findingIds ${unknown.join(", ")}`);
      t.findingIds.forEach((id) => themed.add(id));
    });
    const missing = [...findingIds].filter((id) => !themed.has(id));
    if (missing.length) err(`findings missing from every theme: ${missing.join(", ")}`);
  }

  if (!Array.isArray(raw.keep)) err("keep must be an array");
  else {
    raw.keep.forEach((k: unknown, i: number) => {
      if (!isObj(k) || !nonEmpty(k.note) || !strArray(k.segmentIds)) return err(`keep[${i}] needs a note and segmentIds`);
      if (!k.segmentIds.length && segIds.size) err(`keep[${i}] must cite at least one segment`);
      const unknown = k.segmentIds.filter((id) => !segIds.has(id));
      if (unknown.length) err(`keep[${i}]: unknown segmentIds ${unknown.join(", ")}`);
      const notIgnored = k.segmentIds.filter((id) => segIds.has(id) && !ignored.has(id));
      if (notIgnored.length) warnings.push(`brief keep[${i}]: ${notIgnored.join(", ")} not listed in ignoredSegments (a liked thing is usually not a task)`);
    });
  }

  if (!Array.isArray(raw.openQuestions)) err("openQuestions must be an array");
  else {
    raw.openQuestions.forEach((q: unknown, i: number) => {
      if (!isObj(q) || !nonEmpty(q.question) || !nonEmpty(q.recommended) || !strArray(q.findingIds)) {
        return err(`openQuestions[${i}] needs non-empty question, recommended and findingIds`);
      }
      const unknown = q.findingIds.filter((id) => !findingIds.has(id));
      if (unknown.length) err(`openQuestions[${i}]: unknown findingIds ${unknown.join(", ")}`);
    });
  }

  if (!Array.isArray(raw.alsoNoticed)) err("alsoNoticed must be an array");
  else {
    raw.alsoNoticed.forEach((n: unknown, i: number) => {
      if (!isObj(n) || !nonEmpty(n.note) || !strArray(n.frameIds)) return err(`alsoNoticed[${i}] needs a note and frameIds`);
      if (!n.frameIds.length) err(`alsoNoticed[${i}] must cite at least one frame`);
      const unknown = n.frameIds.filter((id) => !frameIds.has(id));
      if (unknown.length) err(`alsoNoticed[${i}]: unknown frameIds ${unknown.join(", ")}`);
    });
  }

  if (!strArray(raw.outOfScope) || raw.outOfScope.some((x: string) => !x.trim())) err("outOfScope must be an array of non-empty strings");
};

// ---------------------------------------------------------------- TASKS.md

const cell = (s: string) => s.replace(/\|/g, "\\|").replace(/\s*\n\s*/g, " ");

export const renderTasks = (manifest: WalkthroughManifest, findings: WalkthroughFindings): string => {
  const sevRank = (s: string) => FINDING_SEVERITIES.indexOf(s as (typeof FINDING_SEVERITIES)[number]);
  const sorted = [...findings.findings].sort((a, b) => sevRank(a.severity) - sevRank(b.severity) || a.startMs - b.startMs);
  const frameFile = (id: string) => manifest.frames.find((f) => f.id === id)?.file ?? "";
  const range = (f: WalkthroughFinding) => `${fmtTime(f.startMs)}–${fmtTime(f.endMs)}`;

  const out: string[] = [
    `# Walkthrough tasks — ${manifest.source.file}`,
    "",
    `Duration ${fmtTime(manifest.source.durationMs)} · language ${manifest.transcription.language} · ${sorted.length} finding${sorted.length === 1 ? "" : "s"} · sha256 ${manifest.source.sha256.slice(0, 8)}`,
    "",
    "## Summary",
    "",
    findings.summary,
    "",
    "| ID | Task | Kind | Severity | Screen | At |",
    "| --- | --- | --- | --- | --- | --- |",
    ...sorted.map((f) => `| ${f.id} | ${cell(f.title)} | ${f.kind} | ${f.severity} | ${cell(f.screen)} | ${fmtTime(f.startMs)} |`),
  ];

  for (const f of sorted) {
    out.push("", `### ${f.id} · ${f.title}`, "");
    const first = frameFile(f.frameIds[0]);
    if (first) out.push(`![${f.id}](${first})`, "");
    out.push(
      `- **Screen:** ${f.screen}`,
      `- **At:** ${range(f)}${f.segmentIds.length ? ` (${f.segmentIds.join(", ")})` : ""}`,
    );
    if (f.quote.trim()) out.push("- **Said:**", ...f.quote.split("\n").map((l) => `  > ${l}`));
    out.push(
      `- **Observed:** ${f.observed}`,
      `- **Expected:** ${f.expected}${f.expectedSource === "inferred" ? " (inferred)" : ""}`,
      "- **Acceptance criteria:**",
      ...f.acceptanceCriteria.map((c) => `  - [ ] ${c}`),
      `- **Confidence:** ${f.confidence}`,
    );
    if (f.needsClarification) out.push(`- **Needs clarification:** ${f.needsClarification}`);
    const others = f.frameIds.slice(1).filter((id) => frameFile(id));
    if (others.length) out.push(`- **Other frames:** ${others.map((id) => `[${id}](${frameFile(id)})`).join(", ")}`);
  }

  out.push("", "## Not actionable", "");
  if (!findings.ignoredSegments.length) out.push("None.");
  for (const ig of findings.ignoredSegments) {
    const seg = manifest.segments.find((s) => s.id === ig.segmentId);
    out.push(`- ${ig.segmentId}${seg ? ` [${fmtTime(seg.startMs)}–${fmtTime(seg.endMs)}] "${seg.text}"` : ""} — ${ig.reason}`);
  }
  return `${out.join("\n")}\n`;
};

// ---------------------------------------------------------------- BRIEF.md

/** Text-first production brief: no inline images; frames are links with a time label. */
export const renderBrief = (manifest: WalkthroughManifest, findings: WalkthroughFindings): string => {
  const b = findings.brief;
  const sevRank = (s: string) => FINDING_SEVERITIES.indexOf(s as (typeof FINDING_SEVERITIES)[number]);
  const byId = new Map(findings.findings.map((f) => [f.id, f]));
  const frameRef = (id: string) => {
    const fr = manifest.frames.find((x) => x.id === id);
    return fr ? `[${id} @ ${fmtTime(fr.atMs)}](${fr.file})` : id;
  };
  const sorted = (ids: string[]) =>
    ids
      .map((id) => byId.get(id))
      .filter((f): f is WalkthroughFinding => !!f)
      .sort((x, y) => sevRank(x.severity) - sevRank(y.severity) || x.startMs - y.startMs);
  const themes = b.themes
    .map((t, i) => ({ t, i, best: Math.min(4, ...t.findingIds.map((id) => (byId.has(id) ? sevRank(byId.get(id)!.severity) : 4))) }))
    .sort((x, y) => x.best - y.best || x.i - y.i);

  const counts = FINDING_SEVERITIES.map((s) => [s, findings.findings.filter((f) => f.severity === s).length] as const)
    .filter(([, n]) => n > 0)
    .map(([s, n]) => `${n} ${s}`);
  const out: string[] = [
    `# ${b.title}`,
    "",
    `Source: ${manifest.source.file} · ${fmtTime(manifest.source.durationMs)}${manifest.condensed ? ` (condensed ${fmtTime(manifest.condensed.durationMs)})` : ""} · language ${manifest.transcription.language} · sha256 ${manifest.source.sha256.slice(0, 8)} · ${findings.findings.length} finding${findings.findings.length === 1 ? "" : "s"}${counts.length ? ` (${counts.join(", ")})` : ""}`,
    "",
    "## Goal",
    "",
    b.goal,
    "",
    "## Context",
    "",
    b.context,
    "",
    "## Priorities",
    "",
    b.priorities,
    "",
    "## Work items",
  ];
  const rendered = new Set<string>();
  if (!findings.findings.length) out.push("", "_No actionable findings._");
  for (const { t } of themes) {
    out.push("", `### ${t.name}`);
    for (const f of sorted(t.findingIds)) {
      if (rendered.has(f.id)) {
        out.push("", `- see ${f.id} (${f.title})`);
        continue;
      }
      rendered.add(f.id);
      out.push(
        "",
        `**${f.id} · ${f.title}** — ${f.kind}, ${f.severity}, screen ${f.screen}, at ${fmtTime(f.startMs)}`,
        ...(f.quote.trim() ? [`Said: "${f.quote.trim()}"`] : []),
        `Observed: ${f.observed}`,
        `Expected: ${f.expected}${f.expectedSource === "inferred" ? " (inferred)" : ""}`,
        "Acceptance:",
        ...f.acceptanceCriteria.map((c) => `- ${c}`),
        `Frames: ${f.frameIds.map(frameRef).join(", ")}`,
        ...(f.needsClarification ? [`Clarify: ${f.needsClarification}`] : []),
      );
    }
  }
  if (b.keep.length) {
    out.push("", "## Keep as is", "");
    for (const k of b.keep) {
      const said = k.segmentIds.map((id) => manifest.segments.find((s) => s.id === id)?.text).filter(Boolean).join(" … ");
      out.push(`- ${k.note}${said ? ` — "${said}"` : ""}`);
    }
  }
  if (b.openQuestions.length) {
    out.push("", "## Decisions taken by default", "");
    for (const q of b.openQuestions) out.push(`- ${q.question} → ${q.recommended}${q.findingIds.length ? ` (${q.findingIds.join(", ")})` : ""}`);
  }
  if (b.alsoNoticed.length) {
    out.push("", "## Also noticed (not requested)", "");
    for (const n of b.alsoNoticed) out.push(`- ${n.note} — ${n.frameIds.map(frameRef).join(", ")}`);
  }
  if (b.outOfScope.length) out.push("", "## Out of scope", "", ...b.outOfScope.map((x) => `- ${x}`));
  out.push(
    "",
    "## Evidence",
    "",
    "- TASKS.md",
    "- TIMELINE.md",
    ...(manifest.condensed ? [`- ${manifest.condensed.file}`] : []),
    `- ${manifest.source.path ?? manifest.source.file}`,
    "",
    `Transcribed by ${manifest.transcription.engine} ${manifest.transcription.model} (${manifest.transcription.remote ? "remote" : "local"}).`,
    "Quotes are verbatim Whisper output; screenshots show the state before changes.",
  );
  return `${out.join("\n")}\n`;
};

// ---------------------------------------------------------------- triage cache

const repoRoot = () => resolve(import.meta.dir, "..");

/** sha256 of SKILL.md at the repo root: a changed skill invalidates cached triage. */
export const skillSha256 = async (): Promise<string | undefined> => {
  try {
    return sha256Hex(await Bun.file(join(repoRoot(), "SKILL.md")).text());
  } catch {
    return undefined;
  }
};

export const triageCacheKey = (manifest: WalkthroughManifest, skillSha: string, triageModel: string): string =>
  sha256Hex(`${manifest.contentKey ?? ""}\n${skillSha}\n${triageModel}`);

type CacheTarget = { error: string } | { error?: undefined; manifest: WalkthroughManifest; key: string; dir: string };
const cacheTarget = async (bundleDir: string, triageModel: string, skillOverride?: string, cacheDir?: string): Promise<CacheTarget> => {
  const mp = join(resolve(bundleDir), "manifest.json");
  if (!existsSync(mp)) return { error: `manifest.json not found in ${bundleDir}` };
  const manifest = (await Bun.file(mp).json()) as WalkthroughManifest;
  if (!manifest.contentKey) return { error: "manifest has no contentKey (re-extract with the current extractor)" };
  const skill = skillOverride ?? (await skillSha256());
  if (!skill) return { error: "SKILL.md not found next to the repo root" };
  const key = triageCacheKey(manifest, skill, triageModel);
  return { manifest, key, dir: join(cacheDir ? resolve(cacheDir) : cacheRoot(), key) };
};

/** Cache findings.json for this exact extraction + skill + triage model, only after it passes checkFindings. */
export const storeFindings = async (bundleDir: string, triageModel: string, opts: { skillSha256?: string; cacheDir?: string } = {}): Promise<{ ok: boolean; reasons: string[]; key?: string; path?: string }> => {
  try {
    const t = await cacheTarget(bundleDir, triageModel, opts.skillSha256, opts.cacheDir);
    if (t.error !== undefined) return { ok: false, reasons: [t.error] };
    const fp = join(resolve(bundleDir), "findings.json");
    if (!existsSync(fp)) return { ok: false, reasons: ["findings.json not found"] };
    const text = await Bun.file(fp).text();
    const check = checkFindings(t.manifest, JSON.parse(text));
    if (!check.ok) return { ok: false, reasons: ["findings.json does not pass checkFindings; not caching", ...check.reasons] };
    await mkdir(t.dir, { recursive: true, mode: 0o700 });
    const path = join(t.dir, "findings.json");
    await writeFile(path, text, { mode: 0o600 });
    return { ok: true, reasons: [], key: t.key, path };
  } catch (error) {
    return { ok: false, reasons: [String((error as Error)?.message ?? error)] };
  }
};

/** Copy cached findings into the bundle when the key matches and they still pass checkFindings. */
export const restoreFindings = async (bundleDir: string, triageModel: string, opts: { skillSha256?: string; cacheDir?: string } = {}): Promise<{ hit: boolean; ok: boolean; reasons: string[]; key?: string }> => {
  try {
    const t = await cacheTarget(bundleDir, triageModel, opts.skillSha256, opts.cacheDir);
    if (t.error !== undefined) return { hit: false, ok: false, reasons: [t.error] };
    const src = join(t.dir, "findings.json");
    if (!existsSync(src)) return { hit: false, ok: true, reasons: [], key: t.key };
    const text = await Bun.file(src).text();
    const check = checkFindings(t.manifest, JSON.parse(text));
    if (!check.ok) return { hit: false, ok: false, reasons: ["cached findings no longer pass checkFindings", ...check.reasons], key: t.key };
    await writeFile(join(resolve(bundleDir), "findings.json"), text);
    return { hit: true, ok: true, reasons: [], key: t.key };
  } catch (error) {
    return { hit: false, ok: false, reasons: [String((error as Error)?.message ?? error)] };
  }
};
