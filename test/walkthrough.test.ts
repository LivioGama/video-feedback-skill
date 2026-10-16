import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { main } from "../scripts/video-feedback.ts";
import {
  addFrames,
  buildScenes,
  checkFindings,
  extractWalkthrough,
  fmtTime,
  parseSceneScores,
  parseWav,
  encodeWav,
  speechMap,
  buildKeepMap,
  offsetSegment,
  alignSegmentsToSpeech,
  groqTranscriber,
  localTranscriber,
  buildTranscriberChain,
  transcribeWithFallback,
  normalizeLanguage,
  filterByQuality,
  planWindows,
  storeFindings,
  restoreFindings,
  triageCacheKey,
  canonicalJson,
  EXTRACTOR_VERSION,
  type Transcriber,
  type TranscribeResult,
  type TranscribeWindow,
  mergeNeighbours,
  collapseRepetitions,
  internalRepeat,
  hasLoop,
  blockChangeFraction,
  thumbSeries,
  THUMB_BYTES,
  filterHallucinations,
  planFrames,
  dedupeCandidates,
  renderBrief,
  type FrameCandidate,
  type WalkthroughBrief,
  parseTimeArg,
  parseWhisperJson,
  renderTasks,
  renderTimeline,
  resolveWhisper,
  selectFrames,
  type WalkthroughFinding,
  type WalkthroughFindings,
  type WalkthroughManifest,
} from "../lib/walkthrough.ts";

const CFG = { settleMs: 600, stableScore: 0.03, stabilityWindowMs: 700, frameDedupeMs: 500, blockDiff: 5, dedupeBlockFraction: 0.1, maxFrames: 150, maxSilentSceneFrames: 1 };
const SPEECH_CFG = { silenceMinDb: -55, silenceMaxDb: -25, silenceMinMs: 700, speechPadMs: 1200 };

// ------------------------------------------------------------ parsing

describe("parseWhisperJson", () => {
  const item = (from: number, to: number, text: string) => ({ timestamps: { from: "00:00:00,000", to: "00:00:01,000" }, offsets: { from, to }, text });
  test("trims, drops blanks and non-speech markers, keeps language", () => {
    const raw = JSON.stringify({
      result: { language: "fr" },
      transcription: [
        item(0, 1860, " Le bouton est petit."),
        item(1860, 2000, " "),
        item(2000, 3000, " [BLANK_AUDIO]"),
        item(3000, 4000, " (musique)"),
        item(4000, 5000, " [Musique]"),
        item(5000, 6000, " ♪"),
        item(6000, 7000, " Encore (un peu) ça."),
      ],
    });
    const r = parseWhisperJson(raw);
    expect(r.language).toBe("fr");
    expect(r.segments).toEqual([
      { startMs: 0, endMs: 1860, text: "Le bouton est petit." },
      { startMs: 6000, endMs: 7000, text: "Encore (un peu) ça." },
    ]);
  });
  test("falls back to timestamps and survives garbage", () => {
    const r = parseWhisperJson(JSON.stringify({ transcription: [{ timestamps: { from: "00:01:02,500", to: "00:01:03,000" }, text: " Hi" }] }));
    expect(r.segments[0]).toMatchObject({ startMs: 62500, endMs: 63000 });
    expect(parseWhisperJson("not json").segments).toEqual([]);
  });
});

describe("parseSceneScores", () => {
  test("pairs pts_time with lavfi.scene_score", () => {
    const text = ["frame:0    pts:0       pts_time:0", "lavfi.scene_score=0.000000", "frame:1    pts:1       pts_time:0.2", "lavfi.scene_score=0.412345", "frame:2    pts:2       pts_time:10.4", "lavfi.scene_score=1.5e-03", "noise"].join("\n");
    expect(parseSceneScores(text)).toEqual([{ atMs: 0, score: 0 }, { atMs: 200, score: 0.412345 }, { atMs: 10400, score: 0.0015 }]);
  });
});

describe("buildScenes", () => {
  test("boundaries and merging of short scenes", () => {
    expect(buildScenes([4000], 8000, 800)).toEqual([{ startMs: 0, endMs: 4000 }, { startMs: 4000, endMs: 8000 }]);
    expect(buildScenes([4000, 4300], 8000, 800)).toEqual([{ startMs: 0, endMs: 4300 }, { startMs: 4300, endMs: 8000 }]);
    expect(buildScenes([300], 8000, 800)).toEqual([{ startMs: 0, endMs: 8000 }]);
    expect(buildScenes([], 5000, 800)).toEqual([{ startMs: 0, endMs: 5000 }]);
    expect(buildScenes([0, 9000, 4000, 4000], 8000, 800)).toHaveLength(2);
  });
});

// ------------------------------------------------------------ audio / speech

const RATE = 16000;
let seed = 12345;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
/** Concatenate parts of `ms` at rms `db` dBFS: tone (speech) or noise. */
const synth = (parts: { ms: number; db: number; tone?: boolean }[]): Int16Array => {
  const out: number[] = [];
  for (const p of parts) {
    const n = Math.round((p.ms / 1000) * RATE);
    const rms = 32768 * 10 ** (p.db / 20);
    for (let i = 0; i < n; i++) out.push(Math.round(p.tone ? rms * Math.SQRT2 * Math.sin((2 * Math.PI * 220 * i) / RATE) : rms * Math.sqrt(3) * rand()));
  }
  return Int16Array.from(out);
};
const near = (a: number, b: number, tol = 120) => Math.abs(a - b) <= tol;

describe("speechMap", () => {
  test("tone bursts over a noise floor", () => {
    const m = speechMap(synth([{ ms: 2000, db: -65 }, { ms: 1000, db: -20, tone: true }, { ms: 4000, db: -65 }, { ms: 1500, db: -22, tone: true }, { ms: 2000, db: -65 }]), RATE, SPEECH_CFG);
    expect(m.core).toHaveLength(2);
    expect(near(m.core[0].startMs, 2000) && near(m.core[0].endMs, 3000)).toBe(true);
    expect(near(m.core[1].startMs, 7000) && near(m.core[1].endMs, 8500)).toBe(true);
    expect(near(m.speech[0].startMs, 800) && near(m.speech[0].endMs, 4200)).toBe(true);
    expect(m.thresholdDb).toBeGreaterThanOrEqual(-55);
    expect(m.thresholdDb).toBeLessThanOrEqual(-25);
    expect(m.silence[0]).toMatchObject({ startMs: 0 });
    expect(m.silence.at(-1)!.endMs).toBe(10500);
  });
  test("short gaps close, short blips drop", () => {
    const gap = speechMap(synth([{ ms: 1000, db: -65 }, { ms: 800, db: -20, tone: true }, { ms: 400, db: -65 }, { ms: 800, db: -20, tone: true }, { ms: 3000, db: -65 }]), RATE, SPEECH_CFG);
    expect(gap.core).toHaveLength(1);
    const blip = speechMap(synth([{ ms: 3000, db: -65 }, { ms: 150, db: -20, tone: true }, { ms: 3000, db: -65 }, { ms: 1500, db: -20, tone: true }, { ms: 2000, db: -65 }]), RATE, SPEECH_CFG);
    expect(blip.core).toHaveLength(1);
    expect(near(blip.core[0].startMs, 6150)).toBe(true);
  });
  test("quiet mic: speech at -45 dB is found; threshold clamps to the floor limit", () => {
    const m = speechMap(synth([{ ms: 2000, db: -80 }, { ms: 1500, db: -45, tone: true }, { ms: 2000, db: -80 }]), RATE, SPEECH_CFG);
    expect(m.thresholdDb).toBe(-55);
    expect(m.core).toHaveLength(1);
    expect(near(m.core[0].startMs, 2000)).toBe(true);
  });
  test("all silent: digital silence and a steady noise floor have no speech", () => {
    expect(speechMap(new Int16Array(RATE * 5), RATE, SPEECH_CFG).speech).toEqual([]);
    const noise = speechMap(synth([{ ms: 5000, db: -70 }]), RATE, SPEECH_CFG);
    expect(noise.speech).toEqual([]);
    expect(noise.silence).toEqual([{ startMs: 0, endMs: 5000 }]);
    expect(speechMap(new Int16Array(0), RATE, SPEECH_CFG).speech).toEqual([]);
  });
  test("all speech", () => {
    const m = speechMap(synth([{ ms: 3000, db: -20, tone: true }]), RATE, SPEECH_CFG);
    expect(m.core).toHaveLength(1);
    expect(m.core[0].startMs).toBe(0);
    expect(near(m.core[0].endMs, 3000, 40)).toBe(true);
    expect(m.silence).toEqual([]);
  });
});

describe("wav", () => {
  test("round trip, and the data chunk is found after extra chunks", () => {
    const samples = Int16Array.from([1, -2, 300, -32768, 32767]);
    const wav = encodeWav(samples, 16000);
    expect(parseWav(wav)).toMatchObject({ rate: 16000, channels: 1 });
    expect(Array.from(parseWav(wav)!.samples)).toEqual(Array.from(samples));
    const extra = new Uint8Array(wav.length + 14);
    extra.set(wav.subarray(0, 36));
    extra.set([...("LIST" as string)].map((c) => c.charCodeAt(0)), 36);
    new DataView(extra.buffer).setUint32(40, 5, true); // odd-sized chunk (+1 pad)
    extra.set(wav.subarray(36), 36 + 8 + 6);
    expect(Array.from(parseWav(extra)!.samples)).toEqual(Array.from(samples));
    expect(parseWav(new Uint8Array(4))).toBeUndefined();
  });
});

describe("keep map and remap", () => {
  const speech = [{ startMs: 0, endMs: 3000 }, { startMs: 4000, endMs: 5000 }, { startMs: 12000, endMs: 14000 }];
  const { keep, cutMs } = buildKeepMap(speech, 20000, 3000);
  test("merges across short gaps, cuts long ones", () => {
    expect(keep).toEqual([{ fromMs: 0, toMs: 5000, condensedAtMs: 0 }, { fromMs: 12000, toMs: 14000, condensedAtMs: 5000 }]);
    expect(cutMs).toBe(13000);
  });
  test("window-local segment times are offset by the window start and clamped to the window", () => {
    const w = keep[1];
    expect(offsetSegment({ startMs: 300, endMs: 1000, text: "b" }, w)).toMatchObject({ startMs: 12300, endMs: 13000 });
    expect(offsetSegment({ startMs: 1500, endMs: 9000, text: "tail" }, w)).toMatchObject({ startMs: 13500, endMs: 14000 }); // end clamped to the window
    expect(offsetSegment({ startMs: 9000, endMs: 9500, text: "late" }, w).endMs).toBeLessThanOrEqual(14000);
  });
});

describe("filterHallucinations", () => {
  test("drops boilerplate and out-of-speech fillers; low overlap flags timing but never drops real words", () => {
    const core = [{ startMs: 1000, endMs: 3000 }];
    const segs = [
      { startMs: 1000, endMs: 3000, text: "Le bouton est petit." },
      { startMs: 1500, endMs: 2500, text: "Merci d’avoir regardé cette vidéo !" },
      { startMs: 1500, endMs: 2500, text: "SOUS-TITRES RÉALISÉS PAR LA COMMUNAUTÉ D'AMARA.ORG" },
      { startMs: 1500, endMs: 2500, text: "Thanks for watching." },
      { startMs: 6000, endMs: 8000, text: "Thank you." },
      { startMs: 1200, endMs: 2800, text: "Thank you." },
      { startMs: 2500, endMs: 4500, text: "the inbox is crashing as you can see" },
    ];
    const r = filterHallucinations(segs, core);
    expect(r.kept.map((x) => x.text)).toEqual(["Le bouton est petit.", "Thank you.", "the inbox is crashing as you can see"]);
    expect(r.kept[2].timing).toBe("uncertain"); // 25% overlap: flagged, kept
    expect(r.kept[0].timing).toBeUndefined();
    expect(r.uncertain).toBe(1);
    expect(r.dropped.map((d) => d.reason.split(" ")[0])).toEqual(["known", "known", "known", "filler"]);
  });
});

describe("repetition collapse", () => {
  test("identical consecutive segments merge; the rest are recorded as loops", () => {
    const segs = [
      { startMs: 0, endMs: 1000, text: "intro" },
      { startMs: 1000, endMs: 2000, text: "And then you can see the other one." },
      { startMs: 2000, endMs: 3000, text: "and then you can see the other one" },
      { startMs: 3000, endMs: 4000, text: "And then you can see the other one!" },
      { startMs: 4000, endMs: 5000, text: "something else" },
      { startMs: 5000, endMs: 6000, text: "intro" },
    ];
    const r = collapseRepetitions(segs);
    expect(r.kept.map((x) => x.text)).toEqual(["intro", "And then you can see the other one.", "something else", "intro"]);
    expect(r.kept[1]).toMatchObject({ startMs: 1000, endMs: 4000 });
    expect(r.dropped.map((d) => d.reason)).toEqual(["repetition loop", "repetition loop"]);
    expect(r.loops).toBe(2);
    expect(hasLoop(segs.slice(1, 4))).toBe(true);
    expect(hasLoop([segs[0], segs[1], segs[2], segs[4]])).toBe(false);
  });
  test("a phrase repeated >= 3 times inside one segment collapses to one copy", () => {
    expect(internalRepeat("what is this repository of Cloud Code? what is this repository of Cloud Code? what is this repository of Cloud Code?")).toMatchObject({ times: 3 });
    expect(internalRepeat("no no no no")).toMatchObject({ phrase: "no", times: 4 });
    expect(internalRepeat("a normal sentence with no loop at all")).toBeUndefined();
    expect(internalRepeat("it is it is")).toBeUndefined(); // only 2x
    const r = collapseRepetitions([{ startMs: 0, endMs: 9000, text: "see the other one. see the other one. see the other one. see the other one." }]);
    expect(r.kept[0].text).toBe("see the other one.");
    expect(r.dropped[0].reason).toMatch(/internal repetition \(4x/);
    expect(hasLoop([{ startMs: 0, endMs: 1, text: "ok ok ok ok" }])).toBe(true);
  });
});

describe("alignSegmentsToSpeech", () => {
  const core = [{ startMs: 1000, endMs: 3000 }, { startMs: 3500, endMs: 4500 }, { startMs: 9000, endMs: 11000 }];
  test("trims a segment to the speech it overlaps", () => {
    const r = alignSegmentsToSpeech([{ startMs: 0, endMs: 6000, text: "hello there world" }], core);
    expect(r).toEqual([{ startMs: 800, endMs: 4700, text: "hello there world" }]);
  });
  test("splits at long pauses and shares the words by speech duration", () => {
    const r = alignSegmentsToSpeech([{ startMs: 0, endMs: 13000, text: "a b c d e f g h i j" }], core);
    expect(r).toHaveLength(2);
    expect(r[0]).toMatchObject({ startMs: 800, endMs: 4700 });
    expect(r[1]).toMatchObject({ startMs: 8800, endMs: 11200 });
    expect(r.map((x) => x.text.split(" ").length)).toEqual([6, 4]); // 3 s of speech vs 2 s
    expect(r.flatMap((x) => x.text.split(" ")).join(" ")).toBe("a b c d e f g h i j");
  });
  test("segments without any speech overlap are left alone; too few words to split", () => {
    expect(alignSegmentsToSpeech([{ startMs: 5000, endMs: 9000, text: "ghost" }], core)).toEqual([{ startMs: 5000, endMs: 9000, text: "ghost" }]);
    expect(alignSegmentsToSpeech([{ startMs: 0, endMs: 13000, text: "one" }], core)).toHaveLength(1);
  });
});

describe("mergeNeighbours", () => {
  test("joins phrases separated by short pauses, bounded by duration", () => {
    const r = mergeNeighbours([
      { startMs: 0, endMs: 2000, text: "a" },
      { startMs: 3000, endMs: 5000, text: "b" },
      { startMs: 9000, endMs: 11000, text: "c" },
      { startMs: 11500, endMs: 30000, text: "d" },
    ]);
    expect(r.map((x) => x.text)).toEqual(["a b", "c", "d"]);
    expect(r[0]).toMatchObject({ startMs: 0, endMs: 5000 });
  });
});

describe("block change detection", () => {
  const gray = (v: number) => new Uint8Array(THUMB_BYTES).fill(v);
  test("fraction of 8x8 blocks over the threshold", () => {
    const a = gray(100);
    const b = gray(100);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 16; x++) b[y * 64 + x] = 200; // two blocks of 48
    expect(blockChangeFraction(a, b, 5)).toBeCloseTo(2 / 48, 5);
    expect(blockChangeFraction(a, gray(103), 5)).toBe(0); // below the block threshold
    expect(blockChangeFraction(a, gray(200), 5)).toBe(1);
    expect(blockChangeFraction(a, new Uint8Array(10), 5)).toBe(1);
  });
  test("thumbSeries turns raw frames into samples every 200 ms", () => {
    const raw = new Uint8Array(THUMB_BYTES * 4);
    raw.fill(10, 0, THUMB_BYTES * 2);
    raw.fill(200, THUMB_BYTES * 2);
    const { samples, thumbs } = thumbSeries(raw, 5);
    expect(thumbs).toHaveLength(4);
    expect(samples.map((x) => [x.atMs, x.score])).toEqual([[0, 0], [200, 0], [400, 1], [600, 0]]);
  });
});

// ------------------------------------------------------------ frame planning

const samplesFor = (scoreAt: (ms: number) => number, endMs: number) => Array.from({ length: Math.floor(endMs / 200) }, (_, i) => ({ atMs: i * 200, score: scoreAt(i * 200) }));

describe("planFrames", () => {
  const scenes = [{ startMs: 0, endMs: 6000 }, { startMs: 6000, endMs: 12000 }];
  const samples = samplesFor((t) => (t === 6000 ? 0.9 : t === 6200 || t === 6400 ? 0.15 : t === 3000 ? 0.1 : 0), 12000);

  test("scene frames settle after the cut animation, never on the cut", () => {
    const plan = planFrames(scenes, [], samples, [], CFG);
    expect(plan.sceneCand.map((c) => c.atMs)).toEqual([0, 6600]);
    expect(plan.sceneCand[1].why[0]).toMatch(/settle after cut 00:06\.0/);
    expect(plan.cands.every((c) => c.atMs !== 6000)).toBe(true);
  });
  test("segment frame avoids an unstable middle and snaps to a calm sample", () => {
    const plan = planFrames(scenes, [{ startMs: 2000, endMs: 4000, text: "x" }], samples, [], CFG);
    expect(plan.segCand[0].atMs).not.toBe(3000);
    expect(plan.segCand[0].score).toBe(0);
    expect(plan.segCand[0].why[0]).toBe("S001 most-stable");
  });
  test("a segment across a cut: stays inside its scene, notes the cut on the settle frame", () => {
    const plan = planFrames(scenes, [{ startMs: 5000, endMs: 7000, text: "x" }], samples, [], CFG);
    expect(plan.segCand[0].score).toBeLessThan(0.02);
    expect(plan.segCand[0].atMs).not.toBe(6000);
    expect(plan.sceneCand[1].why.join()).toMatch(/S001 cut 00:06\.0/);
    const sel = selectFrames(scenes, [{ startMs: 5000, endMs: 7000, text: "x" }], plan, CFG);
    expect(sel.segments[0].frameIds).toHaveLength(2); // own frame + the other scene's frame
  });
  test("cut ranges mark silent candidates", () => {
    const plan = planFrames(scenes, [], samples, [{ startMs: 0, endMs: 3000 }], CFG);
    expect(plan.sceneCand.map((c) => c.silent)).toEqual([true, false]);
  });
});

describe("dedupeCandidates", () => {
  const cand = (atMs: number, sceneIdx: number, score: number, kind: "scene" | "segment", seg?: number): FrameCandidate => ({
    atMs, sceneIdx, kinds: new Set([kind]), segIdx: new Set(seg === undefined ? [] : [seg]), score, why: [kind], silent: false, need: [],
  });
  const same = new Uint8Array(THUMB_BYTES).fill(50);
  const other = new Uint8Array(THUMB_BYTES).fill(150);

  test("visually identical candidates merge; the more stable survives with merged kinds and segments", () => {
    const a = cand(600, 0, 0.01, "scene");
    const b = cand(3000, 0, 0, "segment", 0);
    const plan = dedupeCandidates({ cands: [a, b], sceneCand: [a], segCand: [b] }, () => same, CFG);
    expect(plan.cands).toEqual([b]);
    expect(plan.sceneCand[0]).toBe(b);
    expect(plan.segCand[0]).toBe(b);
    expect([...b.kinds].sort()).toEqual(["scene", "segment"]);
    expect([...b.segIdx]).toEqual([0]);
  });
  test("different looks and different scenes stay apart; close-in-time merges without thumbnails", () => {
    const a = cand(600, 0, 0.01, "scene");
    const b = cand(3000, 0, 0, "segment", 0);
    const c = cand(3100, 1, 0, "segment", 1);
    const t = (x: FrameCandidate) => (x === a ? same : other);
    expect(dedupeCandidates({ cands: [a, b, c], sceneCand: [a], segCand: [b, c] }, t, CFG).cands).toHaveLength(3);
    const d = cand(3300, 0, 0.005, "segment", 2);
    expect(dedupeCandidates({ cands: [b, d], sceneCand: [b], segCand: [b, d] }, () => undefined, CFG).cands).toHaveLength(1);
  });
});

describe("selectFrames", () => {
  const scenes = [{ startMs: 0, endMs: 4000 }, { startMs: 4000, endMs: 8000 }];

  test("chronological ids, file names, why/score", () => {
    const segs = [{ startMs: 1000, endMs: 3000, text: "a" }, { startMs: 5000, endMs: 7000, text: "b" }];
    const sel = selectFrames(scenes, segs, planFrames(scenes, segs, [], [], CFG), CFG);
    expect(sel.frames.map((f) => f.atMs)).toEqual([600, 2000, 4600, 6000]);
    expect(sel.frames.map((f) => f.id)).toEqual(["F001", "F002", "F003", "F004"]);
    expect(sel.frames[0].file).toBe("frames/F001-000000600.jpg");
    expect(sel.frames[1].why).toBe("S001 most-stable");
    expect(sel.segments.map((s) => s.sceneId)).toEqual(["C01", "C02"]);
    expect(sel.segments[0].frameIds).toEqual(["F002"]);
  });
  test("cap drops shorter scene frames and warns; references stay valid", () => {
    const many = [{ startMs: 0, endMs: 1000 }, { startMs: 1000, endMs: 2000 }, { startMs: 2000, endMs: 6000 }];
    const segs = [{ startMs: 3000, endMs: 4000, text: "x" }];
    const sel = selectFrames(many, segs, planFrames(many, segs, [], [], CFG), { ...CFG, maxFrames: 2 });
    expect(sel.frames).toHaveLength(2);
    expect(sel.warnings).toHaveLength(1);
    const ids = new Set(sel.frames.map((f) => f.id));
    sel.scenes.forEach((s) => expect(ids.has(s.frameId)).toBe(true));
    sel.segments.forEach((s) => s.frameIds.forEach((id) => expect(ids.has(id)).toBe(true)));
    expect(sel.frames.every((f) => f.sceneId === "C03")).toBe(true);
  });
  test("segment frames over the cap are thinned evenly with a warning", () => {
    const segs = Array.from({ length: 10 }, (_, i) => ({ startMs: i * 1000, endMs: i * 1000 + 800, text: `t${i}` }));
    const one = [{ startMs: 0, endMs: 10000 }];
    const sel = selectFrames(one, segs, planFrames(one, segs, [], [], CFG), { ...CFG, maxFrames: 4 });
    expect(sel.frames).toHaveLength(4);
    expect(sel.warnings[0]).toMatch(/exceed the cap/);
    const ids = new Set(sel.frames.map((f) => f.id));
    sel.segments.forEach((s) => s.frameIds.forEach((id) => expect(ids.has(id)).toBe(true)));
  });
});

// ------------------------------------------------------------ findings

const manifestFixture = (over: Partial<WalkthroughManifest> = {}): WalkthroughManifest => ({
  schemaVersion: 1,
  createdAt: "2026-01-01T00:00:00Z",
  source: { file: "rec.mp4", sha256: "abcdef0123456789", bytes: 1, durationMs: 20000, width: 640, height: 480, videoCodec: "h264", hasAudio: true },
  transcription: { engine: "whisper.cpp", model: "m.bin", language: "fr", status: "ok" },
  segments: [
    { id: "S001", startMs: 500, endMs: 3000, text: "Le bouton de connexion, il est trop petit !", sceneId: "C01", frameIds: ["F001", "F002"] },
    { id: "S002", startMs: 5000, endMs: 8000, text: "Cet écran est beaucoup trop lent.", sceneId: "C02", frameIds: ["F003"] },
    { id: "S003", startMs: 9000, endMs: 10000, text: "Voilà, c’est tout.", sceneId: "C02", frameIds: ["F003"] },
  ],
  scenes: [
    { id: "C01", startMs: 0, endMs: 4000, frameId: "F001" },
    { id: "C02", startMs: 4000, endMs: 20000, frameId: "F003" },
  ],
  frames: [
    { id: "F001", atMs: 600, file: "frames/F001-000000600.jpg", kinds: ["scene"], sceneId: "C01", segmentIds: ["S001"] },
    { id: "F002", atMs: 1750, file: "frames/F002-000001750.jpg", kinds: ["segment"], sceneId: "C01", segmentIds: ["S001"] },
    { id: "F003", atMs: 6500, file: "frames/F003-000006500.jpg", kinds: ["scene", "segment"], sceneId: "C02", segmentIds: ["S002", "S003"] },
  ],
  warnings: [],
  ...over,
});

const finding = (over: Partial<WalkthroughFinding> = {}): WalkthroughFinding => ({
  id: "WT-01",
  title: "Enlarge the login button",
  kind: "ux",
  severity: "major",
  screen: "Login",
  observed: "Button is tiny",
  expected: "Bigger button",
  expectedSource: "inferred",
  quote: "le bouton de connexion il est trop petit",
  segmentIds: ["S001"],
  frameIds: ["F002"],
  startMs: 500,
  endMs: 3000,
  acceptanceCriteria: ["Button is at least 44pt high"],
  confidence: "high",
  ...over,
});

const briefFixture = (over: Partial<WalkthroughBrief> = {}): WalkthroughBrief => ({
  title: "Acme iPad app — walkthrough feedback (2026-10-16)",
  app: "Acme",
  goal: "Make the login usable and the dashboard fast.",
  context: "iPad portrait; login and dashboard flows.",
  themes: [{ name: "Login", findingIds: ["WT-01"] }, { name: "Performance", findingIds: ["WT-02"] }],
  priorities: "Fix WT-02 first (blocker), then WT-01.",
  keep: [{ note: "Closing remark is fine", segmentIds: ["S003"] }],
  openQuestions: [{ question: "Which data volume?", recommended: "1k rows", findingIds: ["WT-02"] }],
  alsoNoticed: [{ note: "Dashboard icon looks misaligned", frameIds: ["F003"] }],
  outOfScope: ["Backend changes"],
  ...over,
});

const findingsFixture = (over: Partial<WalkthroughFindings> = {}): WalkthroughFindings => ({
  schemaVersion: 1,
  videoSha256: "abcdef0123456789",
  summary: "Two issues.",
  brief: briefFixture(),
  findings: [
    finding(),
    finding({
      id: "WT-02", title: "Speed up the dashboard", kind: "performance", severity: "blocker", screen: "Dashboard",
      quote: "Cet écran est beaucoup trop lent", segmentIds: ["S002"], frameIds: ["F003"], startMs: 5000, endMs: 8000,
      expectedSource: "stated", needsClarification: "Which data volume?",
    }),
  ],
  ignoredSegments: [{ segmentId: "S003", reason: "Closing remark" }],
  ...over,
});

describe("checkFindings", () => {
  test("valid findings pass (curly apostrophe / punctuation normalised)", () => {
    const r = checkFindings(manifestFixture(), findingsFixture());
    expect(r.reasons).toEqual([]);
    expect(r.ok).toBe(true);
    const r2 = checkFindings(manifestFixture(), findingsFixture({
      findings: [finding(), finding({ id: "WT-02", quote: "c'est tout", segmentIds: ["S003"], frameIds: ["F003"], startMs: 9000, endMs: 10000 }), finding({ id: "WT-03", quote: "« Cet écran est beaucoup trop lent »", segmentIds: ["S002"], frameIds: ["F003"], startMs: 5000, endMs: 8000 })],
      ignoredSegments: [],
      brief: briefFixture({ themes: [{ name: "All", findingIds: ["WT-01", "WT-02", "WT-03"] }], keep: [], openQuestions: [], alsoNoticed: [] }),
    }));
    expect(r2.reasons).toEqual([]);
  });

  const failing = (f: WalkthroughFindings, re: RegExp, m = manifestFixture()) => {
    const r = checkFindings(m, f);
    expect(r.ok).toBe(false);
    expect(r.reasons.join("\n")).toMatch(re);
  };

  test("sha mismatch / schemaVersion", () => {
    failing(findingsFixture({ videoSha256: "nope" }), /videoSha256/);
    failing({ ...findingsFixture(), schemaVersion: 2 as 1 }, /schemaVersion/);
  });
  test("unknown segment / frame ids", () => {
    failing(findingsFixture({ findings: [finding({ segmentIds: ["S099"] }), findingsFixture().findings[1]] }), /unknown segmentIds: S099/);
    failing(findingsFixture({ findings: [finding({ frameIds: ["F099"] }), findingsFixture().findings[1]] }), /unknown frameIds: F099/);
  });
  test("fake quote", () => {
    failing(findingsFixture({ findings: [finding({ quote: "this was never said" }), findingsFixture().findings[1]] }), /not a substring/);
  });
  test("quote from the wrong segment fails", () => {
    failing(findingsFixture({ findings: [finding({ quote: "trop lent" }), findingsFixture().findings[1]] }), /not a substring/);
  });
  test("uncovered segment is listed by id", () => {
    failing(findingsFixture({ ignoredSegments: [] }), /uncovered segments.*S003/);
  });
  test("ignored segment needs reason and valid id; cited+ignored is only a warning", () => {
    failing(findingsFixture({ ignoredSegments: [{ segmentId: "S003", reason: " " }] }), /reason must be non-empty/);
    failing(findingsFixture({ ignoredSegments: [{ segmentId: "S777", reason: "x" }] }), /unknown segmentId S777/);
    const r = checkFindings(manifestFixture(), findingsFixture({ ignoredSegments: [{ segmentId: "S003", reason: "x" }, { segmentId: "S001", reason: "dup" }] }));
    expect(r.ok).toBe(true);
    expect(r.warnings.join()).toMatch(/S001 is both cited/);
  });
  test("bad enums, id format, duplicate ids, long title, times, criteria", () => {
    const base = findingsFixture().findings;
    failing(findingsFixture({ findings: [finding({ kind: "oops" as any }), base[1]] }), /kind must be/);
    failing(findingsFixture({ findings: [finding({ severity: "huge" as any }), base[1]] }), /severity must be/);
    failing(findingsFixture({ findings: [finding({ id: "T-1" }), base[1]] }), /id must match/);
    failing(findingsFixture({ findings: [finding(), { ...base[1], id: "WT-01" }] }), /duplicate id/);
    failing(findingsFixture({ findings: [finding({ title: "x".repeat(101) }), base[1]] }), /max 100/);
    failing(findingsFixture({ findings: [finding({ startMs: 3000, endMs: 500 }), base[1]] }), /startMs < endMs/);
    failing(findingsFixture({ findings: [finding({ endMs: 99999 }), base[1]] }), /startMs < endMs/);
    failing(findingsFixture({ findings: [finding({ acceptanceCriteria: [" "] }), base[1]] }), /acceptanceCriteria/);
    failing(findingsFixture({ findings: [finding({ observed: "" }), base[1]] }), /observed/);
    failing(findingsFixture({ findings: [finding({ segmentIds: [], quote: "" }), base[1]] }), /at least one segment/);
  });
  test("warning when no cited frame is near the time range", () => {
    const r = checkFindings(manifestFixture(), findingsFixture({ findings: [finding({ frameIds: ["F003"] }), findingsFixture().findings[1]] }));
    expect(r.ok).toBe(true);
    expect(r.warnings.join()).toMatch(/WT-01: none of the cited frames/);
  });
  test("frames-only findings are allowed only when the manifest has no segments", () => {
    const empty = manifestFixture({
      segments: [],
      transcription: { engine: "whisper.cpp", model: "m", language: "unknown", status: "silent", reason: "silent" },
    });
    const f = findingsFixture({ findings: [finding({ segmentIds: [], quote: "" })], ignoredSegments: [], brief: briefFixture({ themes: [{ name: "Login", findingIds: ["WT-01"] }], keep: [], openQuestions: [], alsoNoticed: [] }) });
    expect(checkFindings(empty, f)).toMatchObject({ ok: true, reasons: [] });
    failing(findingsFixture({ findings: [finding({ segmentIds: [], quote: "invented" })], ignoredSegments: [], brief: f.brief }), /quote must be empty/, empty);
    failing(f, /at least one segment/); // same findings rejected when segments exist
  });
});

// ------------------------------------------------------------ render

describe("brief validation", () => {
  const run_ = (over: Partial<WalkthroughBrief>, m = manifestFixture()) => checkFindings(m, findingsFixture({ brief: briefFixture(over) }));
  const bad = (over: Partial<WalkthroughBrief>, re: RegExp, m = manifestFixture()) => {
    const r = run_(over, m);
    expect(r.ok).toBe(false);
    expect(r.reasons.join("\n")).toMatch(re);
  };
  test("valid brief passes without brief warnings", () => {
    const r = run_({});
    expect(r.reasons).toEqual([]);
    expect(r.warnings).toEqual([]);
  });
  test("missing brief, empty strings", () => {
    const f = findingsFixture() as any;
    delete f.brief;
    expect(checkFindings(manifestFixture(), f).reasons.join()).toMatch(/brief must be an object/);
    for (const key of ["title", "app", "goal", "context", "priorities"] as const) bad({ [key]: " " }, new RegExp(`${key} must be a non-empty`));
  });
  test("every finding must be themed; theme ids must exist", () => {
    bad({ themes: [{ name: "Login", findingIds: ["WT-01"] }] }, /missing from every theme: WT-02/);
    bad({ themes: [{ name: "All", findingIds: ["WT-01", "WT-02", "WT-77"] }] }, /unknown findingIds WT-77/);
    bad({ themes: [{ name: "", findingIds: ["WT-01", "WT-02"] }] }, /themes\[0\]/);
  });
  test("keep: unknown ids error, non-ignored segment warns, empty allowed only without segments", () => {
    bad({ keep: [{ note: "n", segmentIds: ["S404"] }] }, /unknown segmentIds S404/);
    bad({ keep: [{ note: "n", segmentIds: [] }] }, /at least one segment/);
    const r = run_({ keep: [{ note: "liked the intro", segmentIds: ["S001"] }] });
    expect(r.ok).toBe(true);
    expect(r.warnings.join()).toMatch(/S001 not listed in ignoredSegments/);
    const empty = manifestFixture({ segments: [], transcription: { engine: "whisper.cpp", model: "m", language: "unknown", status: "silent", reason: "x" } });
    const f = findingsFixture({
      findings: [finding({ segmentIds: [], quote: "" })], ignoredSegments: [],
      brief: briefFixture({ themes: [{ name: "Login", findingIds: ["WT-01"] }], keep: [{ note: "n", segmentIds: [] }], openQuestions: [], alsoNoticed: [] }),
    });
    expect(checkFindings(empty, f).reasons).toEqual([]);
  });
  test("openQuestions and alsoNoticed", () => {
    bad({ openQuestions: [{ question: "", recommended: "x", findingIds: [] }] }, /openQuestions\[0\]/);
    bad({ openQuestions: [{ question: "q", recommended: " ", findingIds: [] }] }, /openQuestions\[0\]/);
    bad({ openQuestions: [{ question: "q", recommended: "r", findingIds: ["WT-88"] }] }, /unknown findingIds WT-88/);
    expect(run_({ openQuestions: [{ question: "q", recommended: "r", findingIds: [] }] }).ok).toBe(true);
    bad({ alsoNoticed: [{ note: "n", frameIds: [] }] }, /at least one frame/);
    bad({ alsoNoticed: [{ note: "n", frameIds: ["F404"] }] }, /unknown frameIds F404/);
    bad({ outOfScope: [""] }, /outOfScope/);
  });
});

describe("renderBrief", () => {
  const order = (md: string, heads: string[]) => heads.map((h) => md.indexOf(h));
  test("section order, no images, frame links, themes by severity", () => {
    const md = renderBrief(manifestFixture(), findingsFixture());
    const idx = order(md, ["# Acme iPad app", "Source: rec.mp4", "## Goal", "## Context", "## Priorities", "## Work items", "## Keep as is", "## Decisions taken by default", "## Also noticed (not requested)", "## Out of scope", "## Evidence"]);
    expect(idx.every((i) => i >= 0)).toBe(true);
    expect([...idx].sort((a, b) => a - b)).toEqual(idx);
    expect(md).not.toContain("![");
    expect(md).toContain("1 blocker, 1 major");
    expect(md).toContain("[F002 @ 00:01.7](frames/F002-000001750.jpg)");
    expect(md.indexOf("### Performance")).toBeLessThan(md.indexOf("### Login")); // blocker theme first
    expect(md).toContain("**WT-02 · Speed up the dashboard** — performance, blocker, screen Dashboard, at 00:05.0");
    expect(md).toContain('Said: "Cet écran est beaucoup trop lent"');
    expect(md).toContain("Expected: Bigger button (inferred)");
    expect(md).not.toContain("Expected: Fast load (inferred)");
    expect(md).toContain("Clarify: Which data volume?");
    expect(md).toContain("- Button is at least 44pt high");
    expect(md).toContain('- Closing remark is fine — "Voilà, c’est tout."');
    expect(md).toContain("- Which data volume? → 1k rows (WT-02)");
    expect(md).toContain("- TASKS.md");
    expect(md).toContain("Quotes are verbatim Whisper output; screenshots show the state before changes.");
    expect(md).not.toContain("condensed.mp4");
    const withCondensed = renderBrief(manifestFixture({ condensed: { file: "condensed.mp4", durationMs: 9000, bytes: 1 } }), findingsFixture());
    expect(withCondensed).toContain("- condensed.mp4");
    expect(withCondensed).toContain("(condensed 00:09.0)");
  });
  test("a finding in several themes is rendered once, then 'see WT-xx'", () => {
    const f = findingsFixture({ brief: briefFixture({ themes: [{ name: "Login", findingIds: ["WT-01", "WT-02"] }, { name: "Polish", findingIds: ["WT-01"] }] }) });
    const md = renderBrief(manifestFixture(), f);
    expect(md.match(/\*\*WT-01 ·/g)).toHaveLength(1);
    expect(md).toContain("- see WT-01 (Enlarge the login button)");
  });
  test("severity ordering inside a theme: blocker first", () => {
    const f = findingsFixture({ brief: briefFixture({ themes: [{ name: "All", findingIds: ["WT-01", "WT-02"] }], keep: [], openQuestions: [], alsoNoticed: [] }) });
    const md = renderBrief(manifestFixture(), f);
    expect(md.indexOf("**WT-02")).toBeLessThan(md.indexOf("**WT-01"));
  });
  test("empty optional sections are omitted; Goal, Context, Work items stay", () => {
    const f = findingsFixture({ brief: briefFixture({ keep: [], openQuestions: [], alsoNoticed: [], outOfScope: [] }) });
    const md = renderBrief(manifestFixture(), f);
    for (const h of ["## Keep as is", "## Decisions taken by default", "## Also noticed", "## Out of scope"]) expect(md).not.toContain(h);
    for (const h of ["## Goal", "## Context", "## Work items", "## Evidence"]) expect(md).toContain(h);
    const none = renderBrief(manifestFixture(), findingsFixture({ findings: [], ignoredSegments: [], brief: briefFixture({ themes: [] }) }));
    expect(none).toContain("_No actionable findings._");
  });
});

describe("renderTasks / renderTimeline", () => {
  test("ordering and contents", () => {
    const md = renderTasks(manifestFixture(), findingsFixture());
    expect(md).toContain("# Walkthrough tasks — rec.mp4");
    expect(md).toContain("sha256 abcdef01");
    expect(md).toContain("| ID | Task | Kind | Severity | Screen | At |");
    // blocker (WT-02) before major (WT-01) in table and in detail sections
    expect(md.indexOf("| WT-02 |")).toBeLessThan(md.indexOf("| WT-01 |"));
    expect(md.indexOf("### WT-02")).toBeLessThan(md.indexOf("### WT-01"));
    expect(md).toContain("![WT-01](frames/F002-000001750.jpg)");
    expect(md).toContain("![WT-02](frames/F003-000006500.jpg)");
    expect(md).toContain("(inferred)");
    expect(md).toContain("  - [ ] Button is at least 44pt high");
    expect(md).toContain("> Cet écran est beaucoup trop lent");
    expect(md).toContain("**Needs clarification:** Which data volume?");
    expect(md).toContain("00:00.5–00:03.0 (S001)");
    expect(md).toMatch(/## Not actionable[\s\S]*S003 \[00:09\.0–00:10\.0\] "Voilà, c’est tout\." — Closing remark/);
  });
  test("severity ties sort by startMs", () => {
    const f = findingsFixture();
    f.findings = [finding({ id: "WT-05", startMs: 2000 }), finding({ id: "WT-04", startMs: 500 })];
    const md = renderTasks(manifestFixture(), f);
    expect(md.indexOf("| WT-04 |")).toBeLessThan(md.indexOf("| WT-05 |"));
  });
  test("timeline layout", () => {
    const md = renderTimeline(manifestFixture());
    expect(md).toContain("## C01 · 00:00.0–00:04.0 · frames/F001-000000600.jpg");
    expect(md).toContain('- S001 [00:00.5–00:03.0] "Le bouton de connexion, il est trop petit !" → F001, F002');
  });
  test("timeline shows cut stretches, condensed/proxy header, manual frames and why", () => {
    const m = manifestFixture({
      speech: { thresholdDb: -50, floorDb: -70, speechDb: -30, intervals: [], coreIntervals: [{ startMs: 0, endMs: 5000 }], keep: [{ fromMs: 0, toMs: 4000, condensedAtMs: 0 }, { fromMs: 14000, toMs: 20000, condensedAtMs: 4000 }], cutMs: 10000 },
      condensed: { file: "condensed.mp4", durationMs: 10000, bytes: 1 },
      proxy: { file: "proxy.mp4", width: 1600, height: 800, fps: 30, bytes: 2097152 },
      droppedSegments: [{ startMs: 1, endMs: 2, text: "Thanks for watching", reason: "known Whisper boilerplate" }],
    });
    m.source.bytes = 10485760;
    const md = renderTimeline(m);
    expect(md).toContain("- ⏭ 00:04.0–00:14.0 silent (cut, 10.0 s)");
    expect(md).toContain("original 00:20.0 → condensed 00:10.0");
    expect(md).toContain("speech 25%");
    expect(md).toContain("Proxy 1600x800@30fps 2.0 MB vs original 10.0 MB");
    expect(md).toContain("1 hallucinated segment(s) dropped");
    expect(md.indexOf("## C02")).toBeLessThan(md.indexOf("⏭"));
  });
  test("fmtTime", () => {
    expect(fmtTime(0)).toBe("00:00.0");
    expect(fmtTime(62_540)).toBe("01:02.5");
  });
});

// ------------------------------------------------------------ integration

const have = (cmd: string) => Bun.which(cmd) !== null;
const sayHasThomas = have("say") && Bun.spawnSync(["say", "-v", "?"]).stdout.toString().includes("Thomas");
const whisper = resolveWhisper({}, { whisperModel: "ggml-large-v3-turbo-q5_0.bin" });
const canRun = have("ffmpeg") && have("ffprobe") && sayHasThomas && !!whisper.bin && !!process.env.WHISPER_MODEL && !!whisper.model;

describe.skipIf(!canRun)("walkthrough integration (ffmpeg + whisper + say)", () => {
  test("proxy, speech map, condensed clip, remap, smart frames, check, render", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      const sh = (argv: string[]) => {
        const p = Bun.spawnSync(argv);
        if (p.exitCode !== 0) throw new Error(`${argv[0]} failed: ${p.stderr.toString().slice(-300)}`);
      };
      sh(["say", "-v", "Thomas", "-o", join(dir, "a.aiff"), "Le bouton de connexion est trop petit"]);
      sh(["say", "-v", "Thomas", "-o", join(dir, "b.aiff"), "Cet écran est beaucoup trop lent"]);
      const video = join(dir, "rec.mp4");
      // red 0-5 (speech at 0.5 s), silent navigation white/black/yellow 5-14 (luma differs: scene scores are luma-based), blue 14-18 (speech at 15 s)
      const colors = [["red", 5], ["white", 3], ["black", 3], ["yellow", 3], ["blue", 4]] as const;
      sh([
        "ffmpeg", "-y", "-hide_banner", "-v", "error",
        ...colors.flatMap(([c, d]) => ["-f", "lavfi", "-i", `color=c=${c}:s=2400x1200:d=${d}:r=25`]),
        "-i", join(dir, "a.aiff"), "-i", join(dir, "b.aiff"),
        "-filter_complex",
        "[0:v][1:v][2:v][3:v][4:v]concat=n=5:v=1:a=0,format=yuv420p[v];[5:a]aresample=44100,adelay=500:all=1[x];[6:a]aresample=44100,adelay=15000:all=1[y];[x][y]amix=inputs=2:normalize=0,apad=whole_dur=18[a]",
        "-map", "[v]", "-map", "[a]", "-t", "18", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", video,
      ]);

      const result = await extractWalkthrough(video, { language: "auto", engine: "local" });
      expect(result.reasons).toEqual([]);
      expect(result.ok).toBe(true);
      const m = result.manifest!;
      expect(m.transcription.status).toBe("ok");
      expect(m.transcription.language).toBe("fr");

      // proxy: long edge capped, original untouched, identity hash from the original
      expect(existsSync(join(result.bundleDir, "proxy.mp4"))).toBe(true);
      expect(Math.max(m.proxy!.width, m.proxy!.height)).toBeLessThanOrEqual(1600);
      expect(m.proxy!.width).toBe(1600);
      expect(m.source.path).toBe(video);

      // speech map + condensed clip
      expect(m.speech!.keep.length).toBe(2);
      expect(m.speech!.cutMs).toBeGreaterThan(8000);
      expect(m.condensed!.durationMs).toBeLessThan(m.source.durationMs);
      expect(existsSync(join(result.bundleDir, "condensed.mp4"))).toBe(true);
      expect(existsSync(join(result.bundleDir, "windows", "w01.flac.json"))).toBe(true);
      expect(Object.keys(m.timingsMs!)).toEqual(expect.arrayContaining(["proxy", "whisper", "score", "frames", "total"]));

      // segments remapped to original time
      const s1 = m.segments.find((s) => s.text.toLowerCase().includes("bouton"))!;
      const s2 = m.segments.find((s) => s.text.toLowerCase().includes("lent"))!;
      expect(Math.abs(s1.startMs - 500)).toBeLessThan(400 + 300); // TTS leading silence
      expect(Math.abs(s2.startMs - 15000)).toBeLessThan(400 + 300);
      expect(s2.startMs).toBeGreaterThan(14000);

      // scenes and frames: cuts near 5/8/11/14, no frame on a cut, all stable
      expect(m.scenes.length).toBe(5);
      [5000, 8000, 11000, 14000].forEach((t, i) => expect(Math.abs(m.scenes[i + 1].startMs - t)).toBeLessThanOrEqual(400));
      for (const f of m.frames) {
        expect(f.score!).toBeLessThan(0.1);
        for (const sc of m.scenes.slice(1)) expect(Math.abs(f.atMs - sc.startMs)).toBeGreaterThanOrEqual(200);
        expect(existsSync(join(result.bundleDir, f.file))).toBe(true);
      }
      expect(m.frames.some((f) => f.atMs > 5000 && f.atMs < 14000)).toBe(true); // silent navigation context frames
      for (const f of ["manifest.json", "audio.wav", "TIMELINE.md"]) expect(existsSync(join(result.bundleDir, f))).toBe(true);
      expect(await Bun.file(join(result.bundleDir, "TIMELINE.md")).text()).toContain("⏭");

      const mk = (id: string, s: typeof s1, title: string): WalkthroughFinding => ({
        ...finding({ id, title }),
        quote: s.text,
        segmentIds: [s.id],
        frameIds: [s.frameIds[0]],
        startMs: s.startMs,
        endMs: Math.min(s.endMs, m.source.durationMs),
      });
      const findings: WalkthroughFindings = {
        schemaVersion: 1,
        videoSha256: m.source.sha256,
        summary: "Synthetic.",
        brief: briefFixture({
          themes: [{ name: "All", findingIds: ["WT-01", "WT-02"] }],
          keep: [],
          openQuestions: [],
          alsoNoticed: [{ note: "Navigation screens are flat colors", frameIds: [m.frames[1].id] }],
        }),
        findings: [mk("WT-01", s1, "Enlarge the login button"), mk("WT-02", s2, "Speed up the screen")],
        ignoredSegments: m.segments.filter((s) => s !== s1 && s !== s2).map((s) => ({ segmentId: s.id, reason: "noise" })),
      };
      writeFileSync(join(result.bundleDir, "findings.json"), JSON.stringify(findings));
      expect(checkFindings(m, findings)).toMatchObject({ ok: true, reasons: [] });
      expect(await main(["check", result.bundleDir])).toBe(0);
      expect(await main(["render", result.bundleDir])).toBe(0);
      const tasks = await Bun.file(join(result.bundleDir, "TASKS.md")).text();
      expect(tasks).toContain("WT-01");
      expect(tasks).toMatch(/!\[WT-02\]\(frames\/F\d+-\d+\.jpg\)/);
      const brief = await Bun.file(join(result.bundleDir, "BRIEF.md")).text();
      expect(brief).toContain("## Work items");
      expect(brief).toMatch(/\[F\d+ @ \d\d:\d\d\.\d\]\(frames\/F\d+-\d+\.jpg\)/);
      expect(brief).not.toContain("![");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 400_000);
});

describe("extractWalkthrough failure paths", () => {
  test("missing video is ok:false, no throw", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      const r = await extractWalkthrough(join(dir, "nope.mp4"), { outDir: join(dir, "out") });
      expect(r.ok).toBe(false);
      expect(r.reasons[0]).toMatch(/not found/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
  test("CLI check reports missing bundle files", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      mkdirSync(join(dir, "b"));
      expect(await main(["check", join(dir, "b")])).toBe(1);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("parseTimeArg", () => {
  test("formats", () => {
    expect(parseTimeArg("00:01.5")).toBe(1500);
    expect(parseTimeArg("1:02.25")).toBe(62250);
    expect(parseTimeArg("1:00:01")).toBe(3601000);
    expect(parseTimeArg("5.2")).toBe(5200);
    expect(parseTimeArg("7")).toBe(7000);
    expect(parseTimeArg("5200ms")).toBe(5200);
    expect(parseTimeArg("abc")).toBeUndefined();
    expect(parseTimeArg("")).toBeUndefined();
    expect(parseTimeArg("1:2:3:4")).toBeUndefined();
  });
});

describe.skipIf(!(have("ffmpeg") && have("ffprobe")))("addFrames (silent video, no whisper needed)", () => {
  test("adds stable M### frames, dedupes, rejects sha mismatch, check accepts them", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      const video = join(dir, "rec.mp4");
      const mk = Bun.spawnSync([
        "ffmpeg", "-y", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=320x240:d=4:r=25", "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=4:r=25",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v]", "-map", "[v]", "-c:v", "libx264", video,
      ]);
      expect(mk.exitCode).toBe(0);
      const out = join(dir, "bundle");
      const ex = await extractWalkthrough(video, { outDir: out });
      expect(ex.reasons).toEqual([]);
      const before = ex.manifest!;
      expect(before.source.path).toBe(video);
      const frameCount = before.frames.length;
      const firstId = before.frames[0].id;

      const r = await addFrames(out, [1500, 5200, 1600, 99999]);
      expect(r.reasons).toEqual([]);
      expect(r.ok).toBe(true);
      expect(r.frames.map((f) => f.id)).toEqual(["M001", "M002", "M001", "M003"]);
      for (const f of r.frames) expect(existsSync(join(out, f.file))).toBe(true);
      const m = JSON.parse(await Bun.file(join(out, "manifest.json")).text()) as WalkthroughManifest;
      expect(m.frames).toHaveLength(frameCount + 3);
      expect(m.frames.some((f) => f.id === firstId)).toBe(true); // existing ids stable
      const m1 = m.frames.find((f) => f.id === "M001")!;
      expect(m1).toMatchObject({ kinds: ["manual"], sceneId: "C01", atMs: 1500 });
      expect(m.frames.find((f) => f.id === "M002")!.sceneId).toBe("C02");
      expect(m.frames.find((f) => f.id === "M003")!.atMs).toBeLessThan(m.source.durationMs);
      expect(m.frames.map((f) => f.atMs)).toEqual([...m.frames.map((f) => f.atMs)].sort((a, b) => a - b));
      expect(await Bun.file(join(out, "TIMELINE.md")).text()).toContain("M001 (manual frame)");

      const f: WalkthroughFindings = {
        schemaVersion: 1,
        videoSha256: m.source.sha256,
        summary: "s",
        brief: briefFixture({ themes: [{ name: "x", findingIds: ["WT-01"] }], keep: [], openQuestions: [], alsoNoticed: [] }),
        findings: [finding({ segmentIds: [], quote: "", frameIds: ["M001"], startMs: 1000, endMs: 2000 })],
        ignoredSegments: [],
      };
      expect(checkFindings(m, f)).toMatchObject({ ok: true, reasons: [] });
      expect(checkFindings(m, { ...f, findings: [finding({ segmentIds: [], quote: "", frameIds: ["M099"] })] }).ok).toBe(false);

      // sha mismatch is rejected and extracts nothing
      const other = join(dir, "other.mp4");
      writeFileSync(other, "not the same video");
      const bad = await addFrames(out, [3000], other);
      expect(bad.ok).toBe(false);
      expect(bad.reasons[0]).toMatch(/sha256/);
      const after = JSON.parse(await Bun.file(join(out, "manifest.json")).text()) as WalkthroughManifest;
      expect(after.frames).toHaveLength(frameCount + 3);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 120_000);
});

// ------------------------------------------------------------ transcribers, two-phase, determinism, cache

describe("language and quality helpers", () => {
  test("normalizeLanguage maps names to ISO-639-1", () => {
    expect(normalizeLanguage("French")).toBe("fr");
    expect(normalizeLanguage("english")).toBe("en");
    expect(normalizeLanguage("fr")).toBe("fr");
    expect(normalizeLanguage("Klingon")).toBe("unknown");
    expect(normalizeLanguage(undefined, "en")).toBe("en");
  });
  test("compression ratio and no-speech gates", () => {
    const r = filterByQuality([
      { startMs: 0, endMs: 1, text: "fine", compressionRatio: 1.2, noSpeechProb: 0.1, avgLogprob: -0.2 },
      { startMs: 1, endMs: 2, text: "loop loop loop", compressionRatio: 3.1 },
      { startMs: 2, endMs: 3, text: "ghost", noSpeechProb: 0.9, avgLogprob: -1.5 },
      { startMs: 3, endMs: 4, text: "quiet but real", noSpeechProb: 0.9, avgLogprob: -0.3 },
      { startMs: 4, endMs: 5, text: "no stats" },
    ]);
    expect(r.kept.map((x) => x.text)).toEqual(["fine", "quiet but real", "no stats"]);
    expect(r.dropped.map((d) => d.reason.split(" ")[0] + " " + d.reason.split(" ")[1])).toEqual(["repetition loop", "no speech"]);
  });
  test("planWindows splits long keep windows at speech pauses", () => {
    const keep = [{ fromMs: 0, toMs: 1_500_000 }, { fromMs: 1_600_000, toMs: 1_650_000 }];
    const core = Array.from({ length: 100 }, (_, i) => ({ startMs: i * 15_000, endMs: i * 15_000 + 12_000 })); // 3 s pauses
    const w = planWindows(keep, core, 600_000);
    expect(w.length).toBe(5); // 4 parts + the short window
    expect(w[0].fromMs).toBe(0);
    expect(w[3].toMs).toBe(1_500_000);
    w.slice(0, 3).forEach((x) => expect(core.some((c) => Math.abs((c.endMs + 1500) - x.toMs) < 50)).toBe(true)); // cut in the middle of a pause
    expect(w.every((x) => x.toMs - x.fromMs <= 600_000)).toBe(true);
    expect(planWindows([{ fromMs: 0, toMs: 100 }], [], 600_000)).toEqual([{ fromMs: 0, toMs: 100 }]);
  });
});

/** Fake Groq endpoint: records requests, answers from a script. */
const fakeGroq = (script: (n: number, form: FormData, req: Request) => Response | Promise<Response>) => {
  const seen: { form: FormData; headers: Headers }[] = [];
  const server = Bun.serve({
    port: 0,
    fetch: async (req) => {
      const form = await req.formData();
      seen.push({ form, headers: req.headers });
      return script(seen.length, form, req);
    },
  });
  return { seen, url: `http://localhost:${server.port}/openai/v1/audio/transcriptions`, stop: () => server.stop(true) };
};
const groqBody = (segments: unknown[], language = "French") => Response.json({ task: "transcribe", language, duration: 10, text: "", segments });
const SECRET = "FAKETESTSECRET_do_not_leak_0123456789";

const withKey = async <T>(fn: () => Promise<T>): Promise<T> => {
  const prev = process.env.GROQ_API_KEY;
  process.env.GROQ_API_KEY = SECRET;
  try {
    return await fn();
  } finally {
    if (prev === undefined) delete process.env.GROQ_API_KEY;
    else process.env.GROQ_API_KEY = prev;
  }
};

const flacWindow = (dir: string, id = "w01", offsetMs = 10_000, seconds = 3): TranscribeWindow => {
  const audioPath = join(dir, `${id}.flac`);
  const p = Bun.spawnSync(["ffmpeg", "-y", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", `sine=f=220:d=${seconds}`, "-ac", "1", "-ar", "16000", "-c:a", "flac", audioPath]);
  if (p.exitCode !== 0) throw new Error("ffmpeg failed");
  return { id, audioPath, offsetMs, durationMs: seconds * 1000 };
};

describe.skipIf(!have("ffmpeg"))("groq transcriber against a fake server", () => {
  test("multipart fields, window offset, language normalization", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq(() => groqBody([{ id: 0, start: 0.5, end: 2.0, text: " Le bouton est petit.", avg_logprob: -0.1, compression_ratio: 1.1, no_speech_prob: 0.01 }, { id: 1, start: 2.0, end: 9, text: "  ", avg_logprob: -0.1, compression_ratio: 1, no_speech_prob: 0 }]));
    try {
      const r = await withKey(() =>
        groqTranscriber({ endpoint: srv.url }).transcribe([flacWindow(dir)], { language: "auto", prompt: "x".repeat(2000) }),
      );
      expect(r.reasons).toEqual([]);
      expect(r.ok).toBe(true);
      expect(r.language).toBe("fr");
      expect(r.segments).toEqual([{ startMs: 10_500, endMs: 12_000, text: "Le bouton est petit.", noSpeechProb: 0.01, compressionRatio: 1.1, avgLogprob: -0.1 }]);
      const { form, headers } = srv.seen[0];
      expect(headers.get("authorization")).toBe(`Bearer ${SECRET}`);
      expect(form.get("model")).toBe("whisper-large-v3");
      expect(form.get("response_format")).toBe("verbose_json");
      expect(form.getAll("timestamp_granularities[]")).toEqual(["segment"]);
      expect(form.get("temperature")).toBe("0");
      expect(form.has("language")).toBe(false); // auto => omitted
      expect((form.get("prompt") as string).length).toBe(800);
      expect((form.get("file") as File).type).toContain("flac");
      const r2 = await withKey(() => groqTranscriber({ endpoint: srv.url }).transcribe([flacWindow(dir)], { language: "en" }));
      expect(r2.ok).toBe(true);
      expect(srv.seen[1].form.get("language")).toBe("en");
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("language auto: detect on the longest window, pin it for the others", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq(() => groqBody([{ start: 0, end: 1, text: "hello", avg_logprob: -0.1, compression_ratio: 1, no_speech_prob: 0 }], "english"));
    try {
      const wins = [flacWindow(dir, "w01", 0, 2), flacWindow(dir, "w02", 5000, 4), flacWindow(dir, "w03", 12000, 1)];
      const r = await withKey(() => groqTranscriber({ endpoint: srv.url }).transcribe(wins, { language: "auto" }));
      expect(r.ok).toBe(true);
      expect(r.language).toBe("en");
      const langs = srv.seen.map((x) => [(x.form.get("file") as File).name, x.form.get("language")]);
      expect(langs[0]).toEqual(["w02.flac", null]); // longest first, unpinned
      expect(langs.slice(1).map((x) => x[1])).toEqual(["en", "en"]);
      expect(r.segments.map((x) => x.startMs).sort((a, b) => a - b)).toEqual([0, 5000, 12000]);
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("429 with retry-after then success", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq((n) => (n === 1 ? new Response("slow down", { status: 429, headers: { "retry-after": "1" } }) : groqBody([{ start: 0, end: 1, text: "ok", avg_logprob: -0.1, compression_ratio: 1, no_speech_prob: 0 }], "english")));
    try {
      const t0 = Date.now();
      const r = await withKey(() => groqTranscriber({ endpoint: srv.url, backoffMs: 1 }).transcribe([flacWindow(dir)], { language: "auto" }));
      expect(r.ok).toBe(true);
      expect(r.language).toBe("en");
      expect(srv.seen.length).toBe(2);
      expect(Date.now() - t0).toBeGreaterThanOrEqual(900); // honoured retry-after: 1
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("persistent 500 fails after retries and falls back to the next engine with a recorded reason", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq(() => new Response(`boom ${SECRET}`, { status: 500 }));
    const local: Transcriber = {
      engine: "whisper.cpp", model: "fake.bin", remote: false,
      transcribe: async (w) => ({ ok: true, reasons: [], language: "fr", segments: [{ startMs: w[0].offsetMs, endMs: w[0].offsetMs + 500, text: "local text" }] }),
    };
    try {
      const r = await withKey(() => transcribeWithFallback([groqTranscriber({ endpoint: srv.url, backoffMs: 1 }), local], [flacWindow(dir)], { language: "auto" }));
      expect(srv.seen.length).toBe(4); // 1 try + 3 retries
      expect(r.ok).toBe(true);
      expect(r.engine).toBe("whisper.cpp");
      expect(r.fallbackFrom).toBe("groq");
      expect(r.fallbackReason).toMatch(/HTTP 500/);
      expect(JSON.stringify(r)).not.toContain(SECRET);
      const both = await withKey(() => transcribeWithFallback([groqTranscriber({ endpoint: srv.url, backoffMs: 1 }), { ...local, transcribe: async () => ({ ok: false, reasons: ["no model"], language: "auto", segments: [] }) }], [flacWindow(dir)], { language: "auto" }));
      expect(both.ok).toBe(false);
      expect(JSON.stringify(both)).not.toContain(SECRET);
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  }, 30_000);

  test("401 is not retried and never echoes the key; missing key fails cleanly", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq(() => new Response(JSON.stringify({ error: { message: `Invalid API Key ${SECRET}` } }), { status: 401 }));
    try {
      const r = await withKey(() => groqTranscriber({ endpoint: srv.url }).transcribe([flacWindow(dir)], { language: "auto" }));
      expect(r.ok).toBe(false);
      expect(srv.seen.length).toBe(1);
      expect(r.reasons.join()).toMatch(/HTTP 401/);
      expect(JSON.stringify(r)).not.toContain(SECRET);
      const prev = process.env.GROQ_API_KEY;
      delete process.env.GROQ_API_KEY;
      try {
        expect((await groqTranscriber({ endpoint: srv.url }).transcribe([flacWindow(dir)], { language: "auto" })).reasons[0]).toMatch(/GROQ_API_KEY/);
      } finally {
        if (prev !== undefined) process.env.GROQ_API_KEY = prev;
      }
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("engine selection precedence", async () => {
    const fake: Transcriber = { engine: "whisper.cpp", model: "m", remote: false, transcribe: async () => ({ ok: true, reasons: [], language: "en", segments: [] }) };
    expect(buildTranscriberChain({ transcriber: fake }).chain).toEqual([fake]);
    await withKey(async () => {
      expect(buildTranscriberChain({ engine: "groq" }).chain[0].engine).toBe("groq");
      expect(buildTranscriberChain({}).chain[0].engine).toBe("groq"); // auto + key
      expect(buildTranscriberChain({ engine: "local" }).chain.every((t) => t.engine === "whisper.cpp")).toBe(true);
      const prev = process.env.WALKTHROUGH_TRANSCRIBE;
      process.env.WALKTHROUGH_TRANSCRIBE = "local";
      try {
        expect(buildTranscriberChain({}).chain.every((t) => t.engine === "whisper.cpp")).toBe(true); // env beats auto
        expect(buildTranscriberChain({ engine: "groq" }).chain[0].engine).toBe("groq"); // option beats env
      } finally {
        if (prev === undefined) delete process.env.WALKTHROUGH_TRANSCRIBE;
        else process.env.WALKTHROUGH_TRANSCRIBE = prev;
      }
    });
    const prev = process.env.GROQ_API_KEY;
    delete process.env.GROQ_API_KEY;
    try {
      expect(buildTranscriberChain({}).chain.some((t) => t.engine === "groq")).toBe(false); // auto without key
    } finally {
      if (prev !== undefined) process.env.GROQ_API_KEY = prev;
    }
  });
});

// A tone is "speech" for the speech map; the fake transcriber supplies the words.
const makeToneVideo = (dir: string): string => {
  const video = join(dir, "tone.mp4");
  const p = Bun.spawnSync([
    "ffmpeg", "-y", "-hide_banner", "-v", "error",
    "-f", "lavfi", "-i", "color=c=red:s=640x360:d=4:r=25", "-f", "lavfi", "-i", "color=c=blue:s=640x360:d=4:r=25",
    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v];sine=f=220:d=3,volume=0.3,aresample=16000[a1];anullsrc=r=16000:cl=mono:d=5[a0];[a1][a0]concat=n=2:v=0:a=1[a]",
    "-map", "[v]", "-map", "[a]", "-t", "8", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", video,
  ]);
  if (p.exitCode !== 0) throw new Error(`ffmpeg failed: ${p.stderr.toString().slice(-300)}`);
  return video;
};
const fakeTranscriber = (remote = false): Transcriber => ({
  engine: remote ? "groq" : "whisper.cpp",
  model: remote ? "whisper-large-v3" : "fake.bin",
  remote,
  transcribe: async (windows) => ({
    ok: true, reasons: [], language: "en",
    segments: [{ startMs: windows[0].offsetMs + 300, endMs: windows[0].offsetMs + 2800, text: "The button is far too small" }],
  }),
});

describe.skipIf(!have("ffmpeg") || !have("ffprobe"))("two-phase extract, contentKey, disclosure, triage cache", () => {
  test("one-shot twice gives the same contentKey; two-phase equals one-shot; toolchain and disclosure recorded", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      const video = makeToneVideo(dir);
      const a = await extractWalkthrough(video, { outDir: join(dir, "a"), transcriber: fakeTranscriber(true) });
      expect(a.reasons).toEqual([]);
      const b = await extractWalkthrough(video, { outDir: join(dir, "b"), transcriber: fakeTranscriber(true) });
      expect(a.manifest!.contentKey).toMatch(/^[0-9a-f]{64}$/);
      expect(b.manifest!.contentKey).toBe(a.manifest!.contentKey);
      expect(a.manifest!.segments.map((s) => s.text)).toEqual(["The button is far too small"]);
      expect(a.manifest!.transcription).toMatchObject({ engine: "groq", model: "whisper-large-v3", remote: true, disclosure: "audio windows sent to api.groq.com" });
      expect(a.manifest!.toolchain).toMatchObject({ extractorVersion: EXTRACTOR_VERSION, groqModel: "whisper-large-v3" });
      expect(a.manifest!.toolchain!.ffmpeg).toMatch(/ffmpeg/);
      expect(a.manifest!.toolchain!.configSha256).toMatch(/^[0-9a-f]{64}$/);
      expect(await Bun.file(join(dir, "a", "TIMELINE.md")).text()).toMatch(/Engine: groq whisper-large-v3 \(remote: audio windows sent to api\.groq\.com\)/);

      // different engine => different key
      const c = await extractWalkthrough(video, { outDir: join(dir, "c"), transcriber: fakeTranscriber(false) });
      expect(c.manifest!.contentKey).not.toBe(a.manifest!.contentKey);

      // two phases
      const audio = await extractWalkthrough(video, { outDir: join(dir, "t"), phase: "audio" });
      expect(audio.reasons).toEqual([]);
      expect(audio.manifest!.phase).toBe("audio");
      expect(audio.windows!.length).toBe(1);
      expect(existsSync(join(dir, "t", audio.windows![0].file))).toBe(true);
      expect(existsSync(join(dir, "t", "windows.json"))).toBe(true);
      expect(existsSync(join(dir, "t", "proxy.mp4"))).toBe(false); // nothing but audio work before the network step
      const tw: TranscribeWindow[] = audio.windows!.map((w) => ({ id: w.id, audioPath: join(dir, "t", w.file), offsetMs: w.offsetMs, durationMs: w.durationMs }));
      const transcript = await transcribeWithFallback([fakeTranscriber(true)], tw, { language: "auto" });
      const fin = await extractWalkthrough(video, { outDir: join(dir, "t"), phase: "finish", transcript });
      expect(fin.reasons).toEqual([]);
      expect(fin.manifest!.phase).toBeUndefined();
      expect(fin.manifest!.contentKey).toBe(a.manifest!.contentKey);
      // finish refuses a different video
      const other = join(dir, "other.mp4");
      writeFileSync(other, "nope");
      expect((await extractWalkthrough(other, { outDir: join(dir, "t"), phase: "finish", transcript })).ok).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("triage cache: store, restore (hit), miss on other skill sha / model, refuse invalid findings, mode 600", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const prevCache = process.env.XDG_CACHE_HOME;
    process.env.XDG_CACHE_HOME = join(dir, "cache");
    try {
      const video = makeToneVideo(dir);
      const a = await extractWalkthrough(video, { outDir: join(dir, "a"), transcriber: fakeTranscriber() });
      const b = await extractWalkthrough(video, { outDir: join(dir, "b"), transcriber: fakeTranscriber() });
      const m = a.manifest!;
      const s1 = m.segments[0];
      const findings: WalkthroughFindings = {
        schemaVersion: 1, videoSha256: m.source.sha256, summary: "s",
        brief: briefFixture({ themes: [{ name: "x", findingIds: ["WT-01"] }], keep: [], openQuestions: [], alsoNoticed: [] }),
        findings: [{ ...finding(), quote: s1.text, segmentIds: [s1.id], frameIds: [s1.frameIds[0]], startMs: s1.startMs, endMs: s1.endMs }],
        ignoredSegments: [],
      };
      expect(triageCacheKey(m, "skillA", "model-x")).not.toBe(triageCacheKey(m, "skillB", "model-x"));
      expect(triageCacheKey(m, "skillA", "model-x")).not.toBe(triageCacheKey(m, "skillA", "model-y"));

      // invalid findings are never cached
      writeFileSync(join(dir, "a", "findings.json"), JSON.stringify({ ...findings, videoSha256: "bad" }));
      expect((await storeFindings(join(dir, "a"), "model-x", { skillSha256: "skillA" })).ok).toBe(false);

      writeFileSync(join(dir, "a", "findings.json"), JSON.stringify(findings));
      const stored = await storeFindings(join(dir, "a"), "model-x", { skillSha256: "skillA" });
      expect(stored.reasons).toEqual([]);
      expect(stored.ok).toBe(true);
      expect(statSync(stored.path!).mode & 0o777).toBe(0o600);

      // same content (second extraction) restores
      const hit = await restoreFindings(join(dir, "b"), "model-x", { skillSha256: "skillA" });
      expect(hit).toMatchObject({ hit: true, ok: true });
      expect(JSON.parse(readFileSync(join(dir, "b", "findings.json"), "utf8")).videoSha256).toBe(m.source.sha256);
      rmSync(join(dir, "b", "findings.json"));
      expect((await restoreFindings(join(dir, "b"), "model-x", { skillSha256: "skillB" })).hit).toBe(false);
      expect((await restoreFindings(join(dir, "b"), "model-y", { skillSha256: "skillA" })).hit).toBe(false);
      expect(existsSync(join(dir, "b", "findings.json"))).toBe(false);
    } finally {
      if (prevCache === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = prevCache;
      rmSync(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("the Groq key never reaches the manifest, bundle files, child env, or CLI output", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    const srv = fakeGroq(() => groqBody([{ start: 0.3, end: 2.8, text: "The button is far too small", avg_logprob: -0.1, compression_ratio: 1, no_speech_prob: 0.01 }], "english"));
    try {
      const video = makeToneVideo(dir);
      const r = await withKey(() => extractWalkthrough(video, { outDir: join(dir, "a"), transcriber: groqTranscriber({ endpoint: srv.url }) }));
      expect(r.reasons).toEqual([]);
      expect(r.manifest!.transcription.remote).toBe(true);
      expect(srv.seen[0].headers.get("authorization")).toBe(`Bearer ${SECRET}`);
      const grep = (root: string): string[] =>
        readdirSync(root, { withFileTypes: true }).flatMap((e) => {
          const p = join(root, e.name);
          if (e.isDirectory()) return grep(p);
          return /\.(json|md|txt)$/.test(e.name) && readFileSync(p, "utf8").includes(SECRET) ? [p] : [];
        });
      expect(grep(join(dir, "a"))).toEqual([]);
      expect(JSON.stringify(r)).not.toContain(SECRET);
      // CLI against the real endpoint with a bogus key: fails (401 or offline), must not echo the key in any output
      const proc = Bun.spawnSync(["bun", "run", join(import.meta.dir, "..", "scripts", "video-feedback.ts"), "extract", video, "--out", join(dir, "cli"), "--engine", "groq"], {
        env: { ...process.env, GROQ_API_KEY: SECRET },
      });
      const out = proc.stdout.toString() + proc.stderr.toString();
      expect(out).not.toContain(SECRET);
      expect(grep(join(dir, "cli"))).toEqual([]);
    } finally {
      srv.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  }, 180_000);

  test("canonicalJson sorts keys", () => {
    expect(canonicalJson({ b: 1, a: { d: [2, { z: 1, y: 2 }], c: 3 } })).toBe('{"a":{"c":3,"d":[2,{"y":2,"z":1}]},"b":1}');
  });
});

describe.skipIf(!canRun)("local engine determinism (whisper.cpp)", () => {
  test("two local extractions of the same video share a contentKey", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      const sh = (argv: string[]) => {
        const p = Bun.spawnSync(argv);
        if (p.exitCode !== 0) throw new Error(`${argv[0]} failed`);
      };
      sh(["say", "-v", "Thomas", "-o", join(dir, "a.aiff"), "Le bouton de connexion est trop petit"]);
      const video = join(dir, "d.mp4");
      sh(["ffmpeg", "-y", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=640x360:d=4:r=25", "-f", "lavfi", "-i", "color=c=blue:s=640x360:d=4:r=25", "-i", join(dir, "a.aiff"),
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v];[2:a]aresample=16000,adelay=500:all=1,apad=whole_dur=8[a]", "-map", "[v]", "-map", "[a]", "-t", "8", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", video]);
      const a = await extractWalkthrough(video, { outDir: join(dir, "a"), engine: "local" });
      const b = await extractWalkthrough(video, { outDir: join(dir, "b"), engine: "local" });
      expect(a.reasons).toEqual([]);
      expect(a.manifest!.transcription.engine).toBe("whisper.cpp");
      expect(a.manifest!.toolchain!.modelSha256).toMatch(/^[0-9a-f]{64}$/);
      expect(a.manifest!.toolchain!.whisperCpp).toMatch(/whisper/);
      expect(b.manifest!.contentKey).toBe(a.manifest!.contentKey);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 300_000);
});

describe.skipIf(!process.env.GROQ_API_KEY || !have("ffmpeg") || !sayHasThomas)("REAL Groq call", () => {
  test("transcribes a short French clip, language normalized, segments in window time", async () => {
    const dir = mkdtempSync(join(tmpdir(), "walkthrough-"));
    try {
      Bun.spawnSync(["say", "-v", "Thomas", "-o", join(dir, "g.aiff"), "Le bouton de connexion est trop petit. Cet écran est beaucoup trop lent."]);
      const flac = join(dir, "w01.flac");
      expect(Bun.spawnSync(["ffmpeg", "-y", "-hide_banner", "-v", "error", "-i", join(dir, "g.aiff"), "-ac", "1", "-ar", "16000", "-c:a", "flac", flac]).exitCode).toBe(0);
      const r = await groqTranscriber().transcribe([{ id: "w01", audioPath: flac, offsetMs: 5000, durationMs: 4000 }], { language: "auto" });
      expect(r.reasons).toEqual([]);
      expect(r.ok).toBe(true);
      expect(r.language).toBe("fr");
      const text = r.segments.map((s) => s.text.toLowerCase()).join(" ");
      expect(text).toContain("bouton");
      expect(text).toContain("lent");
      expect(r.segments[0].startMs).toBeGreaterThanOrEqual(5000);
      expect(r.segments.at(-1)!.endMs).toBeLessThanOrEqual(9000);
      expect(r.segments[0].compressionRatio).toBeGreaterThan(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);
});
