/**
 * video-feedback CLI.
 *   extract <video> [--out DIR] [--model PATH] [--lang auto|fr|en…] [--prompt TEXT] [--threads N]
 *   check <bundleDir>     validate findings.json against manifest.json
 *   render <bundleDir>    check, then write TASKS.md + BRIEF.md
 */
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import {
  addFrames,
  checkFindings,
  extractWalkthrough,
  parseTimeArg,
  restoreFindings,
  storeFindings,
  type EngineChoice,
  type TranscribeResult,
  renderBrief,
  renderTasks,
  type WalkthroughFindings,
  type WalkthroughManifest,
} from "../lib/walkthrough.ts";

const USAGE = `usage:
  bun scripts/video-feedback.ts extract <video> [--engine local|groq|auto] [--phase audio|finish [--transcript FILE]] [--no-condense] [--out DIR] [--model PATH] [--lang auto|fr|en…] [--prompt TEXT] [--threads N]
  bun scripts/video-feedback.ts check <bundleDir>
  bun scripts/video-feedback.ts render <bundleDir> [--stdout brief|tasks]
  bun scripts/video-feedback.ts cache store|restore <bundleDir> --triage-model ID
  bun scripts/video-feedback.ts frame <bundleDir> <time...> [--video PATH]   (time: mm:ss.s | ss.s | NNNms)`;

const usage = (message?: string): never => {
  if (message) console.error(`error: ${message}\n`);
  console.error(USAGE);
  process.exit(2);
};

const FLAGS = new Set(["--out", "--model", "--lang", "--prompt", "--threads", "--video", "--stdout", "--engine", "--phase", "--transcript", "--triage-model"]);
const BOOLEAN_FLAGS = new Set(["--no-condense"]);

const parseArgs = (argv: string[]) => {
  const positional: string[] = [];
  const flags: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith("--")) positional.push(arg);
    else if (BOOLEAN_FLAGS.has(arg)) flags[arg] = "true";
    else if (!FLAGS.has(arg)) usage(`unknown option ${arg}`);
    else if (argv[i + 1] === undefined) usage(`${arg} needs a value`);
    else flags[arg] = argv[++i];
  }
  return { positional, flags };
};

const readJson = async <T>(path: string): Promise<{ value?: T; error?: string }> => {
  try {
    return { value: (await Bun.file(path).json()) as T };
  } catch (error) {
    return { error: `cannot read ${path}: ${(error as Error).message}` };
  }
};

const loadBundle = async (dir: string) => {
  const manifest = await readJson<WalkthroughManifest>(join(dir, "manifest.json"));
  const findings = await readJson<WalkthroughFindings>(join(dir, "findings.json"));
  return { manifest, findings };
};

const printCheck = (result: { ok: boolean; reasons: string[]; warnings: string[] }) => {
  result.reasons.forEach((r) => console.error(`ERROR   ${r}`));
  result.warnings.forEach((w) => console.error(`WARNING ${w}`));
  console.log(result.ok ? `findings OK (${result.warnings.length} warning(s))` : `findings INVALID (${result.reasons.length} error(s))`);
};

export const main = async (argv: string[]): Promise<number> => {
  const [command, ...rest] = argv;
  const { positional, flags } = parseArgs(rest);
  if (!command || !["extract", "check", "render", "frame", "cache"].includes(command)) return usage("expected a command") as never;
  if (command === "cache") {
    const [sub, dir] = positional;
    const model = flags["--triage-model"];
    if ((sub !== "store" && sub !== "restore") || !dir || !model || positional.length !== 2) return usage("cache needs store|restore <bundleDir> --triage-model ID") as never;
    const r = sub === "store" ? await storeFindings(resolve(dir), model) : await restoreFindings(resolve(dir), model);
    console.log(JSON.stringify(r, null, 2));
    return r.ok ? 0 : 1;
  }
  if (command === "frame") {
    if (positional.length < 2) return usage("frame needs <bundleDir> and at least one time") as never;
    const times = positional.slice(1).map((t) => ({ t, ms: parseTimeArg(t) }));
    const bad = times.find((x) => x.ms === undefined);
    if (bad) return usage(`cannot parse time "${bad.t}"`) as never;
    const r = await addFrames(resolve(positional[0]), times.map((x) => x.ms!), flags["--video"]);
    if (!r.ok) r.reasons.forEach((x) => console.error(`ERROR   ${x}`));
    else console.log(JSON.stringify(r.frames, null, 2));
    return r.ok ? 0 : 1;
  }
  if (positional.length !== 1) return usage(`${command} takes exactly one path`) as never;
  const target = resolve(positional[0]);

  if (command === "extract") {
    const threads = flags["--threads"] === undefined ? undefined : Number(flags["--threads"]);
    if (threads !== undefined && !(Number.isInteger(threads) && threads > 0)) return usage("--threads must be a positive integer") as never;
    const engine = flags["--engine"];
    if (engine !== undefined && engine !== "local" && engine !== "groq" && engine !== "auto") return usage("--engine must be local, groq or auto") as never;
    const phase = flags["--phase"];
    if (phase !== undefined && phase !== "audio" && phase !== "finish") return usage("--phase must be audio or finish") as never;
    let transcript: TranscribeResult | undefined;
    if (flags["--transcript"]) {
      const t = await readJson<TranscribeResult>(resolve(flags["--transcript"]));
      if (t.error) return usage(t.error) as never;
      transcript = t.value;
    }
    const result = await extractWalkthrough(target, {
      engine: engine as EngineChoice | undefined,
      phase,
      transcript,
      outDir: flags["--out"],
      model: flags["--model"],
      language: flags["--lang"],
      prompt: flags["--prompt"],
      threads,
      condense: flags["--no-condense"] === undefined,
    });
    const m = result.manifest;
    console.log(
      JSON.stringify({
        ok: result.ok,
        bundleDir: result.bundleDir,
        engine: m ? `${m.transcription.engine} ${m.transcription.model}${m.transcription.remote ? " (remote)" : ""}` : undefined,
        fallbackFrom: m?.transcription.fallbackFrom,
        status: m?.transcription.status,
        contentKey: m?.contentKey,
        windows: result.windows?.length,
        language: m?.transcription.language,
        durationMs: m?.source.durationMs,
        proxy: m?.proxy,
        condensed: m?.condensed,
        speech: m?.speech ? { thresholdDb: m.speech.thresholdDb, cutMs: m.speech.cutMs, keepWindows: m.speech.keep.length } : undefined,
        droppedSegments: m?.droppedSegments?.length,
        timingsMs: m?.timingsMs,
        counts: m ? { scenes: m.scenes.length, segments: m.segments.length, frames: m.frames.length } : undefined,
        reasons: result.reasons,
        warnings: result.warnings,
      }, null, 2),
    );
    return result.ok ? 0 : 1;
  }

  const { manifest, findings } = await loadBundle(target);
  const loadError = manifest.error ?? findings.error;
  if (loadError) {
    console.error(`ERROR   ${loadError}`);
    return 1;
  }
  const result = checkFindings(manifest.value!, findings.value);
  if (command === "check") {
    printCheck(result);
    return result.ok ? 0 : 1;
  }
  if (!result.ok) {
    printCheck(result);
    console.error("refusing to render: fix findings.json first");
    return 1;
  }
  result.warnings.forEach((w) => console.error(`WARNING ${w}`));
  const stdout = flags["--stdout"];
  if (stdout !== undefined && stdout !== "brief" && stdout !== "tasks") return usage("--stdout must be brief or tasks") as never;
  const tasks = renderTasks(manifest.value!, findings.value!);
  const brief = renderBrief(manifest.value!, findings.value!);
  const tasksPath = join(target, "TASKS.md");
  const briefPath = join(target, "BRIEF.md");
  await writeFile(tasksPath, tasks);
  await writeFile(briefPath, brief);
  if (stdout) {
    console.error(`${tasksPath}\n${briefPath}`);
    process.stdout.write(stdout === "brief" ? brief : tasks);
  } else console.log(`${tasksPath}\n${briefPath}`);
  return 0;
};

if (import.meta.main) process.exit(await main(process.argv.slice(2)));
