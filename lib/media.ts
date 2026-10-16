/** Media helpers used by the walkthrough engine (ffprobe/ffmpeg via PATH). */
import { createHash } from "node:crypto";

export interface MediaProbe {
  container: string;
  videoCodec?: string;
  audioCodec?: string;
  width?: number;
  height?: number;
  fps?: number;
  durationSeconds?: number;
  bytes: number;
  hasVideo: boolean;
  hasAudio: boolean;
  frameCount?: number;
  /** ffprobe format_name list. */
  containerBrands?: string[];
}

/** Hard wall-clock bounds for the media tools. */
const PROBE_TIMEOUT_MS = 30_000;
const DECODE_TIMEOUT_MS = 180_000;

export async function hashFile(path: string): Promise<string> {
  // Streamed: clips run to tens of MB; never buffer the whole file.
  const hasher = createHash("sha256");
  for await (const chunk of Bun.file(path).stream()) hasher.update(chunk);
  return hasher.digest("hex");
}

export async function probeMedia(path: string): Promise<MediaProbe> {
  const stat = await Bun.file(path).size;
  const proc = Bun.spawnSync([
    "ffprobe", "-v", "error", "-print_format", "json",
    "-show_format", "-show_streams", path,
  ], { timeout: PROBE_TIMEOUT_MS });
  let parsed: unknown = {};
  try {
    parsed = JSON.parse(proc.stdout.toString() || "{}");
  } catch {
    // Timed out / truncated output: report an unreadable probe, never throw.
  }
  const meta = parsed as {
    format?: { format_name?: string; duration?: string; size?: string };
    streams?: Array<{ codec_type?: string; codec_name?: string; width?: number; height?: number; avg_frame_rate?: string; nb_frames?: string }>;
  };
  const streams = meta.streams ?? [];
  const video = streams.find((s) => s.codec_type === "video");
  const audio = streams.find((s) => s.codec_type === "audio");
  let fps: number | undefined;
  if (video?.avg_frame_rate && /^\d+\/\d+$/.test(video.avg_frame_rate)) {
    const [num, den] = video.avg_frame_rate.split("/").map(Number);
    if (den > 0) fps = num / den;
  }
  return {
    // ffprobe reports a compatible-brands list (e.g. "mov,mp4,m4a,3gp,...").
    container: (meta.format?.format_name ?? "").split(",")[0].trim(),
    containerBrands: (meta.format?.format_name ?? "").split(",").map((s) => s.trim()).filter(Boolean),
    videoCodec: video?.codec_name,
    audioCodec: audio?.codec_name,
    width: video?.width,
    height: video?.height,
    fps,
    durationSeconds: meta.format?.duration ? Number(meta.format.duration) : undefined,
    bytes: stat || Number(meta.format?.size ?? 0),
    hasVideo: !!video,
    hasAudio: !!audio,
    frameCount: video?.nb_frames ? Number(video.nb_frames) : undefined,
  };
}

/** Audio presence: mean/max volume in dB of the first audio stream. */
export async function audioLevels(path: string): Promise<{ meanDb: number; maxDb: number; nonSilent: boolean }> {
  const proc = Bun.spawnSync(["ffmpeg", "-i", path, "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"], { timeout: DECODE_TIMEOUT_MS });
  const stderr = proc.stderr.toString();
  const mean = /mean_volume:\s*(-?[\d.]+) dB/.exec(stderr);
  const max = /max_volume:\s*(-?[\d.]+) dB/.exec(stderr);
  const meanDb = mean ? Number(mean[1]) : -Infinity;
  const maxDb = max ? Number(max[1]) : -Infinity;
  // Below ~-60 dB mean with <= -30 dB peaks is silence for this contract.
  return { meanDb, maxDb, nonSilent: maxDb > -30 && meanDb > -60 };
}
