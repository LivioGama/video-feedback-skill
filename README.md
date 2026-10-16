<div align="center">

# 🎬 video-feedback

**Film your app, talk through what's wrong, get a qualified task list and a brief.**

[![Agent Skill](https://img.shields.io/badge/agent--skill-SKILL.md-blueviolet?style=for-the-badge)](SKILL.md)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-ready-DA7756?style=for-the-badge&logo=anthropic&logoColor=white)](#install)
[![Codex](https://img.shields.io/badge/Codex-ready-412991?style=for-the-badge&logo=openai&logoColor=white)](#install)
[![Cursor](https://img.shields.io/badge/Cursor-ready-000000?style=for-the-badge&logo=cursor&logoColor=white)](#install)
[![Gemini](https://img.shields.io/badge/Gemini-ready-1BA1E3?style=for-the-badge&logo=googlegemini&logoColor=white)](#install)
[![Devin](https://img.shields.io/badge/Devin-ready-0A0A0A?style=for-the-badge)](#install)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

</div>

---

## What it does

Record your screen while you talk through an app (bugs, friction, wishes). The skill turns the recording into screenshot-backed findings, a task sheet and a brief an implementer can act on. The deterministic engine does the heavy lifting; your agent only qualifies what was said.

| Stage | What happens |
|---|---|
| **Proxy** | H.264 proxy (long edge ≤ 1600, ≤ 30 fps); the original is never modified, its sha256 is the identity |
| **Silence map** | adaptive threshold; silent stretches ≥ 3 s are cut |
| **Whisper** | local whisper.cpp by default, or Groq `whisper-large-v3`; speech windows only, hallucinations dropped |
| **Smart screenshots** | settled after each cut, most stable moment of each spoken segment, near-duplicates merged, grabbed from the original |
| **Findings check** | `findings.json` is validated against the manifest: every spoken segment cited or ignored, verbatim quotes |
| **BRIEF.md / TASKS.md** | rendered from the validated findings, never hand-written |
| **Cache** | same video + same skill + same model = same brief, restored instantly |

### Outputs

Written to `<video dir>/<name>.walkthrough/`:

- `manifest.json`: sources, speech map, frames, engine used, content key
- `TIMELINE.md`: scenes and spoken segments with their frames
- `transcript.json`
- `frames/*.jpg`: full-detail screenshots
- `condensed.mp4`: only the commented moments
- `findings.json`: the agent's qualified findings
- `TASKS.md`: visual task sheet with screenshots
- `BRIEF.md`: text-first production brief

## Requirements

- [Bun](https://bun.sh) >= 1.3
- `ffmpeg` and `ffprobe`
- Local transcription: [whisper.cpp](https://github.com/ggml-org/whisper.cpp) `whisper-cli` (or `WHISPER_CLI`) and a ggml model, default `ggml-large-v3-turbo-q5_0.bin`, found via `WHISPER_MODEL`, `/usr/share/whisper/` or `~/.local/share/whisper/`
- Or `GROQ_API_KEY` to transcribe with [Groq](https://groq.com)

## Install

**One-click (agent-config deeplink):**

[![Install video-feedback skill](https://raw.githubusercontent.com/LivioGama/agent-config/main/assets/install-badge-small.jpg)](agent-config://https://raw.githubusercontent.com/LivioGama/video-feedback-skill/main/SKILL.md)

*Requires the [agent-config](https://github.com/LivioGama/agent-config) deeplink handler. It installs only `SKILL.md`; the skill then clones the engine to `~/.local/share/video-feedback-skill` on first use.*

**Or clone the whole folder into whichever agent you use:**

```bash
# Claude Code
git clone https://github.com/LivioGama/video-feedback-skill ~/.claude/skills/video-feedback

# Codex / Cursor / Gemini / Devin: same shape
git clone https://github.com/LivioGama/video-feedback-skill ~/.codex/skills/video-feedback
git clone https://github.com/LivioGama/video-feedback-skill ~/.cursor/skills/video-feedback
git clone https://github.com/LivioGama/video-feedback-skill ~/.gemini/skills/video-feedback
git clone https://github.com/LivioGama/video-feedback-skill ~/.devin/skills/video-feedback
```

## Usage

Drop a screen recording on your agent and ask for feedback extraction ("extract the bugs from this walkthrough video"), or invoke `/video-feedback <video>`.

The CLI also works on its own:

```bash
bun scripts/video-feedback.ts extract demo.mov --lang en --prompt "MyApp, Settings, Inbox"
bun scripts/video-feedback.ts frame demo.walkthrough 01:23.4 01:24.0
bun scripts/video-feedback.ts check demo.walkthrough
bun scripts/video-feedback.ts render demo.walkthrough
bun scripts/video-feedback.ts cache store demo.walkthrough --triage-model <model-id>
bun scripts/video-feedback.ts cache restore demo.walkthrough --triage-model <model-id>
```

## Privacy

- Local by default: ffmpeg and whisper.cpp run on your machine.
- Groq is used only when `GROQ_API_KEY` is set (`--engine auto`) or with `--engine groq`.
- Only speech windows (audio) are sent, never video or frames. A Groq failure falls back to local.
- `--engine local` keeps everything on the machine.
- The engine used is disclosed in the manifest, TIMELINE and brief.

## Determinism

Same video, same configuration: same content key, so the same bundle. The triage cache is keyed on content key + `SKILL.md` hash + triage model, so a repeat run returns the cached brief (`${XDG_CACHE_HOME:-~/.cache}/video-feedback`).

## Recording tips

Microphone on (iPad: Control Center, long-press Screen Recording, Microphone On). Speak while the problem is on screen. Name the element and where it is. One problem per sentence, pause between topics. Avoid music and background voices. Keep videos under 30 minutes.

## Credits

[whisper.cpp](https://github.com/ggml-org/whisper.cpp), [FFmpeg](https://ffmpeg.org), [Groq](https://groq.com).

## License

MIT, see [LICENSE](LICENSE).
