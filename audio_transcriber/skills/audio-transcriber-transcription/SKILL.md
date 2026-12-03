---
name: audio-transcriber-transcription
skill_type: skill
description: >-
  Speech-to-text on the audio-transcriber MCP server — run Whisper (faster-whisper, falling back to openai-whisper) over a local audio/video file or a microphone recording, and export txt/srt/vtt/json captions. Use when the agent must transcribe or translate spoken audio, generate subtitle/caption files, or pick a Whisper model for an accuracy/latency trade-off.
license: MIT
tags: [audio, transcription, whisper, speech-to-text, captions, mcp]
metadata:
  author: Knuckles-Team
  version: '0.1.0'
---
# Audio Transcription

Scope: Speech-to-text on the audio-transcriber MCP server — run Whisper (faster-whisper, falling back to openai-whisper) over a local audio/video file or a microphone recording, and export txt/srt/vtt/json captions. Use when the agent must transcribe or translate spoken audio, generate subtitle/caption files, or pick a Whisper model for an accuracy/latency trade-off. Do NOT use to push a transcript into the knowledge graph (use audio-transcriber-knowledge-graph) or to download the media first (use media-downloader).

Whisper transcription of audio/video via the **`audio-transcriber`** MCP server. The
server prefers **faster-whisper** (CTranslate2) and falls back to **openai-whisper**;
GPU is used automatically when available (`float16`), else CPU (`int8`).

## When to use
- Transcribe a local audio/video file (`.wav`, `.mp3`, `.mp4`, `.flac`, …) to text.
- Record from the microphone for N seconds and transcribe.
- Translate foreign-language audio to English (`task='translate'`).
- Emit subtitle/caption files (`txt`, `srt`, `vtt`, `json`).

## When NOT to use
- Persisting the transcript / audio into the knowledge graph → use
  `audio-transcriber-knowledge-graph`.
- Fetching the media from a URL first → use the `media-downloader` package, then
  transcribe the downloaded file.
- Real-time audio-to-audio interaction (PersonaPlex) — that is a separate CLI mode,
  not part of this tool surface.

## Prerequisites & environment
Connect via the `mcp-client` skill against the **`audio-transcriber`** MCP server.
The runtime image installs `ffmpeg` for format conversion.

| Variable | Required | Notes |
|----------|----------|-------|
| `WHISPER_MODEL` | optional | Default model when the caller omits `model` (default `base`) |
| `TRANSCRIBE_DIRECTORY` | optional | Default directory for recordings/exports |

`MCP_TOOL_MODE` (`condensed`|`verbose`|`both`) selects the condensed surface vs. the
1:1 verbose tools.

## Steps

1. Choose the input: a local file for `audio_file`, or a positive `record_seconds` for the microphone, and verify exactly one is set.
2. Pick `model` for the accuracy and latency trade-off (`base` or `small` on CPU, `large-v3` on GPU), and verify `ffmpeg` is available for format conversion.
3. Call `transcribe_audio`(`audio_file`, `model`, `language`, `task`, `export_formats`), and verify the response includes transcript text and segments.
4. When captions are requested, verify files `<stem>.srt` or `<stem>.vtt` exist next to the source with `ls`.
5. Read back an earlier result with `list_transcripts` or `get_transcript`, and verify the recording id matches.

## Failure recovery

| Failure | Cause | Recovery |
|---------|-------|----------|
| Error "Either audio_file must be provided or record_seconds must be positive." | Neither input supplied | Provide `audio_file`, or a positive `record_seconds` when no file is given |
| Microphone capture fails | Headless server has no input device | Transcribe a recorded file with `audio_file` instead |
| `transcribe_speech` returns `status` refused | Payload failed a limit, with a code such as `DIGEST_MISMATCH` or `MEDIA_TOO_LARGE` | Fix the cause named by `refusal_code`, such as recomputing the `sha256:` digest or trimming to under `SPEECH_MAX_BYTES` |

## Tools & actions
| Tool | Purpose |
|------|---------|
| `transcribe_audio` | Transcribe a file or a microphone recording; optionally export captions |
| `list_transcripts` | List exported transcripts, filtered by recording id and date range |
| `get_transcript` | Read one exported transcript by recording id with its segments (avg_logprob per segment) |
| `transcribe_speech` | Typed `speech-to-text` contract: base64 payload + sha256 digest in, a `SpeechTranscript` out (`status` ok/refused, `refusal_code`, `language`, `language_probability`, `duration_s`, segment and word timestamps, `diarization` report, `converted`). Front doors (voice notes, audio prompts) call this one. |
| `meeting_append` | Append one to 128 ordered partial meeting transcript segments; the tenant comes from the authenticated context, never from arguments |
| `meeting_correct` | Advance one meeting segment to its next revision |
| `meeting_finalize` | Seal a complete contiguous meeting transcript and return the engine receipt |
| `meeting_get_final` | Read the current seal of a meeting transcript (read-only) |

### `transcribe_speech` (front-door voice prompts)
Send `artifact_b64`, `digest` (`sha256:<hex>` of the raw bytes) and `media_type`
(`audio/*` or `video/*`). Any container (Ogg/Opus voice notes, WebM, M4A, MP3) is
converted to 16 kHz mono WAV with ffmpeg before inference. Limits come from
`SPEECH_MAX_BYTES` (default 25 MiB) and `SPEECH_MAX_DURATION_S` (default 600 s).
Refusals are typed and never carry text: `INVALID_ARGUMENT`, `DIGEST_MISMATCH`,
`MEDIA_TOO_LARGE`, `MEDIA_TOO_LONG`, `UNSUPPORTED_MEDIA`, `TRANSCRIPTION_FAILED`.
`diarize=true` reports `diarization.supported=false` here: no diarisation backend
ships, so segments carry no speaker labels.

### Key parameters
- `audio_file` — path to transcribe. Provide this **or** a positive `record_seconds`.
- `record_seconds` — seconds to capture from the mic (only when no `audio_file`).
- `model` — `tiny`/`base`/`small`/`medium`/`large`/`large-v3`/`distil-large-v3`/`turbo`.
- `language` — pin (e.g. `en`) to skip auto-detection; omit to auto-detect.
- `task` — `transcribe` (default) or `translate` (to English).
- `word_timestamps` — set for word-level timing.
- `export_formats` — subset of `["txt","srt","vtt","json"]`.
- `backend` — force `faster-whisper` or `openai-whisper` (default: auto).

## Recipes
Transcribe a file with SRT + VTT captions:
```json
{"audio_file":"/data/talk.mp3","model":"small","export_formats":["srt","vtt"]}
```
Translate Japanese audio to English text:
```json
{"audio_file":"/data/jp_interview.wav","task":"translate","language":"ja"}
```
Record 30 seconds from the mic and transcribe:
```json
{"record_seconds":30,"model":"base"}
```

## Gotchas
- Provide **either** `audio_file` **or** a positive `record_seconds` — supplying
  neither raises "Either audio_file must be provided or record_seconds must be positive."
- Bigger models (`large-v3`) are far more accurate but much slower; on CPU prefer
  `base`/`small` or `distil-large-v3`.
- `task='translate'` always targets **English**; it does not translate to other languages.
- Recording needs a real input device; on a headless server mic capture will fail —
  transcribe a file instead.
- Exports are written next to the source file, named `<stem>.<fmt>`.

## Related
- **`audio-transcriber-knowledge-graph`** — ingest the transcript + audio into the KG.
- **`media-downloader`** — fetch the media before transcribing.
