# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.3.14] - 2026-12-03

### Added
- Meeting transcript tools `meeting_append`, `meeting_correct`, `meeting_finalize` and `meeting_get_final` served through the SDK meeting tool registration (`CONN-AUDIO-TRANSCRIBER-R004`). The tenant comes from the verified engine connection, never from arguments. Calls refuse with the SDK capability error until the pinned engine client serves `meeting_transcript_revision`.
- Local-inference and egress tests for transcription (`TRANSCRIBE-R001`); tests are bound to their spec rows.

## [2.3.13] - 2026-12-03

### Changed
- Require scion-sdk 0.14.1. The server starts under the SDK's served-security profile and its owner-approval check.

## [2.3.12] - 2026-11-06

### Added
- `transcribe_speech`: the typed `speech-to-text` contract tool. A base64 payload verified by its sha256 digest returns a `SpeechTranscript` with detected language, segment and word timestamps, a diarisation availability report, and typed refusals (`INVALID_ARGUMENT`, `DIGEST_MISMATCH`, `MEDIA_TOO_LARGE`, `MEDIA_TOO_LONG`, `UNSUPPORTED_MEDIA`, `TRANSCRIPTION_FAILED`). Limits: `SPEECH_MAX_BYTES`, `SPEECH_MAX_DURATION_S`.
- The runtime image installs `ffmpeg`; non-canonical audio converts to 16 kHz mono WAV before inference.

### Fixed
- faster-whisper failed every file on current installs: the device probe imported torch (absent), and faster-whisper's decoder passes `metadata_errors` to `av.open`, which current PyAV rejects. The device now comes from CTranslate2 and audio is decoded with the ffmpeg binary.

## [2.3.10] - 2026-10-30

### Changed
- Require `scion-sdk>=0.6.4,<0.7.0`; `uv.lock` relocked.

## [2.3.8] - 2026-10-27

### Added
- Add the Audio Transcriber rapid-delivery development skill and its package-content contract test.

## [2.3.7] - 2026-10-24

### Changed
- Central connector migration: requires `agent-connector-sdk>=0.5.4`; server bootstrap, version, containers, ontology artifacts, security scaffold and pre-commit config are provided centrally.

## [0.18.0] - 2026-05-22

### Added
- Standard environment variables section inside the repository-wide `README.md`.
- Default environment configuration keys in `.env.example`.
- Concept traceability maps across all key components and test files referencing `agent-utilities` core features (`OS-5.4`, `OS-5.1`, `OS-5.3`, `ORCH-1.4`, `OS-5.2`).
- Structured `CHANGELOG.md` following the Keep a Changelog standard format.

### Changed
- Improved test coverage to ensure solid execution and structural guarantees under Pytest.
- Unified import filters for FastMCP and Requests warnings to improve system startup output.
