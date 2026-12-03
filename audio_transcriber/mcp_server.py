"""Ecosystem Concept Traceability Map.

This MCP server inherits and orchestrates the following core ecosystem concepts:
Audit Logging and Compliance Trails.
Prompt Injection Defense and Scanner.
Guardrail Engine and Concurrency Management.
Action Execution Pipeline and Transition limits.
Resource Scheduling and priority queuing.
"""

#!/usr/bin/python
import json
import warnings

from fastmcp import Context, FastMCP
from fastmcp.utilities.logging import get_logger
from pydantic import Field

# Filter RequestsDependencyWarning early to prevent log spam
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from requests.exceptions import RequestsDependencyWarning

        warnings.filterwarnings("ignore", category=RequestsDependencyWarning)
    except ImportError:
        pass

# General urllib3/chardet mismatch warnings
warnings.filterwarnings("ignore", message=".*urllib3.*or chardet.*")
warnings.filterwarnings("ignore", message=".*urllib3.*or charset_normalizer.*")

import datetime
import logging
import os
import sys
from importlib.metadata import version as _v
from pathlib import Path
from typing import Any

from scion_sdk.config import setting
from scion_sdk.mcp.context import ctx_log

from audio_transcriber.audio_transcriber import AudioTranscriber

logger = get_logger(name="TokenMiddleware")
logger.setLevel(logging.DEBUG)

DEFAULT_WHISPER_MODEL = setting("WHISPER_MODEL", "base")


_PROMPT_AGENT = json.loads(
    (Path(__file__).parent / "prompts/transcription_specialist.json").read_text(
        encoding="utf-8"
    )
)["agent"]


def _prompt_meta(role: str, goal: str) -> dict:
    """The agent definition every served prompt carries (the packaged role prompt's)."""
    return {
        "team.knuckles/prompt": {"role": role, "goal": goal, "agent": _PROMPT_AGENT}
    }


def _default_transcribe_directory() -> Path:
    """Default transcription scratch directory: this connector's own XDG data dir."""
    override = os.environ.get("XDG_DATA_HOME")
    base = Path(override).expanduser() if override else Path.home() / ".local" / "share"
    return base / "audio-transcriber"


DEFAULT_TRANSCRIBE_DIRECTORY = setting(
    "TRANSCRIBE_DIRECTORY", str(_default_transcribe_directory())
)


def engine_health() -> dict:
    """Read the local transcription engine's state; never load a model or write."""
    import importlib.util
    import shutil

    def _importable(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return module in sys.modules

    backends = [
        name
        for name, module in (
            ("faster-whisper", "faster_whisper"),
            ("openai-whisper", "whisper"),
        )
        if _importable(module)
    ]
    directory = Path(DEFAULT_TRANSCRIBE_DIRECTORY)
    return {
        "status": "OK" if backends else "DEGRADED",
        "version": _v("audio-transcriber"),
        "backends": backends,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "default_model": DEFAULT_WHISPER_MODEL,
        "transcribe_directory_exists": directory.is_dir(),
    }


def get_client() -> AudioTranscriber:
    """Return an AudioTranscriber instance (verbose-tier client dependency)."""
    return AudioTranscriber(model=DEFAULT_WHISPER_MODEL, logger=logger)


def register_audio_processing_tools(mcp: FastMCP):
    @mcp.tool(
        annotations={
            "title": "Transcribe Audio",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        tags={"audio_processing"},
    )
    async def transcribe_audio(
        audio_file: str | None = Field(
            default=None,
            description="Path to the audio file to transcribe. If provided, transcription is performed on this file.",
        ),
        record_seconds: int = Field(
            default=0,
            description="Number of seconds to record audio from microphone. Must be positive if no audio_file is provided. 0 or negative not supported for recording in this context.",
        ),
        directory: str | None = Field(
            default=DEFAULT_TRANSCRIBE_DIRECTORY,
            description="Directory for saving recordings or exports.",
        ),
        model: str = Field(
            default=DEFAULT_WHISPER_MODEL,
            description="Whisper model to use (e.g., 'base', 'small', 'turbo').",
        ),
        language: str | None = Field(
            default=None,
            description="Language code for transcription (e.g., 'en', 'fr'). Auto-detected if not specified.",
        ),
        task: str = Field(
            default="transcribe",
            description="Task to perform: 'transcribe' or 'translate' (to English).",
        ),
        fp16: bool = Field(default=True, description="Use FP16 for faster inference."),
        word_timestamps: bool = Field(
            default=False, description="Include word-level timestamps in the output."
        ),
        temperature: float = Field(
            default=0.0,
            description="Temperature for sampling diversity (0.0 for deterministic).",
        ),
        initial_prompt: str | None = Field(
            default=None, description="Initial text prompt to guide the transcription."
        ),
        export_formats: list[str] | None = Field(
            default=None,
            description="Formats to export the transcription (e.g., ['txt', 'srt']).",
        ),
        backend: str | None = Field(
            default=None,
            description="Transcription backend to use: 'faster-whisper' or 'openai-whisper'. Defaults to auto-detect (preferring faster-whisper).",
        ),
        ctx: Context | None = Field(
            description="MCP context for progress reporting.", default=None
        ),
    ) -> str:
        """Transcribes audio from a provided file or by recording from the microphone."""
        await ctx_log(
            ctx,
            f"Starting transcription: audio_file={audio_file}, record_seconds={record_seconds}, "
            f"directory={directory}, model={model}, language={language}, task={task}, backend={backend}",
            logger=logger,
            level="info",
        )

        try:
            if not audio_file and record_seconds <= 0:
                raise ValueError(
                    "Either audio_file must be provided or record_seconds must be positive."
                )

            transcriber = AudioTranscriber(
                model=model,
                directory=Path(directory) if directory else Path.cwd(),
                file=audio_file if audio_file else None,
                logger=logger,
                backend=backend,
            )

            if ctx:
                await ctx.report_progress(progress=0, total=100)
                await ctx_log(
                    ctx,
                    "Reported initial progress: 0/100",
                    logger=logger,
                    level="debug",
                )

            if audio_file:
                file_path = Path(audio_file)
                if not file_path.exists():
                    raise ValueError("Configured audio file was not found")
            else:
                await ctx_log(
                    ctx,
                    f"Starting recording for {record_seconds} seconds.",
                    logger=logger,
                    level="info",
                )
                transcriber.initiate_stream()

                transcriber.record(seconds=record_seconds)
                transcriber.stop_stream()
                transcriber.save_stream()

                if ctx:
                    await ctx.report_progress(progress=40, total=100)
                    await ctx_log(
                        ctx,
                        "Reported progress after recording: 40/100",
                        logger=logger,
                        level="debug",
                    )

            await ctx_log(
                ctx, "Starting Whisper transcription.", logger=logger, level="info"
            )
            result = transcriber.transcribe(
                language=language,
                task=task,
                fp16=fp16,
                word_timestamps=word_timestamps,
                temperature=temperature,
                initial_prompt=initial_prompt,
                verbose=True,
            )

            if ctx:
                await ctx.report_progress(progress=90, total=100)
                await ctx_log(
                    ctx,
                    "Reported progress after transcription: 90/100",
                    logger=logger,
                    level="debug",
                )

            if export_formats:
                transcriber.export(result, formats=export_formats)
                await ctx_log(
                    ctx,
                    f"Exported transcription to formats: {export_formats}",
                    logger=logger,
                    level="info",
                )

            if ctx:
                await ctx.report_progress(progress=100, total=100)
                await ctx_log(
                    ctx,
                    "Reported final progress: 100/100",
                    logger=logger,
                    level="debug",
                )

            await ctx_log(
                ctx,
                "Transcription completed successfully.",
                logger=logger,
                level="info",
            )
            return result["text"]
        except Exception as e:
            await ctx_log(
                ctx,
                f"Failed to transcribe audio: {type(e).__name__}",
                logger=logger,
                level="error",
            )
            raise RuntimeError(f"Failed to transcribe audio: {type(e).__name__}") from e


def register_media_sidecar_tools(mcp: FastMCP):
    """The governed media-sidecar contract adapter (BUG-271,
    CONCEPT:AU-KG.ingest.media-sidecar-delegation).

    scion-sdk' ``media/sidecar_contract.py`` ``SIDECAR_CAPABILITIES['audio']``
    manifest entry declares ``server=audio-transcriber-mcp``,
    ``tool=transcribe_media``, ``action=transcribe_segments``, action-routed
    (``action`` + ``params_json``, ``params_style="json"`` — the fleet's dominant
    convention, matching ``stirlingpdf_agent/mcp/mcp_pdf.py``'s ``pdf_action``) with
    an ``artifact_b64``/``digest``/``media_type`` payload. This tool is that
    contract's real implementation: it verifies the caller's digest before
    transcribing, delegates to the SAME ``AudioTranscriber``/Whisper backend
    ``transcribe_audio`` above uses (no second transcription implementation), uses
    a private temp path under ``/var/tmp`` (``/tmp`` may be size-constrained
    tmpfs), and cleans the temp file up deterministically on every exit path —
    it never fabricates a transcript on failure.
    """

    @mcp.tool(
        annotations={
            "title": "Transcribe Media (sidecar)",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        tags={"audio_processing"},
        name="transcribe_media",
    )
    async def transcribe_media(
        action: str = Field(
            description=(
                "The sidecar action to execute. Only 'transcribe_segments' is "
                "implemented."
            )
        ),
        params_json: str = Field(
            default="{}",
            description=(
                "JSON object: {'digest', 'media_type', 'artifact_b64', "
                "'language'?, 'task'?, 'word_timestamps'?}."
            ),
        ),
        ctx: Context | None = Field(
            description="MCP context for progress reporting.", default=None
        ),
    ) -> dict:
        """Verify the digest, transcribe via Whisper, and return AudioSegment-shaped
        segments (``start_ms``/``end_ms``/``text``). Never raises — every failure
        mode returns ``{"available": False, "error": ...}``, matching the
        sidecar-delegate contract's "never fabricate" invariant."""
        import base64
        import hashlib
        import mimetypes
        import shutil
        import tempfile
        from pathlib import Path

        from scion_sdk.mcp.action_dispatch import parse_json_object

        if action != "transcribe_segments":
            return {"available": False, "error": f"unsupported action: {action!r}"}

        try:
            params = parse_json_object(params_json)
        except ValueError as e:
            # parse_json_object's message never echoes caller input, so it is
            # safe to return verbatim (same posture as stirlingpdf's pdf_action).
            return {"available": False, "error": str(e)}

        digest = str(params.get("digest") or "")
        media_type = str(params.get("media_type") or "audio/wav")
        artifact_b64 = params.get("artifact_b64")
        if not digest or not artifact_b64:
            return {
                "available": False,
                "error": "missing required 'digest' or 'artifact_b64'",
            }

        try:
            raw = base64.b64decode(artifact_b64, validate=True)
        except Exception as e:
            return {
                "available": False,
                "error": f"invalid artifact_b64: {type(e).__name__}",
            }

        # Verify the caller's digest BEFORE transcribing — a mismatch is a
        # distinct failure, never silently transcribed anyway.
        expected = digest.split(":", 1)[-1] if ":" in digest else digest
        if hashlib.sha256(raw).hexdigest() != expected:
            return {"available": False, "error": "digest mismatch"}

        ext = mimetypes.guess_extension(media_type.split(";")[0].strip()) or ".wav"
        # A private, owner-only, unpredictable-name temp dir under /var/tmp (never a
        # fixed shared path — CWE-377 / bandit B108 is exactly the symlink/race class
        # a *hardcoded* path in a world-writable dir opens up). `mkdtemp` is the
        # sanctioned stdlib remediation for that: it allocates the dir atomically with
        # a random name and mode 0700, so bandit's B108 hit here is a false positive
        # on the "/var/tmp" substring, not on an actual predictable-path use.
        scratch_dir = Path(
            tempfile.mkdtemp(prefix="audio-transcriber-sidecar-", dir="/var/tmp")  # nosec B108
        )
        temp_path = scratch_dir / f"artifact{ext}"

        try:
            temp_path.write_bytes(raw)
            if ctx:
                await ctx.report_progress(progress=10, total=100)
            transcriber = AudioTranscriber(
                model=DEFAULT_WHISPER_MODEL,
                file=temp_path,
                logger=logger,
                ingest_to_kg=False,
            )
            result = transcriber.transcribe(
                language=params.get("language"),
                task=str(params.get("task") or "transcribe"),
                word_timestamps=bool(params.get("word_timestamps", False)),
            )
        except Exception as e:
            await ctx_log(
                ctx,
                f"transcribe_media failed: {type(e).__name__}",
                logger=logger,
                level="error",
            )
            return {
                "available": False,
                "error": f"{type(e).__name__}: transcription failed",
            }
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        segments_out: list[dict[str, Any]] = []
        for segment in result.get("segments") or []:
            try:
                start_ms = int(round(float(segment["start"]) * 1000))
                end_ms = int(round(float(segment["end"]) * 1000))
            except (KeyError, TypeError, ValueError):
                continue
            segments_out.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": segment.get("text", ""),
                }
            )

        if ctx:
            await ctx.report_progress(progress=100, total=100)

        return {
            "available": True,
            "segments": segments_out,
            "language": result.get("language"),
            "duration": result.get("duration"),
        }


def register_speech_tools(mcp: FastMCP):
    """The typed speech-transcription contract tool (TRANSCRIBE-R002.1).

    One typed tool, no ``action``/``params_json`` routing. A front door
    finds it by contract (``artifact_b64``/``digest``/``media_type`` inputs and
    the ``speech-to-text`` capability line) and gets a typed
    :class:`~audio_transcriber.speech_contract.SpeechTranscript` back.
    """
    from audio_transcriber.speech_contract import (
        CAPABILITY,
        DEFAULT_MAX_BYTES,
        DEFAULT_MAX_DURATION_S,
    )
    from audio_transcriber.speech_contract import (
        transcribe_speech as _transcribe_speech,
    )

    @mcp.tool(
        annotations={
            "title": "Transcribe Speech",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        tags={"audio_processing", CAPABILITY},
        name="transcribe_speech",
        description=(
            f"Capability: {CAPABILITY}. Transcribe one base64 audio or video "
            "payload (verified by its sha256 digest) to text with detected "
            "language, segment timestamps, optional word timestamps and a "
            "diarisation availability report. Converts any container format "
            "with ffmpeg. Returns a typed result whose status is ok or refused "
            "(refusal_code INVALID_ARGUMENT, DIGEST_MISMATCH, MEDIA_TOO_LARGE, "
            "MEDIA_TOO_LONG, UNSUPPORTED_MEDIA or TRANSCRIPTION_FAILED)."
        ),
    )
    async def transcribe_speech(
        artifact_b64: str = Field(description="The audio bytes, base64 encoded."),
        digest: str = Field(
            description="sha256 of the raw bytes, hex, optionally 'sha256:'-prefixed."
        ),
        media_type: str = Field(
            default="audio/wav", description="The MIME type, audio/* or video/*."
        ),
        language: str | None = Field(
            default=None, description="Language code; detected when omitted."
        ),
        task: str = Field(
            default="transcribe",
            description="'transcribe' or 'translate' (to English).",
        ),
        word_timestamps: bool = Field(
            default=False, description="Include word-level timestamps."
        ),
        diarize: bool = Field(
            default=False,
            description="Ask for speaker labels; the result reports whether supported.",
        ),
    ) -> dict:
        import asyncio

        max_bytes = int(setting("SPEECH_MAX_BYTES", str(DEFAULT_MAX_BYTES)))
        max_duration = float(
            setting("SPEECH_MAX_DURATION_S", str(DEFAULT_MAX_DURATION_S))
        )
        state: dict[str, Any] = {}

        def _run(path: Path, **kwargs: Any) -> dict:
            transcriber = AudioTranscriber(
                model=DEFAULT_WHISPER_MODEL,
                file=path,
                logger=logger,
                ingest_to_kg=False,
            )
            state["backend"] = type(transcriber.backend_instance).__name__
            return transcriber.transcribe(**kwargs)

        def _call() -> Any:
            return _transcribe_speech(
                artifact_b64=artifact_b64,
                digest=digest,
                media_type=media_type,
                transcribe=_run,
                language=language,
                task=task,
                word_timestamps=word_timestamps,
                diarize=diarize,
                max_bytes=max_bytes,
                max_duration_s=max_duration,
                model=DEFAULT_WHISPER_MODEL,
            )

        result = await asyncio.to_thread(_call)
        if state.get("backend"):
            result.backend = state["backend"]
        return result.model_dump(mode="json")


def register_prompts(mcp: FastMCP):
    @mcp.prompt(meta=_prompt_meta("Business Role Specialist", "Transcribe file."))
    def transcribe_file_prompt(
        audio_file: str,
        language: str = "",
        model: str = "base",
    ) -> str:
        """
        Generates a prompt for transcribing a specific audio file.
        """
        return f"Transcribe the audio file '{audio_file}'. Language: '{language}', Model: '{model}'. Use the `transcribe_audio` tool with `audio_file`."

    @mcp.prompt(meta=_prompt_meta("Business Role Specialist", "Record and transcribe."))
    def record_and_transcribe_prompt(
        record_seconds: int,
        language: str = "",
        model: str = "base",
    ) -> str:
        """
        Generates a prompt for recording from the microphone and transcribing.
        """
        return f"Record audio for {record_seconds} seconds and transcribe it. Language: '{language}', Model: '{model}'. Use the `transcribe_audio` tool with `record_seconds`."

    @mcp.prompt(meta=_prompt_meta("Business Role Specialist", "Translate audio."))
    def translate_audio_prompt(
        audio_file: str,
        model: str = "base",
    ) -> str:
        """
        Generates a prompt for transcribing an audio file and translating it to English.
        """
        return f"Transcribe and translate the audio file '{audio_file}' to English. Model: '{model}'. Use the `transcribe_audio` tool with `task='translate'`."


def load_transcript(path: Path) -> dict:
    """Read one exported transcript JSON; raise ValueError when unreadable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"TRANSCRIPT_UNREADABLE {Path(path).name}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError(f"TRANSCRIPT_UNREADABLE {Path(path).name}: no segments list")
    return data


def _check_recording_id(recording_id: str) -> None:
    if (
        not recording_id
        or len(recording_id) > 255
        or "/" in recording_id
        or "\\" in recording_id
        or recording_id in {".", ".."}
    ):
        raise ValueError("INVALID_RECORDING_ID recording_id is not a valid id")


def _parse_date(value: str | None) -> datetime.date | None:
    if value is None:
        return None
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"INVALID_DATE_RANGE {value!r} is not YYYY-MM-DD") from exc


def _transcript_date(path: Path) -> str:
    stamp = datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.UTC)
    return stamp.date().isoformat()


def _transcript_text(data: dict) -> str:
    return " ".join(str(seg.get("text", "")) for seg in data["segments"])


def register_transcript_tools(mcp: FastMCP):
    """Register the read-only transcript list and get tools."""
    read_only = {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }

    @mcp.tool(annotations={"title": "List Transcripts", **read_only})
    async def list_transcripts(
        recording_id: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 100,
    ) -> dict:
        """List exported transcripts, filtered by recording id and modification date range."""
        if recording_id is not None:
            _check_recording_id(recording_id)
        start, end = _parse_date(date_from), _parse_date(date_to)
        if start and end and start > end:
            raise ValueError("INVALID_DATE_RANGE date_from is after date_to")
        if not 1 <= limit <= 500:
            raise ValueError("LIMIT_OUT_OF_RANGE limit must be 1 to 500")
        directory = Path(DEFAULT_TRANSCRIBE_DIRECTORY)
        rows: list[dict] = []
        for path in directory.glob("*.json") if directory.is_dir() else []:
            if recording_id is not None and path.stem != recording_id:
                continue
            day = _transcript_date(path)
            if start and day < start.isoformat():
                continue
            if end and day > end.isoformat():
                continue
            try:
                text = _transcript_text(load_transcript(path))
            except ValueError:
                continue
            rows.append({"id": path.stem, "date": day, "text": text})
        rows.sort(key=lambda r: r["id"])
        rows.sort(key=lambda r: r["date"], reverse=True)
        return {"items": rows[:limit], "truncated": len(rows) > limit}

    @mcp.tool(annotations={"title": "Get Transcript", **read_only})
    async def get_transcript(recording_id: str) -> dict:
        """Read one exported transcript by recording id with its segments."""
        _check_recording_id(recording_id)
        path = Path(DEFAULT_TRANSCRIBE_DIRECTORY) / f"{recording_id}.json"
        if not path.is_file():
            raise ValueError(f"TRANSCRIPT_NOT_FOUND {recording_id}")
        data = load_transcript(path)
        return {
            "id": recording_id,
            "date": _transcript_date(path),
            "text": _transcript_text(data),
            "segments": [
                {
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "no_speech_prob": seg.get("no_speech_prob"),
                }
                for seg in data["segments"]
            ],
        }


class _ContextEngine:
    """The engine client of the process-installed ingest service, bound on first use.

    The tenant comes from the verified connection the service holds, never from
    tool arguments.
    """

    async def meeting_transcript_revision(self, request: Any) -> Any:
        import asyncio

        from scion_sdk.ingest import current_ingest

        service = current_ingest()
        client = service._transport._client
        call = client.meeting_transcript_revision(request)
        loop = service._loop
        if loop is None:
            return await call
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call, loop))


def register_meeting_segment_tools(mcp: FastMCP):
    """Register the SDK meeting transcript tools (append, correct, finalize, get final)."""
    import time

    from scion_sdk.meeting import MeetingTranscriptClient
    from scion_sdk.meeting.tools import register_meeting_tools

    register_meeting_tools(
        mcp,
        MeetingTranscriptClient(
            _ContextEngine(),
            clock_ms=lambda: int(time.time() * 1000),
            provenance_ref="audio-transcriber",
        ),
    )


def register_misc_tools(mcp: FastMCP):
    """Register miscellaneous tools like health check."""

    @mcp.tool(
        annotations={
            "title": "Transcription Engine Health",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )
    async def health_check() -> dict:
        """Report the transcription engine's state without loading a model.

        Reads which Whisper backends are importable, whether ffmpeg is on the
        path, the default model and the transcription directory. Changes nothing.
        """
        return engine_health()

    @mcp.tool(tags={"misc", "kg"})
    async def audio_ingest_transcription(
        audio_file: str = Field(
            description="Path to the audio/video file to transcribe and ingest.",
        ),
        model: str = Field(
            default=DEFAULT_WHISPER_MODEL,
            description="Whisper model to use (e.g., 'base', 'small', 'large-v3').",
        ),
        language: str | None = Field(
            default=None,
            description="Language code (e.g. 'en'); auto-detected if omitted.",
        ),
        task: str = Field(
            default="transcribe",
            description="Whisper task: 'transcribe' or 'translate' (to English).",
        ),
        ctx: Context | None = Field(
            default=None, description="MCP context for progress reporting."
        ),
    ) -> dict:
        """Transcribe an audio file and natively ingest it into the knowledge graph.

        Runs Whisper on ``audio_file`` and pushes the result across modalities: the raw
        audio as a shared ``:AssetOccurrence`` blob, the transcript text as a ``:Document``,
        and the Whisper segments as ``:TranscriptSegment`` nodes. Best-effort: the
        ``ingested`` key is ``None`` when no engine is reachable.
        CONCEPT:AU-KG.ingest.enterprise-source-extractor.
        """
        from pathlib import Path

        from audio_transcriber.kg_ingest import _ext_id

        if not audio_file or not Path(audio_file).exists():
            raise ValueError("Configured audio file was not found")

        transcriber = AudioTranscriber(
            model=model,
            file=audio_file,
            logger=logger,
            ingest_to_kg=True,
        )
        result = transcriber.transcribe(language=language, task=task)

        text = (result.get("text") or "").strip()
        kg = transcriber.last_kg_result
        transcript_id = (
            kg["transcript_id"]
            if kg
            else f"audio:transcript:{_ext_id(transcriber.title)}"
        )
        documents = [
            {
                "id": transcript_id,
                "title": transcriber.title,
                "text": text,
                "language": result.get("language"),
                "duration": result.get("duration"),
            }
        ]
        return {
            "audio_file": audio_file,
            "transcript": text,
            "documents": documents,
            "ingested": kg,
        }
