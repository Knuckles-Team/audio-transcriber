"""TRANSCRIBE-R001: local-model speech transcription with egress controls."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import re
import socket
import wave
from pathlib import Path

import pytest

from audio_transcriber import speech_contract
from audio_transcriber.audio_transcriber import AudioTranscriber
from audio_transcriber.speech_contract import SpeechTranscript, transcribe_speech

PACKAGE = Path(__file__).resolve().parents[1] / "audio_transcriber"


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\x00\x00" * 3200)
    return buf.getvalue()


def _payload(raw: bytes) -> dict:
    return {
        "artifact_b64": base64.b64encode(raw).decode(),
        "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "media_type": "audio/wav",
    }


RESULT = {
    "text": " hello world ",
    "language": "en",
    "language_probability": 0.99,
    "duration": 0.2,
    "segments": [{"id": 0, "start": 0.0, "end": 0.2, "text": " hello world"}],
}


class _LocalBackend:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, path, **kwargs):
        self.calls += 1
        assert Path(path).exists()
        return dict(RESULT)


@pytest.fixture
def no_egress(monkeypatch):
    """Any outbound socket use fails the test."""
    attempts: list[object] = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("network egress attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    return attempts


def _transcriber(tmp_path, backend) -> AudioTranscriber:
    audio = tmp_path / "note.wav"
    audio.write_bytes(_wav())
    instance = object.__new__(AudioTranscriber)
    instance.ingest_to_kg = False
    instance.last_kg_result = None
    instance.logger = logging.getLogger("test")
    instance.file_path = audio
    instance.title = "note"
    instance.backend_instance = backend
    return instance


@pytest.mark.spec("TRANSCRIBE-R001")
@pytest.mark.spec("TRANSCRIBE-R001.1")
def test_transcription_local_inference_produces_text(tmp_path, no_egress):
    backend = _LocalBackend()
    result = _transcriber(tmp_path, backend).transcribe()
    assert result["text"].strip() == "hello world"
    assert backend.calls == 1
    assert no_egress == []


@pytest.mark.spec("TRANSCRIBE-R001.2")
def test_transcription_returns_text_only(tmp_path, no_egress):
    raw = _wav()
    backend = _LocalBackend()
    result = transcribe_speech(
        **_payload(raw), transcribe=lambda p, **kw: backend.transcribe(p, **kw)
    )
    dumped = result.model_dump_json()
    assert result.status == "ok" and result.text == "hello world"
    assert base64.b64encode(raw).decode() not in dumped
    assert "artifact_b64" not in dumped


@pytest.mark.spec("TRANSCRIBE-R001.3")
def test_transcription_sdk_contract(no_egress):
    backend = _LocalBackend()
    result = transcribe_speech(
        **_payload(_wav()), transcribe=lambda p, **kw: backend.transcribe(p, **kw)
    )
    assert isinstance(result, SpeechTranscript)
    assert result.schema_version == speech_contract.SCHEMA_VERSION
    assert SpeechTranscript.model_validate(result.model_dump()) == result
    assert result.source_digest == hashlib.sha256(_wav()).hexdigest()
    assert result.segments and result.segments[0].end_ms == 200


@pytest.mark.spec("TRANSCRIBE-R001.4")
def test_misconfigured_remote_endpoint_is_refused(monkeypatch, no_egress):
    def broken(path, **kwargs):
        raise RuntimeError("model could not be loaded")

    result = transcribe_speech(**_payload(_wav()), transcribe=broken)
    assert result.status == "refused"
    assert result.refusal_code == "TRANSCRIPTION_FAILED"
    assert result.text == ""
    # a remote endpoint cannot be configured: the package has no network client
    clients = re.compile(
        r"^\s*(import|from)\s+(requests|httpx|aiohttp|urllib\.request|openai)\b", re.M
    )
    for module in ("audio_transcriber.py", "speech_contract.py"):
        assert not clients.search((PACKAGE / module).read_text()), module
    # no backend importable: refusal before any transmission
    monkeypatch.setattr(
        AudioTranscriber,
        "_initialize_backend",
        lambda self, model, backend: (_ for _ in ()).throw(ImportError("no backend")),
    )
    monkeypatch.setattr(AudioTranscriber, "_check_ffmpeg", lambda self: None)
    monkeypatch.setattr(AudioTranscriber, "_get_default_device", lambda self: 0)
    with pytest.raises(ImportError):
        AudioTranscriber(file="x.wav")
    assert no_egress == []


@pytest.mark.spec("TRANSCRIBE-R001.5")
def test_transcription_local_positive_and_egress_negative(tmp_path, no_egress):
    positive = _transcriber(tmp_path, _LocalBackend()).transcribe()
    assert positive["text"].strip() == "hello world"

    class _Broken:
        def transcribe(self, path, **kwargs):
            raise RuntimeError("Model not loaded. Call load_model() first.")

    with pytest.raises(RuntimeError):
        _transcriber(tmp_path, _Broken()).transcribe()
    assert no_egress == []


@pytest.mark.spec("TRANSCRIBE-R001.6")
def test_transcription_local_egress_zero(monkeypatch, no_egress):
    import asyncio

    from audio_transcriber import mcp_server

    tools: dict = {}

    class _MCP:
        def tool(self, *args, **kwargs):
            def deco(fn):
                tools[kwargs.get("name", fn.__name__)] = fn
                return fn

            return deco

    mcp_server.register_speech_tools(_MCP())

    class _Fake:
        def __init__(self, **kwargs):
            self.backend_instance = _LocalBackend()

        def transcribe(self, **kwargs):
            return dict(RESULT)

    monkeypatch.setattr(mcp_server, "AudioTranscriber", _Fake)
    out = asyncio.run(
        tools["transcribe_speech"](
            **_payload(_wav()),
            language=None,
            task="transcribe",
            word_timestamps=False,
            diarize=False,
        )
    )
    assert out["status"] == "ok" and out["text"] == "hello world"
    assert SpeechTranscript.model_validate(out).status == "ok"
    assert no_egress == []
