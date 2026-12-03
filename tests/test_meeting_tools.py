"""CONN-AUDIO-TRANSCRIBER-R004: the meeting segment tools are served from the SDK."""

from __future__ import annotations

import asyncio

import pytest
from fastmcp import Client
from scion_sdk.connector import build_server
from scion_sdk.meeting.tools import MEETING_TOOLS

from audio_transcriber import mcp_server

DIGEST = "d" * 64


class _Engine:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def __call__(self, request):
        self.requests.append(dict(request))
        return {"revision": request["new_revision"], "finalization_digest": DIGEST}


def _segment() -> dict:
    return {
        "tenant_id": "caller-tenant-from-argument",
        "meeting_id": "m-1",
        "segment_id": "s-0",
        "sequence": 0,
        "revision": 1,
        "start_ms": 0,
        "end_ms": 900,
        "speaker_ref": "spk-1",
        "text_digest": DIGEST,
    }


@pytest.mark.spec("CONN-AUDIO-TRANSCRIBER-R004")
def test_tools_listed_with_hints_and_tenant_from_context(monkeypatch):
    engine = _Engine()
    monkeypatch.setattr(
        mcp_server._ContextEngine, "meeting_transcript_revision", lambda s, r: engine(r)
    )
    monkeypatch.setattr(
        "scion_sdk.meeting.client.require_engine_capability", lambda method: None
    )

    async def scenario():
        _, mcp = build_server("audio_transcriber", command_args=[])
        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            appended = await client.call_tool(
                "meeting_append",
                {"segments": [_segment()]},
                raise_on_error=False,
            )
            return tools, appended

    tools, appended = asyncio.run(scenario())
    assert set(MEETING_TOOLS) <= set(tools)
    assert "transcribe_audio" in tools
    assert tools["meeting_get_final"].annotations.readOnlyHint is True
    for name in MEETING_TOOLS:
        assert "tenant_id" not in tools[name].inputSchema.get("properties", {})
    if engine.requests:
        assert all("tenant_id" not in r for r in engine.requests)
    else:  # the segment model refused the caller-supplied tenant: nothing was sent
        assert appended.is_error
