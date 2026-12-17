"""Every prompt states what it changes and waits for approval on each destructive tool it names (CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R011)."""

from __future__ import annotations

import asyncio
import functools
import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.spec("CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R011")]

PROMPTS = Path(__file__).resolve().parents[1] / "audio_transcriber" / "prompts"
MARK = "Changes and approval:"
#: Tools the audit found able to send, publish, delete, pay, sign or run code,
#: or to overwrite existing data. Each must carry the destructive declaration
#: so the caller's approval rules apply.
DECLARED_GATED = ('audio_transcriber_interact',)


@functools.cache
def _served():
    from scion_sdk.connector import build_server

    mcp = build_server("audio_transcriber", command_args=[])[1]
    return {tool.name: tool for tool in asyncio.run(mcp.list_tools())}



def _destructive(tools) -> set[str]:
    return {
        name
        for name, tool in tools.items()
        if getattr(tool.annotations, "destructive_hint", None) is True
    }


def _documents() -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(PROMPTS.glob("*.json"))
    }


def approval_gaps(document: dict, destructive: set[str]) -> list[str]:
    """What a prompt lacks for the destructive tools it names."""
    agent = document.get("agent") or {}
    text = json.dumps(document)
    named = {t for t in destructive if t in text}
    listed = {
        entry.removeprefix("call ")
        for entry in (agent.get("guardrails") or {}).get("approval_required") or []
    }
    gaps = [f"{tool} is not listed for approval" for tool in sorted(named - listed)]
    directive = document.get("instructions", {}).get("core_directive", "")
    if named and "approval" not in directive.lower():
        gaps.append("the directive does not say approval is needed")
    return gaps


def test_every_gated_tool_carries_its_declaration():
    tools = _served()
    missing = [t for t in DECLARED_GATED if t not in tools]
    assert missing == [], missing
    assert set(DECLARED_GATED) <= _destructive(tools)


def test_every_prompt_waits_for_approval_on_the_destructive_tools_it_names():
    destructive = _destructive(_served())
    for name, document in _documents().items():
        assert approval_gaps(document, destructive) == [], name


def test_every_prompt_states_what_it_changes_and_what_waits():
    for name, document in _documents().items():
        directive = document["instructions"]["core_directive"]
        assert MARK in directive, name


def test_a_prompt_that_drops_the_approval_is_refused():
    destructive = sorted(_destructive(_served()))
    assert destructive, "the connector declares no destructive tool"
    tool = destructive[0]
    bare = {
        "instructions": {"core_directive": f"Call {tool} now."},
        "agent": {"tools": [tool], "guardrails": {"approval_required": []}},
    }
    assert approval_gaps(bare, {tool}) == [f"{tool} is not listed for approval", "the directive does not say approval is needed"]
    covered = {
        "instructions": {"core_directive": f"Call {tool} only after approval."},
        "agent": {"tools": [tool], "guardrails": {"approval_required": [f"call {tool}"]}},
    }
    assert approval_gaps(covered, {tool}) == []
