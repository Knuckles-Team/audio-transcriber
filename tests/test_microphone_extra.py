"""CONN-AUDIO-TRANSCRIBER-R003: the microphone extra stays declared."""

import pytest
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.spec("CONN-AUDIO-TRANSCRIBER-R003")
def test_microphone_extra_is_declared():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extra = project["optional-dependencies"]["microphone"]
    assert any(dep.startswith("pyaudio") for dep in extra)


@pytest.mark.spec("CONN-AUDIO-TRANSCRIBER-R003")
def test_pr_workflow_omits_the_microphone_extra():
    workflow = (ROOT / ".github/workflows/connector.yml").read_text()
    sync_args = [line for line in workflow.splitlines() if "sync-args" in line]
    assert sync_args and all("microphone" not in line for line in sync_args)
