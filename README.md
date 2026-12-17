# Audio Transcriber

[Pages](https://knuckles-team.github.io/audio-transcriber/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=audio-transcriber) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/audio-transcriber)](https://pypi.org/project/audio-transcriber/) [![License](https://img.shields.io/pypi/l/audio-transcriber)](LICENSE) [![CI](https://github.com/Knuckles-Team/audio-transcriber/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/audio-transcriber/actions/workflows/connector.yml)

Turn audio and video recordings into text with timestamps, record from a microphone, and keep meeting transcripts you can read back later.

## What you can ask

- Transcribe this MP3 of yesterday's call and give me the text with timestamps.
- Record thirty seconds from my microphone and tell me what was said.
- List the transcripts I exported this week and show me the one for recording standup-0612.

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Audio Transcriber tools")`. Arbora serves this connector as the fleet server `audio-transcriber`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `audio-transcriber`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install audio-transcriber
audio-transcriber --transport stdio
```

## Example

Lists the transcripts already exported, with their recording ids; nothing is changed.

```python
act(
    op="fleet.call",
    params={
        "server": "audio-transcriber",
        "tool": "list_transcripts",
        "arguments": {},
    },
)
```

## Tools by purpose

18 tools; 5 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Transcribe | Turn an audio or video file or an uploaded recording into text with detected language and segment timestamps. | `audio_transcriber_transcribe`, `transcribe_audio`, `transcribe_media_transcribe_segments` |
| Record | Record from the microphone for a set time or until stopped, and save the recording as a WAV file. | `audio_transcriber_initiate_stream`, `audio_transcriber_record`, `audio_transcriber_save_stream`, `audio_transcriber_stop_stream` |
| Transcripts | Export a transcription to files and list or read the transcripts already exported. | `audio_transcriber_export` |
| Meetings | Add transcript segments to a meeting as it goes, correct them, then seal and read back the final transcript. | `meeting_append`, `meeting_correct`, `meeting_finalize` |
| Voice conversation | Talk with a voice server over a WebSocket connection. | `audio_transcriber_interact` |
| Knowledge graph | Transcribe an audio file and load the result into the knowledge graph. | `audio_ingest_transcription` |
| Health | Report the state of the transcription engine without loading a model. | none |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `WHISPER_MODEL` | no | Whisper model size used for transcription; defaults to base. |
| `TRANSCRIBE_DIRECTORY` | no | Folder where exported transcripts are written and read. |
| `SPEECH_MAX_BYTES` | no | Largest uploaded recording accepted, in bytes. |
| `SPEECH_MAX_DURATION_S` | no | Longest recording accepted, in seconds. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
