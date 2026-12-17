# CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Level | Setup and input | Expected observation | Evidence |
|---|---|---|---|---|---|
| T-001 | `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R001` | Unit | Every child row. | See each child. |  |
| T-002 | `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R001.1` | Unit | `tests/test_sdk_transport.py::test_secure_stream_uses_the_tls_profile` | A `wss://` connect passes the profile context, and a `ws://` connect passes none. |  |
| T-003 | `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R001.2` | Unit | `tests/test_sdk_transport.py::test_websockets_comes_from_the_sdk_stream_extra` | `pyproject.toml` pins no `websockets` and requests `scion-sdk[mcp,stream]`. |  |

## Row test entries

- `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R002`: `tests/test_scion_sdk_served.py::test_the_installed_scion_sdk_satisfies_every_declared_requirement` — reads every scion-sdk requirement from pyproject.toml, asserts the installed scion-sdk satisfies each, and drives the SDK RefusalError the served refusals ride on.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R002` | n/a: the row reads a manifest and the installed distribution, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: an unsatisfied requirement fails the bound test whole | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-AUDIO-TRANSCRIBER-SDK-CENTRALIZATION-R002` (the bound test fails when the installed scion-sdk leaves a declared range) |
