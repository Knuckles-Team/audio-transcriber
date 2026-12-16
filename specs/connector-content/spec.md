# CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT — The connector serves its packaged content

Part: conn.media.audio-transcriber — audio-transcriber

Owner: audio-transcriber. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`.

## Purpose and user stories

The `audio-transcriber-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

## Why a new spec

The specs of this repository were read; none owns this capability. This spec states it for this connector only.

## Scope and interfaces

In scope: the rows of [requirements.md](requirements.md). Out of scope: the SDK modules and the engine, which own the shared capabilities.

## User Scenarios & Testing

### User Story 1 - The connector serves its packaged content (Priority: P1)

The `audio-transcriber-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002` (transcript list/get operation by recording id and date) is exercised, **Then** transcript list/get operation by recording id and date.
2. **Given** the connector is configured, **When** the behaviour of row `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003` (expose avg_logprob (confidence) per transcript segment) is exercised, **Then** expose avg_logprob (confidence) per transcript segment.
3. **Given** the connector is configured, **When** the behaviour of row `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001` (default content) is exercised, **Then** `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Planned test: `tests/test_default_content_surfaces.py::test_default_content_lists_skill_and_ontology_resources_and_prompts`.
4. **Given** the connector is configured, **When** the behaviour of row `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004` (pack extends only the core ontology) is exercised, **Then** no core class or property is redeclared and no retired IRI base remains. Test: `tests/test_pack_extends_core.py::test_pack_declares_no_core_term`.

### Edge Cases

- If `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002` is not met, its proving test fails: transcript list/get operation by recording id and date.
- If `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003` is not met, its proving test fails: expose avg_logprob (confidence) per transcript segment.
- If `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001` is not met, its proving test fails: default content.
- If `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004` is not met, its proving test fails: pack extends only the core ontology.

## Requirements

- **FR-001**: Transcript list/get operation by recording id and date. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002`.
- **FR-002**: Expose avg_logprob (confidence) per transcript segment. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003`.
- **FR-003**: Default content. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001`.
- **FR-004**: Pack extends only the core ontology. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004`.

## Success Criteria

- **SC-001**: Transcript list/get operation by recording id and date. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002`.
- **SC-002**: Expose avg_logprob (confidence) per transcript segment. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003`.
- **SC-003**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Planned test: `tests/test_default_content_surfaces.py::test_default_content_lists_skill_and_ontology_resources_and_prompts`. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001`.
- **SC-004**: No pack term redeclares a core term and no retired IRI base remains. Rows: `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |

## Cross-connector use cases

The onboarding video family follows the fleet's shared video pattern: every connector commits its own narration source and digest record, the explainer-video production skill renders it offline, and the hosting rule owned in pipelines publishes it as a release asset. The competency questions below answer the family's own surface; no cross-connector join enters the source.

### CQ-1 What does the connector video state?

- Join keys: none — the narration source joins no ontology classes; the scene content digest is the family's only identity.
- OWL: none — the family declares no properties and enters no vocabulary; the words are prose, not triples.
- SHACL: none — no shapes are declared; the bound test holds the JSON shape and the sentence ceilings instead.
- UQL: none — no graph queries exist; the surface is the README embed and the release asset.
- Source: `docs/video/script.json` — one sentence per beat; every sentence echoes a beat of this repository's README and the bound test proves the grounding.

### CQ-2 Where does the video publish and who hosts it?

- Join keys: none — publication joins no classes; the release asset URL is the stable identity.
- OWL: none — the hosting rule declares no ontology; it is a publication policy.
- SHACL: none — the release procedure gates the assets, not a graph; the bound test holds the embed vectors.
- UQL: none — no graph queries exist; consumers read the README link.
- Hosting rule: pipelines' video hosting rule (cited in prose above) — the video publishes as a release asset of the dedicated immutable `video-<version>` release; the Pages deploy carries zero video bytes.

### CQ-3 When does the video re-render?

- Join keys: none — the re-render rule keys on the scene content digest alone.
- OWL: none — the digest is a hash of the committed JSON, not an ontology record.
- SHACL: none — the digest check in the bound test is the only shape the record holds.
- UQL: none — no graph queries exist; the suite reads the record directly.
- Digest: the scene content digest recorded in `docs/video/digest.json` is the SHA-256 of the canonical JSON of the two scene sources, hashed in name order.

Cross-repo ID: PIPE-PAGES-R071 (pipelines' video hosting rule — the release-asset publication of CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R007; it resolves against pipelines' main when its hosting PR merges).
