# CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

Each task line reads `- [ ] T001 [P] [US1] <ID>-R012.4 description`. Order is producer first.

- [ ] T001 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R002 Transcript list/get operation by recording id and date.
- [x] T002 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R003 Expose avg_logprob (confidence) per transcript segment.
- [x] T003 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R001 Default content.
- [x] T004 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R004 Pack extends only the core ontology.
- [ ] T005 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R005 Serve the surface through the package aggregator: keep the declaration module as the re-export, keep the served surface byte-identical and bind the differential test.
- [ ] T006 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R006 Audio-Transcriber-Mcp Operator agent.
- [ ] T007 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R007 Audio Transcription Specialist agent.
- [ ] T008 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R008 The connector declares what it provides to the core.
- [ ] T009 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R011 Every prompt states what it changes and waits for approval on each destructive tool it names.
- [ ] T010 [US1] CONN-AUDIO-TRANSCRIBER-CONNECTOR-CONTENT-R013 Every hand-written tool states its effect: read, write or destructive.
