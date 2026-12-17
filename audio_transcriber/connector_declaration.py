"""What Audio Transcriber provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)

from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence=(
        "Turn audio and video recordings into text with timestamps, record from a microphone, "
        "and keep meeting transcripts you can read back later."
    ),
    asks=(
        "Transcribe this MP3 of yesterday's call and give me the text with timestamps.",
        "Record thirty seconds from my microphone and tell me what was said.",
        "List the transcripts I exported this week and show me the one for recording standup-0612.",
    ),
    example=ProfileExample(
        tool="list_transcripts",
        arguments={},
        text="Lists the transcripts already exported, with their recording ids; nothing is changed.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Transcribe",
            can_do="Turn an audio or video file or an uploaded recording into text with detected language and segment timestamps.",
            tools=(
                "transcribe_audio",
                "transcribe_speech",
                "transcribe_media_transcribe_segments",
                "audio_transcriber_transcribe",
            ),
        ),
        ProfilePurpose(
            purpose="Record",
            can_do="Record from the microphone for a set time or until stopped, and save the recording as a WAV file.",
            tools=(
                "audio_transcriber_record",
                "audio_transcriber_initiate_stream",
                "audio_transcriber_save_stream",
                "audio_transcriber_stop_stream",
            ),
        ),
        ProfilePurpose(
            purpose="Transcripts",
            can_do="Export a transcription to files and list or read the transcripts already exported.",
            tools=("audio_transcriber_export", "list_transcripts", "get_transcript"),
        ),
        ProfilePurpose(
            purpose="Meetings",
            can_do="Add transcript segments to a meeting as it goes, correct them, then seal and read back the final transcript.",
            tools=("meeting_*",),
        ),
        ProfilePurpose(
            purpose="Voice conversation",
            can_do="Talk with a voice server over a WebSocket connection.",
            tools=("audio_transcriber_interact",),
        ),
        ProfilePurpose(
            purpose="Knowledge graph",
            can_do="Transcribe an audio file and load the result into the knowledge graph.",
            tools=("audio_ingest_transcription",),
        ),
        ProfilePurpose(
            purpose="Health",
            can_do="Report the state of the transcription engine without loading a model.",
            tools=("health_check",),
        ),
    ),
    settings=(
        ProfileSetting(
            name="WHISPER_MODEL",
            required=False,
            meaning="Whisper model size used for transcription; defaults to base.",
            example="base",
        ),
        ProfileSetting(
            name="TRANSCRIBE_DIRECTORY",
            required=False,
            meaning="Folder where exported transcripts are written and read.",
            example="/path/to/transcripts",
        ),
        ProfileSetting(
            name="SPEECH_MAX_BYTES",
            required=False,
            meaning="Largest uploaded recording accepted, in bytes.",
            example="52428800",
        ),
        ProfileSetting(
            name="SPEECH_MAX_DURATION_S",
            required=False,
            meaning="Longest recording accepted, in seconds.",
            example="600",
        ),
    ),
)

DECLARATION = ConnectorDeclaration(
    title="Audio Transcriber",
    capabilities=(
        CapabilityClaim(id="voice", tool="transcribe_speech"),
    ),
    profile=PROFILE,
)
