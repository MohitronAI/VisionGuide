"""Deterministic classification of transcript text into structured commands."""

import re

from app.models import Command, CommandType


class CommandRouter:
    """Classify transcript text without invoking any external capability."""

    _LIFECYCLE_COMMANDS = {
        "status": CommandType.STATUS,
        "hello": CommandType.HELLO,
        "quit": CommandType.EXIT,
        "exit": CommandType.EXIT,
    }
    _READ_TEXT_PHRASES = {
        "read this",
        "read the sign",
        "read that",
        "what does this say",
        "what is written here",
        "read the text",
        "what does this sign say",
    }
    _OBJECT_QUERY_PHRASES = {
        "what is in front of me",
        "what's in front of me",
        "what can you see",
        "what do you see",
        "what objects are around me",
        "what objects are nearby",
        "what do you see around me",
        "describe the objects in front of me",
    }
    _VISION_QUESTION_PHRASES = {
        "what is this",
        "describe this image",
        "what's in this picture",
        "describe what you see",
        "tell me about this image",
    }

    @staticmethod
    def _normalize(transcript: str) -> str:
        normalized = transcript.strip().lower()
        normalized = re.sub(r"[.!?,;:]+$", "", normalized)
        return " ".join(normalized.split())

    def route(self, transcript: str) -> Command:
        """Return a normalized command for a transcript."""
        if not isinstance(transcript, str):
            raise TypeError("transcript must be a string")

        normalized_text = self._normalize(transcript)
        action = self._LIFECYCLE_COMMANDS.get(normalized_text)
        if action is None:
            if normalized_text in self._READ_TEXT_PHRASES:
                action = CommandType.READ_TEXT
            elif normalized_text in self._OBJECT_QUERY_PHRASES:
                action = CommandType.OBJECT_QUERY
            elif normalized_text in self._VISION_QUESTION_PHRASES:
                action = CommandType.VISION_QUESTION
            else:
                action = CommandType.UNKNOWN

        return Command(
            raw_input=transcript,
            normalized_text=normalized_text,
            action=action,
        )
