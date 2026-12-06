"""Deterministic classification of transcript text into structured commands."""

import re

from app.models import Command, CommandType


class CommandRouter:
    """Classify transcript text without invoking any external capability."""

    # Lifecycle commands take precedence, followed by the most specific
    # capability request and finally the broader scene/object questions.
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
        "read this for me",
        "what does this text say",
        "can you read this",
        "can you read the sign",
        "read what's written here",
        "read whats written here",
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
        "what's in front",
        "what is in front",
        "tell me what you see",
        "what objects can you see",
        "what is around me",
    }
    _VISION_QUESTION_PHRASES = {
        "what is this",
        "what's this",
        "what is that",
        "what's that",
        "what is this object",
        "tell me about this",
        "tell me about this object",
        "describe this",
        "describe this object",
        "so what is this",
        "can you tell me what this is",
        "describe this image",
        "what's in this picture",
        "describe what you see",
        "tell me about this image",
    }
    _RELATIONSHIP_QUERY_PHRASES = {
        "what is the person holding",
        "what is the person carrying",
        "what is that person holding",
        "what is the man holding",
        "what is the woman holding",
        "what is he holding",
        "what is she holding",
        "what object is the person holding",
        "what is in my hand",
        "what's in my hand",
        "what am i holding",
        "what object am i holding",
        "can you tell me what i'm holding",
        "can you tell me what im holding",
        "what is this in my hand",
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
            elif self._is_object_verification(normalized_text):
                action = CommandType.OBJECT_VERIFICATION
            elif self._is_relationship_query(normalized_text):
                action = CommandType.RELATIONSHIP_QUERY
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

    @classmethod
    def _is_relationship_query(cls, text: str) -> bool:
        if text in cls._RELATIONSHIP_QUERY_PHRASES:
            return True
        return bool(
            re.fullmatch(
                r"what(?: is|'s) (?:the person|that person|the man|the woman|he|she) "
                r"(?:holding|carrying)",
                text,
            )
        )

    @staticmethod
    def _is_object_verification(text: str) -> bool:
        return bool(
            re.fullmatch(
                r"is (?:this|that)(?: object)? (?:a|an) [a-z][a-z -]*",
                text,
            )
            or re.fullmatch(
                r"could (?:this|that) be (?:a|an) [a-z][a-z -]*",
                text,
            )
            or re.fullmatch(r"does this look like (?:a|an) [a-z][a-z -]*", text)
        )
