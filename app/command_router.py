"""Deterministic classification of transcript text into structured commands."""

import re

from app.models import Command, CommandType


class CommandRouter:
    """Classify transcript text without invoking any external capability."""

    _CAMERA_ON_COMMANDS = {
        "camera on",
        "turn camera on",
        "turn on camera",
        "turn on the camera",
        "start camera",
        "start the camera",
        "enable camera",
        "enable the camera",
        "enable vision",
        "turn on vision",
        "start vision",
        "activate camera",
        "activate the camera",
        "turn on camera please",
        "turn on the camera please",
        "start the camera please",
    }
    _CAMERA_OFF_COMMANDS = {
        "camera off",
        "turn camera off",
        "turn off camera",
        "turn off the camera",
        "stop camera",
        "stop the camera",
        "disable camera",
        "disable the camera",
        "disable vision",
        "turn off vision",
        "stop vision",
        "deactivate camera",
        "deactivate the camera",
        "turn off camera please",
        "turn off the camera please",
        "stop the camera please",
    }
    _POLITE_PREFIXES = ("please ", "can you ", "could you ")
    _CONVERSATIONAL_PREFIXES = (
        "now ",
        "so ",
        "and ",
        "then ",
        "okay ",
        "ok ",
        "well ",
    )
    # Safety/control intents take precedence over greetings and visual requests.
    _LIFECYCLE_COMMANDS = {
        "status": CommandType.STATUS,
        "hello": CommandType.HELLO,
        "hi": CommandType.HELLO,
        "hi there": CommandType.HELLO,
        "hey": CommandType.HELLO,
        "hey there": CommandType.HELLO,
        "hello there": CommandType.HELLO,
        "good morning": CommandType.HELLO,
        "good afternoon": CommandType.HELLO,
        "good evening": CommandType.HELLO,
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
        "what objects are in front of me",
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
        "what's around",
        "what is around",
        "can you tell me what's around",
        "can you tell me what is around",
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
        "describe what is in front of me",
        "describe what's in front of me",
        "so what is this",
        "can you tell me what this is",
        "describe this image",
        "what's in this picture",
        "describe what you see",
        "tell me about this image",
        "what am i looking at",
        "what am i looking at here",
        "what is in this picture",
        "what is in this image",
    }
    _RELATIONSHIP_VERBS = (
        "holding",
        "carrying",
        "wearing",
        "using",
        "doing",
        "building",
        "looking at",
        "eating",
        "drinking",
        "sitting on",
        "standing near",
        "working on",
        "interacting with",
    )
    _RELATIONSHIP_SUBJECTS = (
        "the person",
        "person",
        "that person",
        "a person",
        "the man",
        "man",
        "a man",
        "the woman",
        "woman",
        "a woman",
        "he",
        "she",
    )
    _RELATIONSHIP_QUERY_PHRASES = {
        "what is the person holding",
        "what is the person carrying",
        "what is the person wearing",
        "what is the person using",
        "what is the person doing",
        "what is the person building",
        "what is the person looking at",
        "what is the person eating",
        "what is the person drinking",
        "what is the person sitting on",
        "what is the person standing near",
        "what is the person working on",
        "what is the person interacting with",
        "what is that person holding",
        "what is the man holding",
        "what is the woman holding",
        "what is he holding",
        "what is she holding",
        "what is he doing",
        "what is she doing",
        "what is he wearing",
        "what is she wearing",
        "what is he working on",
        "what is she looking at",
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
        control_text = normalized_text
        while True:
            prefix = next(
                (
                    value
                    for value in self._POLITE_PREFIXES
                    if control_text.startswith(value)
                ),
                None,
            )
            if prefix is None:
                break
            control_text = control_text[len(prefix) :]

        action = None
        if control_text in self._CAMERA_ON_COMMANDS:
            action = CommandType.CAMERA_ON
        elif control_text in self._CAMERA_OFF_COMMANDS:
            action = CommandType.CAMERA_OFF
        if action is None:
            action = self._LIFECYCLE_COMMANDS.get(normalized_text)

        visual_text = normalized_text
        visual_text = re.sub(
            r"^(?:now|so|and|then|okay|ok|well),\s*",
            "",
            visual_text,
        )
        while True:
            prefix = next(
                (
                    value
                    for value in self._CONVERSATIONAL_PREFIXES
                    if visual_text.startswith(value)
                ),
                None,
            )
            if prefix is None:
                break
            visual_text = visual_text[len(prefix) :]
        if action is None:
            if visual_text in self._READ_TEXT_PHRASES:
                action = CommandType.READ_TEXT
            elif self._is_object_verification(visual_text):
                action = CommandType.OBJECT_VERIFICATION
            elif visual_text in self._OBJECT_QUERY_PHRASES:
                action = CommandType.OBJECT_QUERY
            elif self._is_relationship_query(visual_text):
                action = CommandType.RELATIONSHIP_QUERY
            elif visual_text in self._VISION_QUESTION_PHRASES:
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

        spatial_pattern = (
            r"(?:where(?: is|'s) (?:the )?[a-z][a-z0-9' -]*|"
            r"what(?: is|'s) (?:to the )?(?:left|right|beside|next to|near|"
            r"behind|in front of|above|below) (?:the )?[a-z][a-z0-9' -]*)"
        )
        if re.fullmatch(spatial_pattern, text):
            return True

        relationship_pattern = (
            r"what(?: is|'s) (?:"
            + "|".join(re.escape(v) for v in cls._RELATIONSHIP_SUBJECTS)
            + r") "
            r"(?:" + "|".join(re.escape(v) for v in cls._RELATIONSHIP_VERBS) + r")"
        )
        if re.fullmatch(relationship_pattern, text):
            return True

        handheld_pattern = (
            r"(?:what(?: is|'s) in my hand|"
            r"what object(?: is|'s) in my hand|"
            r"what am i holding(?: in my hand)?|"
            r"what object am i holding(?: in my hand)?|"
            r"can you tell me what (?:i(?:'m|m) holding(?: in my hand)?|"
            r"(?:is|'s) in my hand)|"
            r"what is this in my hand)"
        )
        return bool(re.fullmatch(handheld_pattern, text))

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
            or re.fullmatch(
                r"could (?:this|that) be (?:a|an) [a-z][a-z -]*",
                text,
            )
            or re.fullmatch(r"is this possibly (?:a|an) [a-z][a-z -]*", text)
            or re.fullmatch(r"does this look like (?:a|an) [a-z][a-z -]*", text)
        )
