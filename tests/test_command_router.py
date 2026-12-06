import unittest

from app.command_router import CommandRouter
from app.models import CommandType


class CommandRouterTest(unittest.TestCase):
    def setUp(self):
        self.router = CommandRouter()

    def test_normalizes_and_preserves_transcript(self):
        command = self.router.route("  WHAT   IS   IN FRONT OF ME?!  ")

        self.assertEqual(command.raw_input, "  WHAT   IS   IN FRONT OF ME?!  ")
        self.assertEqual(command.normalized_text, "what is in front of me")
        self.assertEqual(command.action, CommandType.OBJECT_QUERY)

    def test_lifecycle_commands(self):
        cases = (
            ("status", CommandType.STATUS),
            ("Status", CommandType.STATUS),
            ("hello", CommandType.HELLO),
            ("quit", CommandType.EXIT),
            ("exit", CommandType.EXIT),
        )

        for transcript, expected_action in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(self.router.route(transcript).action, expected_action)

    def test_object_queries(self):
        cases = (
            "What is in front of me?",
            "What's in front of me?",
            "What can you see!",
            "What do you see?",
            "WHAT OBJECTS ARE AROUND ME!",
            "what objects are nearby;",
            "What do you see around me?",
            "Describe the objects in front of me.",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.OBJECT_QUERY,
                )

    def test_read_text_queries(self):
        cases = (
            "Read this",
            "Read the sign",
            "What does this say?",
            "Read the text!",
            "What does this sign say?",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.READ_TEXT,
                )

    def test_vision_questions(self):
        cases = (
            "What is this?",
            "So what is this?",
            "What's this?",
            "Tell me about this",
            "Can you tell me what this is?",
            "Describe this image",
            "What's in this picture?",
            "Tell me about this image",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.VISION_QUESTION,
                )

    def test_relationship_queries_include_handheld_questions(self):
        cases = (
            "What is the person holding?",
            "What is the man holding?",
            "What is the woman holding?",
            "What is he holding?",
            "What is she holding?",
            "What is that person carrying?",
            "What object is the person holding?",
            "What is in my hand?",
            "What's in my hand?",
            "What am I holding?",
            "What object am I holding?",
            "Can you tell me what I'm holding?",
            "What is this in my hand?",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.RELATIONSHIP_QUERY,
                )

    def test_object_verification_queries(self):
        cases = (
            "Is this a book?",
            "Is this a bottle?",
            "Is that a phone?",
            "Is this object a bottle?",
            "Could this be a book?",
            "Does this look like a phone?",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.OBJECT_VERIFICATION,
                )

    def test_natural_object_queries(self):
        cases = (
            "What's in front?",
            "What is in front?",
            "What can you see?",
            "Tell me what you see",
            "What objects are around me?",
            "What is around me?",
            "What objects can you see?",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.OBJECT_QUERY,
                )

    def test_natural_read_text_queries(self):
        cases = (
            "Read this for me",
            "What does this text say?",
            "Can you read this?",
            "Can you read the sign?",
            "Read what's written here",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.READ_TEXT,
                )

    def test_read_text_takes_precedence_over_generic_vision_wording(self):
        command = self.router.route("What does this sign say?")

        self.assertEqual(command.action, CommandType.READ_TEXT)

    def test_unknown_and_blank_input(self):
        for transcript in (
            "play music",
            "",
            "   ",
            "is this working",
            "what is the person near",
            "tell me something interesting",
        ):
            with self.subTest(transcript=transcript):
                command = self.router.route(transcript)
                self.assertEqual(command.action, CommandType.UNKNOWN)

    def test_non_string_input_raises_type_error(self):
        for transcript in (None, 42, []):
            with self.subTest(transcript=transcript):
                with self.assertRaisesRegex(
                    TypeError, "transcript must be a string"
                ):
                    self.router.route(transcript)


if __name__ == "__main__":
    unittest.main()
