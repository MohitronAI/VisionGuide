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
            ("Hi", CommandType.HELLO),
            ("Hi there", CommandType.HELLO),
            ("hey", CommandType.HELLO),
            ("Good morning", CommandType.HELLO),
            ("quit", CommandType.EXIT),
            ("exit", CommandType.EXIT),
        )

        for transcript, expected_action in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(self.router.route(transcript).action, expected_action)

    def test_object_queries(self):
        cases = (
            "What is in front of me?",
            "What objects are in front of me?",
            "What's in front of me?",
            "What can you see!",
            "What do you see?",
            "WHAT OBJECTS ARE AROUND ME!",
            "what objects are nearby;",
            "What do you see around me?",
            "Describe the objects in front of me.",
            "Now what can you see?",
            "Now, what can you see?",
            "Can you tell me what's around?",
            "What's around?",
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
            "What is that?",
            "Tell me about this",
            "Describe this.",
            "Describe what is in front of me",
            "Describe what's in front of me",
            "What am I looking at?",
            "What am I looking at here?",
            "Can you tell me what this is?",
            "Describe this image",
            "What's in this picture?",
            "What is in this picture?",
            "What is in this image?",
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
            "What is the person carrying?",
            "What is the person wearing?",
            "What is the person using?",
            "What is the person doing?",
            "What is the person building?",
            "What is the person looking at?",
            "What is the person eating?",
            "What is the person drinking?",
            "What is the person sitting on?",
            "What is the person standing near?",
            "What is the person working on?",
            "What is the person interacting with?",
            "What is the man holding?",
            "What is the woman holding?",
            "What is he holding?",
            "What is she holding?",
            "What is he doing?",
            "What is she wearing?",
            "What is he working on?",
            "What is she looking at?",
            "What is that person carrying?",
            "What object is the person holding?",
            "What is in my hand?",
            "What's in my hand?",
            "What am I holding?",
            "What am I holding in my hand?",
            "What object am I holding?",
            "What object is in my hand?",
            "Can you tell me what I'm holding?",
            "Can you tell me what is in my hand?",
            "Can you tell me what I'm holding in my hand?",
            "What is this in my hand?",
            "Where is the bottle?",
            "What's beside the phone?",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.RELATIONSHIP_QUERY,
                )

    def test_camera_controls_take_priority_and_accept_polite_variants(self):
        cases = (
            ("Turn on the camera", CommandType.CAMERA_ON),
            ("Turn on the camera please", CommandType.CAMERA_ON),
            ("Start the camera", CommandType.CAMERA_ON),
            ("Enable vision", CommandType.CAMERA_ON),
            ("Please turn on camera", CommandType.CAMERA_ON),
            ("Turn off the camera", CommandType.CAMERA_OFF),
            ("Turn off the camera please", CommandType.CAMERA_OFF),
            ("Stop the camera", CommandType.CAMERA_OFF),
            ("Disable vision", CommandType.CAMERA_OFF),
            ("Could you stop camera", CommandType.CAMERA_OFF),
        )

        for transcript, expected_action in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(self.router.route(transcript).action, expected_action)

    def test_unrelated_questions_remain_unknown(self):
        for transcript in ("Why is the sky blue?", "Can you play music?"):
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.UNKNOWN,
                )

    def test_handheld_variants_remain_conservative(self):
        cases = (
            "Is this",
            "I'm a holding",
            "This is the person holding you.",
            "Hold on.",
        )

        for transcript in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.UNKNOWN,
                )

    def test_relationship_and_other_query_regressions(self):
        cases = (
            ("What is the person holding?", CommandType.RELATIONSHIP_QUERY),
            ("What is person holding?", CommandType.RELATIONSHIP_QUERY),
            ("What is the person doing?", CommandType.RELATIONSHIP_QUERY),
            ("What is person doing?", CommandType.RELATIONSHIP_QUERY),
            ("What can you see?", CommandType.OBJECT_QUERY),
            ("What is this?", CommandType.VISION_QUESTION),
            ("Is this a book?", CommandType.OBJECT_VERIFICATION),
            ("What does this say?", CommandType.READ_TEXT),
        )

        for transcript, expected in cases:
            with self.subTest(transcript=transcript):
                self.assertEqual(self.router.route(transcript).action, expected)

    def test_relationship_matching_is_deterministic_and_conservative(self):
        cases = (
            "What's the person holding?",
            "What is a person building?",
            "What is the man drinking?",
            "What is the woman sitting on?",
            "What is the person doing right now",
        )

        for transcript in cases[:4]:
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.router.route(transcript).action,
                    CommandType.RELATIONSHIP_QUERY,
                )

        self.assertEqual(
            self.router.route(cases[4]).action,
            CommandType.UNKNOWN,
        )

    def test_relationship_queries_accept_common_article_omissions(self):
        cases = (
            "What is the person holding?",
            "What is person holding?",
            "What is a person holding?",
            "What is the man holding?",
            "What is man holding?",
            "What is the woman holding?",
            "What is woman holding?",
            "What is he holding?",
            "What is she holding?",
            "What is person doing?",
            "What is person wearing?",
            "What is person carrying?",
            "What is person building?",
            "What is person using?",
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
            "Could this be a bottle?",
            "Is this possibly a phone?",
            "Could that be a book?",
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
            "is this",
            "could this be",
            "is this possibly",
            "this",
            "person",
            "what",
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
