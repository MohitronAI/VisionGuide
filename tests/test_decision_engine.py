import unittest
from dataclasses import FrozenInstanceError

from app.command_router import CommandRouter
from app.decision_engine import DecisionEngine
from app.models import CapabilityType, Command, CommandType, ExecutionDecision


class DecisionEngineTest(unittest.TestCase):
    def setUp(self):
        self.router = CommandRouter()
        self.engine = DecisionEngine()

    def test_basic_mapping(self):
        object_query = self.engine.decide(self.router.route("What is in front of me?"))
        self.assertEqual(object_query.capability, CapabilityType.OBJECT_DETECTION)

        read_text = self.engine.decide(self.router.route("Read this"))
        self.assertEqual(read_text.capability, CapabilityType.OCR)

        vision_question = self.engine.decide(self.router.route("What is this?"))
        self.assertEqual(vision_question.capability, CapabilityType.VISION_QUESTION)

    def test_expanded_question_mapping_preserves_vision_capability(self):
        for transcript in (
            "What is the person holding?",
            "What is in my hand?",
            "Is this a book?",
        ):
            with self.subTest(transcript=transcript):
                decision = self.engine.decide(self.router.route(transcript))
                self.assertEqual(decision.capability, CapabilityType.VISION_QUESTION)
                self.assertTrue(decision.requires_frame)
                self.assertTrue(decision.requires_question)

    def test_question_instructions_are_task_aware(self):
        relationship = self.engine.decide(self.router.route("What is the person holding?"))
        verification = self.engine.decide(self.router.route("Is this a book?"))
        general = self.engine.decide(self.router.route("What is this?"))

        self.assertIn("relationship", relationship.instruction.lower())
        self.assertIn("holding", relationship.instruction.lower())
        self.assertIn("visible", verification.instruction.lower())
        self.assertIn("visual assistant", general.instruction.lower())
        self.assertIn("spoken", general.instruction.lower())
        self.assertIn("1 to 2 short sentences", general.instruction.lower())
        self.assertIn("plain text", general.instruction.lower())
        self.assertIn("no markdown", general.instruction.lower())
        self.assertIn("no bullets", general.instruction.lower())
        self.assertIn("no markdown", verification.instruction.lower())
        self.assertIn("handheld", relationship.instruction.lower())
        self.assertIn("avoid unrelated scene description", relationship.instruction.lower())
        self.assertEqual(relationship.question, "What is the person holding?")
        self.assertEqual(verification.question, "Is this a book?")
        self.assertEqual(general.question, "What is this?")

    def test_lifecycle_mapping(self):
        for transcript, expected in (
            ("status", CapabilityType.NO_ACTION),
            ("hello", CapabilityType.NO_ACTION),
            ("exit", CapabilityType.NO_ACTION),
            ("turn on the camera", CapabilityType.NO_ACTION),
            ("turn off the camera", CapabilityType.NO_ACTION),
        ):
            with self.subTest(transcript=transcript):
                decision = self.engine.decide(self.router.route(transcript))
                self.assertEqual(decision.capability, expected)

    def test_unknown_mapping(self):
        decision = self.engine.decide(self.router.route("play music"))
        self.assertEqual(decision.capability, CapabilityType.UNKNOWN)

    def test_frame_requirements(self):
        object_query = self.engine.decide(self.router.route("What is in front of me?"))
        read_text = self.engine.decide(self.router.route("Read the sign"))
        vision_question = self.engine.decide(self.router.route("What is this?"))

        self.assertTrue(object_query.requires_frame)
        self.assertTrue(read_text.requires_frame)
        self.assertTrue(vision_question.requires_frame)

        for transcript in ("status", "hello", "exit", "play music"):
            with self.subTest(transcript=transcript):
                decision = self.engine.decide(self.router.route(transcript))
                self.assertFalse(decision.requires_frame)

    def test_question_requirements(self):
        vision_question = self.engine.decide(self.router.route("What is this?"))
        self.assertTrue(vision_question.requires_question)
        self.assertEqual(vision_question.question, "What is this?")

        object_query = self.engine.decide(self.router.route("What is in front of me?"))
        self.assertFalse(object_query.requires_question)
        self.assertIsNone(object_query.question)

        read_text = self.engine.decide(self.router.route("Read this"))
        self.assertFalse(read_text.requires_question)
        self.assertIsNone(read_text.question)

        for transcript in ("status", "hello", "exit", "play music"):
            with self.subTest(transcript=transcript):
                decision = self.engine.decide(self.router.route(transcript))
                self.assertFalse(decision.requires_question)
                self.assertIsNone(decision.question)

    def test_models_and_immutability(self):
        decision = ExecutionDecision(
            capability=CapabilityType.OBJECT_DETECTION,
            requires_frame=True,
            requires_question=False,
            question=None,
        )
        self.assertIsInstance(decision, ExecutionDecision)
        self.assertEqual(decision.capability, CapabilityType.OBJECT_DETECTION)
        self.assertTrue(decision.requires_frame)
        self.assertFalse(decision.requires_question)
        self.assertIsNone(decision.question)

        with self.assertRaises(FrozenInstanceError):
            decision.capability = CapabilityType.UNKNOWN

    def test_invalid_input(self):
        for invalid in (None, "status", 42, []):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(TypeError, "command must be a Command"):
                    self.engine.decide(invalid)

    def test_isolation(self):
        self.assertIsInstance(self.engine, DecisionEngine)
        self.assertIsNotNone(self.engine.decide(Command(raw_input="status", action=CommandType.STATUS)))


if __name__ == "__main__":
    unittest.main()
