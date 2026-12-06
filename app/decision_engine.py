from app.models import CapabilityType, Command, CommandType, ExecutionDecision


class DecisionEngine:
    """Map a normalized user command to the capability that should handle it."""

    @staticmethod
    def _vision_instruction(command_type: CommandType) -> str | None:
        if command_type is CommandType.VISION_QUESTION:
            return (
                "You are VisionGuide, a visual assistant. Answer the user's question using "
                "only what can be determined from the provided image. Give a concise answer "
                "in 1 to 2 short sentences. Use plain text that is natural for spoken "
                "answers and TTS-friendly. No Markdown. No bullets or unnecessary introductory "
                "phrases. Do not invent details; acknowledge uncertainty when appropriate."
            )
        if command_type is CommandType.OBJECT_VERIFICATION:
            return (
                "Determine whether the object or condition asked about is visible in the image. "
                "Answer directly with yes or no and a brief clarification when necessary. "
                "If uncertain, acknowledge that uncertainty. Use concise plain text suitable "
                "for speech. No Markdown. No bullets. Do not invent details."
            )
        if command_type is CommandType.RELATIONSHIP_QUERY:
            return (
                "Focus on the relevant person, action, object, or spatial relation in the image. Identify the "
                "relationship or interaction, such as what a person is holding, carrying, "
                "wearing, using, eating, drinking, doing, building, sitting on, standing near, "
                "working on, looking at, or where a visible object is relative to another. "
                "For a handheld question, focus on identifying the object the user appears to "
                "be holding. Answer only what is visually supported, avoid unrelated scene "
                "description, and do not invent distances or relationships. If uncertain, say "
                "so. Use concise plain text suitable for speech. No Markdown. No bullets."
            )
        return None

    def decide(self, command: Command) -> ExecutionDecision:
        if not isinstance(command, Command):
            raise TypeError("command must be a Command")

        if command.action == CommandType.OBJECT_QUERY:
            return ExecutionDecision(
                capability=CapabilityType.OBJECT_DETECTION,
                requires_frame=True,
                requires_question=False,
                question=None,
                instruction=None,
            )

        if command.action == CommandType.READ_TEXT:
            return ExecutionDecision(
                capability=CapabilityType.OCR,
                requires_frame=True,
                requires_question=False,
                question=None,
                instruction=None,
            )

        if command.action in {
            CommandType.VISION_QUESTION,
            CommandType.RELATIONSHIP_QUERY,
            CommandType.OBJECT_VERIFICATION,
        }:
            return ExecutionDecision(
                capability=CapabilityType.VISION_QUESTION,
                requires_frame=True,
                requires_question=True,
                question=command.raw_input,
                instruction=self._vision_instruction(command.action),
            )

        if command.action in {
            CommandType.STATUS,
            CommandType.HELLO,
            CommandType.EXIT,
            CommandType.CAMERA_ON,
            CommandType.CAMERA_OFF,
        }:
            return ExecutionDecision(
                capability=CapabilityType.NO_ACTION,
                requires_frame=False,
                requires_question=False,
                question=None,
                instruction=None,
            )

        return ExecutionDecision(
            capability=CapabilityType.UNKNOWN,
            requires_frame=False,
            requires_question=False,
            question=None,
            instruction=None,
        )
