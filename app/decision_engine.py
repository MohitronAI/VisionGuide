from app.models import CapabilityType, Command, CommandType, ExecutionDecision


class DecisionEngine:
    """Map a normalized user command to the capability that should handle it."""

    @staticmethod
    def _vision_instruction(command_type: CommandType) -> str | None:
        if command_type is CommandType.VISION_QUESTION:
            return (
                "You are VisionGuide, a visual assistant. Answer the user's question "
                "using only what can be determined from the provided image. Be concise, "
                "practical for spoken output, and do not invent details."
            )
        if command_type is CommandType.OBJECT_VERIFICATION:
            return (
                "Determine whether the object or condition asked about is visible in the "
                "image. Answer directly and briefly. If uncertain, say you are not certain. "
                "Do not invent details."
            )
        if command_type is CommandType.RELATIONSHIP_QUERY:
            return (
                "Focus on relationships between people and objects in the image, such as "
                "what a person is holding, carrying, wearing, or interacting with. Answer "
                "only what is visually supported. If uncertain, say so."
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
                question=command.normalized_text,
                instruction=self._vision_instruction(command.action),
            )

        if command.action in {
            CommandType.STATUS,
            CommandType.HELLO,
            CommandType.EXIT,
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
