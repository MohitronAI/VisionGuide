from app.models import CapabilityType, Command, CommandType, ExecutionDecision


class DecisionEngine:
    """Map a normalized user command to the capability that should handle it."""

    def decide(self, command: Command) -> ExecutionDecision:
        if not isinstance(command, Command):
            raise TypeError("command must be a Command")

        if command.action == CommandType.OBJECT_QUERY:
            return ExecutionDecision(
                capability=CapabilityType.OBJECT_DETECTION,
                requires_frame=True,
                requires_question=False,
                question=None,
            )

        if command.action == CommandType.READ_TEXT:
            return ExecutionDecision(
                capability=CapabilityType.OCR,
                requires_frame=True,
                requires_question=False,
                question=None,
            )

        if command.action == CommandType.VISION_QUESTION:
            return ExecutionDecision(
                capability=CapabilityType.VISION_QUESTION,
                requires_frame=True,
                requires_question=True,
                question=command.normalized_text,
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
            )

        return ExecutionDecision(
            capability=CapabilityType.UNKNOWN,
            requires_frame=False,
            requires_question=False,
            question=None,
        )
