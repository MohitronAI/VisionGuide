from app.application import (
    ApplicationState,
    VisionGuideApplication,
    configure_logging,
)


def main() -> int:
    configure_logging()
    application = VisionGuideApplication()
    application.initialize()

    try:
        print("VisionGuide is ready. Enter 'status', 'hello', or 'quit'.")
        while application.state is ApplicationState.RUNNING:
            try:
                command = input("> ")
            except EOFError:
                break
            response = application.handle_command(command)
            print(response)
            if command.strip().lower() in {"quit", "exit"}:
                break
    finally:
        application.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
