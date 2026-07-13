from agents import Runner, SQLiteSession

from gitops_agent.agent import build_agent

EXIT_COMMANDS = {"exit", "quit"}


def repl(agent, session, input_fn=input, output_fn=print, run_fn=Runner.run_sync) -> None:
    output_fn("GitOps Agent ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_input = input_fn("> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return

        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            return

        try:
            result = run_fn(agent, user_input, session=session)
        except Exception as exc:
            output_fn(f"Error: {exc}")
            continue
        output_fn(result.final_output)


def main() -> None:
    agent = build_agent()
    session = SQLiteSession("gitops-agent-session")
    repl(agent, session)


if __name__ == "__main__":
    main()
