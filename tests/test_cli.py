from types import SimpleNamespace

from gitops_agent.cli import repl


def _make_input(responses):
    iterator = iter(responses)

    def input_fn(_prompt):
        return next(iterator)

    return input_fn


def test_repl_echoes_agent_response_and_exits_on_quit():
    outputs = []
    input_fn = _make_input(["hello", "quit"])

    def fake_run(agent, user_input, session):
        return SimpleNamespace(final_output=f"echo: {user_input}")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert outputs[0] == "GitOps Agent ready. Type 'exit' or 'quit' to stop."
    assert outputs[1] == "echo: hello"


def test_repl_ignores_blank_input():
    outputs = []
    input_fn = _make_input(["", "exit"])
    calls = []

    def fake_run(agent, user_input, session):
        calls.append(user_input)
        return SimpleNamespace(final_output="unused")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert calls == []


def test_repl_stops_on_eof():
    outputs = []

    def input_fn(_prompt):
        raise EOFError()

    def fake_run(agent, user_input, session):
        raise AssertionError("should not be called")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert outputs[-1] == ""
