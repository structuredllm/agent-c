# Working with Agent-C

Agent-C checks proposed tool invocations against temporal policies. The host application owns model generation, tool execution, state snapshots, and session boundaries. Start with `llms-full.txt` for the Python API, policy syntax, and runnable examples.

## Repository map

Paths and commands below are relative to the repository root.

- `src/checker/` is the single implementation of the `agent-c` distribution. `pyproject.toml` maps the `agent_c` package to this directory. Import `agent_c`, not `checker` or `src.checker`.
- `src/checker/grammars.py`, `parsers.py`, and `parse_tree.py` define syntax, bindings, and expression types. `utils.py` checks observation availability. `agc_checker.py` encodes policies and invocations in Z3.
- `src/tests/checker/` contains standalone functional tests, including self-contained policy examples.
- `benchmarks/tau2-bench/` is a separate reference application. Its agent and domain policies live under `src/tau2/agent/` in that project. Follow its local `AGENTS.md` files when working there. Agent-C integration tests live in `src/tests/benchmarks/tau2/` at the repository root.

## Development

Use Python 3.11 or newer. For checker work, run:

```sh
python -m pip install -e .
python -m unittest discover -s src/tests/checker -b
```

With τ² and its decoding dependencies installed, run the offline integration tests separately:

```sh
python -m unittest discover -s src/tests/benchmarks/tau2 -b
```

The offline tests do not require a model server or API credentials. The benchmark smoke script runs real inference; it is not a unit test.

## Review checklist

- Keep benchmark-specific tool names, models, and state evaluation out of the checker. Do not copy the checker into a benchmark.
- Use one checker per sequential session. `check()` commits on success. Never call it to preview a proposal and then call it again to execute the same proposal.
- Test a rejected proposal followed by a valid one. Check that only the accepted call appears in the trace and that the runner receives exactly the checked arguments.
- For stateful policies, test both true and false observations, including a change in state between calls. For outputs, test both successful and unsuccessful results.
- For future obligations, test `can_end()` before and after the obligation is fulfilled. Only `z3.sat` permits a safe end.

## Agent resources

- `llms.txt` indexes the API, policy examples, and tool-specific instructions.
- `.agents/skills/agent-c/SKILL.md` describes how to write and test a policy.
- GitHub Copilot instructions live in `.github/copilot-instructions.md` and Cursor rules in `.cursor/rules/agent-c.mdc`.
