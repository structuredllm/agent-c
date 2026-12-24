# Agent-C code and review instructions

- Use `from agent_c import AgentCChecker`. The `agent-c` distribution maps `agent_c` directly to `src/checker/`. Keep the checker independent of τ², CRANE, and model SDKs.
- Look up the concrete DSL in `llms-full.txt` and `src/checker/grammars.py`. Check tool and argument names against the registry. Bind distinct variables in patterns, then compare them in predicates.
- Preserve the execution order: validate a complete call, evaluate all current state observations, call `check()` once, execute only on `True`, then register any required output. Successful checks commit. A rejected proposal must not advance history.
- Treat missing observations as an integration error, not as negative evidence. Keep historical arguments from the same invocation together. A required output is a string at a zero-based committed index; missing and empty are different.
- Check actual session termination against `z3.sat`. Do not treat a timeout or an unknown result as permission.
- Put standalone functional tests in `src/tests/checker/` and Agent-C-specific τ² tests in `src/tests/benchmarks/tau2/`. Include a rejected trace and an accepted trace. Avoid live model calls in offline tests.

Run `python -m unittest discover -s src/tests/checker -b` from the repository root after installing the project. Run the benchmark tests separately in an environment with τ² and its decoding dependencies.
