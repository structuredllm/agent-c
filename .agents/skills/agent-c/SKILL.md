---
name: agent-c
description: Write, validate, and test Agent-C temporal policies for Python tool-calling agents. Use for tool ordering, authorization from prior results, pre-call state checks, or obligations that must be fulfilled before a session ends.
---

# Enforce a tool-use policy with Agent-C

## 1. Identify the evidence

Ask for the exact tool names, required argument names and types, tool result strings, and the session boundary. Identify the event that needs protection and the evidence that should authorize it. A model saying that approval happened is not proof of approval. Use a trusted result or state observation when that distinction matters.

## 2. Choose the temporal relationship

- Every call must satisfy a predicate: `forall`.
- A call needs an earlier prerequisite: `before` (protected call first).
- A call creates a future obligation: `after` (trigger first).
- A pair must never occur in order: `~sequence` (earlier call first).
- For consecutive calls, use `just_before`, `just_after`, or `just_sequence`.
- A matching call must occur before the session ends: `exists`.

Bind named arguments to distinct variables and compare them in predicates. Use `.*` for ignored arguments. Never interpolate model-generated values into policy source. Pass those values in the invocation dictionary.

## 3. Construct and exercise the checker

Install the local project with `python -m pip install .` from its root. Here, `review` is a trusted tool whose result is either `approved` or `denied` for an immutable revision ID. The strings below simulate actual tool results.

```python
from agent_c import AgentCChecker

checker = AgentCChecker(
    {"review": {"revision": "int"}, "publish": {"revision": "int"}},
    """
    just_before(
        publish(revision=x), True,
        r:review(revision=y), x == y && output(r) == "approved"
    ) &&
    ~sequence(
        publish(revision=x), True,
        publish(revision=y), x == y
    )
    """,
)
publish = {"name": "publish", "arguments": {"revision": 7}}
review = {"name": "review", "arguments": {"revision": 7}}


def simulate_review(result):
    if checker.check(review):
        checker.add_output_constr(result, len(checker.trace) - 1)


print(checker.check(publish))  # False: no review
simulate_review("approved")
simulate_review("denied")
print(checker.check(publish))  # False: the earlier approval no longer suffices
simulate_review("approved")
print(checker.check({"name": "publish", "arguments": {"revision": 8}}))  # False: wrong revision
print(checker.check(publish))  # True: revision 7 was approved
simulate_review("approved")
print(checker.check(publish))  # False: revision 7 was already published
```

`just_before` requires the immediately preceding invocation to be an approving review of the same revision. Even a review of another revision breaks adjacency. `~sequence` limits each revision to one publish invocation per session.

## 4. Integrate the call boundary

1. Use one `AgentCChecker(tools, specs)` for the session. Initialize it with the entire policy, not one checker per rule.
2. Validate each complete proposal against the runner's schema. Compute every required `(function_name, argument_tuple, result)` observation from one pre-call snapshot. Include false results and all relevant historical bindings. Missing facts are unconstrained, not false.
3. Call `checker.check(event, observations)` once. Only `True` authorizes execution and already commits the invocation. On `False` or an exception, do not execute.
4. Execute with the same Python arguments. For tools in `checker.required_outputs`, record the actual string result with `checker.add_output_constr(result, len(checker.trace) - 1)` before checking another proposal. Never invent a missing result.
5. At the actual end of the session, require `checker.can_end() == sat` using `from z3 import sat`. A successful proposal alone does not discharge future obligations.

## 5. Deliver a testable policy

Return the registry, the policy, any state functions and output conventions the host must supply, and short accepted and rejected traces. Test the wrong identity or resource, not just a missing prerequisite. If future reasoning and state or output reads occur in the same policy, report the unsupported combination instead of silently dropping a rule or splitting enforcement across independent checkers.
