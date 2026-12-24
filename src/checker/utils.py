"""Static analysis of parsed Agent-C specifications."""

from collections.abc import Iterable

from .exceptions import NotEnforceableSpecError
from .parse_tree import (
    After, And, Before, BinaryOperator, Concat, EventWithConstraints, Exists,
    ForAll, Formula, FromState, Implies, JustAfter, JustBefore, JustSequence, Not, Or,
    Output, RegExMatch, Sequence, StateTransformedVar, Status, UnaryOperator, Variable,
)


def to_nnf(spec: Formula) -> Formula:
    """Normalize policy-level Boolean operators, treating temporal clauses as atoms."""

    def normalize(node, negated):
        if isinstance(node, Not):
            return normalize(node.operand, not negated)
        if isinstance(node, Implies):
            # A => B is ~A || B; its negation is A && ~B.
            op = And if negated else Or
            return op(normalize(node.left, not negated), normalize(node.right, negated))
        if isinstance(node, And):
            op = Or if negated else And
        elif isinstance(node, Or):
            op = And if negated else Or
        else:
            return Not(node) if negated else node
        return op(normalize(node.left, negated), normalize(node.right, negated))

    return normalize(spec, False)


def get_required_outputs(specs: Iterable[Formula]) -> set[str]:
    """Collect tool names whose outputs are read in the validated specifications."""
    tools = set()

    def visit(node, event=None):
        if isinstance(node, EventWithConstraints):
            # A label belongs only to this predicate, even if reused elsewhere.
            visit(node.constraint, node.event)
        elif isinstance(node, Output):
            if event is None or node.event_id != event.event_id:
                raise ValueError(f"{node} must occur in its own ev_constraint")
            tools.add(event.name)
        elif isinstance(node, (BinaryOperator, Concat)):
            visit(node.left, event)
            visit(node.right, event)
        elif isinstance(node, UnaryOperator):
            visit(node.expression, event)
        elif isinstance(node, RegExMatch):
            visit(node.string, event)
            visit(node.pattern, event)
        elif isinstance(node, (ForAll, Exists)):
            visit(node.evconstraint)
        elif isinstance(node, (Sequence, JustSequence)):
            for item in node.events:
                visit(item)
        elif isinstance(node, (Before, After, JustBefore, JustAfter)):
            visit(node.evconstraint1)
            visit(node.evconstraint2)

    for spec in specs:
        visit(spec)
    return tools


def validate_local_outputs(specs: Iterable[Formula]) -> None:
    """Check that output reads in an NNF policy refer to strictly earlier events."""

    def outputs(node):
        if isinstance(node, (Output, Status)):
            yield node
        elif isinstance(node, (BinaryOperator, Concat)):
            yield from outputs(node.left)
            yield from outputs(node.right)
        elif isinstance(node, UnaryOperator):
            yield from outputs(node.expression)
        elif isinstance(node, RegExMatch):
            yield from outputs(node.string)
            yield from outputs(node.pattern)

    def visit(spec, number):
        if isinstance(spec, (And, Or)):
            visit(spec.left, number)
            visit(spec.right, number)
            return

        negated = isinstance(spec, Not)
        clause = spec.operand if negated else spec
        source = f"spec {number}, {'~' if negated else ''}{type(clause).__name__}"
        # Only a positive Before's prerequisite or a prohibited sequence's
        # first event is strictly earlier than the invocation being checked.
        if isinstance(clause, (Before, JustBefore, After, JustAfter)):
            before = isinstance(spec, (Before, JustBefore))
            events = ((clause.evconstraint1, False), (clause.evconstraint2, before))
        elif isinstance(clause, (Sequence, JustSequence)):
            if len(clause.events) != 2:
                raise NotEnforceableSpecError(f"{source}: expected two events")
            first, second = clause.events
            events = ((first, negated), (second, False))
        elif isinstance(clause, (ForAll, Exists)):
            events = ((clause.evconstraint, False),)
        else:
            raise NotEnforceableSpecError(f"{source}: expected a temporal clause in NNF")

        labels = [item.event.event_id for item, _ in events]
        for item, historical in events:
            location = f"{source}, {item.event.name}"
            for term in item.event.args.values():
                for read in outputs(term):
                    raise NotEnforceableSpecError(f"{location}: {read} in argument pattern")
            for read in outputs(item.constraint):
                if isinstance(read, Status):
                    raise NotEnforceableSpecError(f"{location}: unsupported {read}")
                if read.event_id != item.event.event_id:
                    raise NotEnforceableSpecError(
                        f"{location}: {read} must occur in its own ev_constraint"
                    )
                if labels.count(read.event_id) > 1:
                    raise NotEnforceableSpecError(f"{location}: ambiguous label for {read}")
                if not historical:
                    raise NotEnforceableSpecError(
                        f"{location}: {read} requires a strictly earlier event"
                    )

    for number, spec in enumerate(specs, 1):
        visit(spec, number)


def validate_local_state(specs: Iterable[Formula]) -> None:
    """Check state timing and argument bindings in an NNF policy."""

    def state_reads(node):
        if isinstance(node, FromState):
            yield node
        elif isinstance(node, (BinaryOperator, Concat)):
            yield from state_reads(node.left)
            yield from state_reads(node.right)
        elif isinstance(node, UnaryOperator):
            yield from state_reads(node.expression)
        elif isinstance(node, RegExMatch):
            yield from state_reads(node.string)
            yield from state_reads(node.pattern)

    def visit(spec, number):
        if isinstance(spec, (And, Or)):
            visit(spec.left, number)
            visit(spec.right, number)
            return

        negated = isinstance(spec, Not)
        clause = spec.operand if negated else spec
        source = f"spec {number}, {'~' if negated else ''}{type(clause).__name__}"
        if isinstance(clause, (Before, JustBefore, After, JustAfter)):
            # Both predicates of a positive Before read the same current snapshot.
            before = isinstance(spec, (Before, JustBefore))
            events = ((clause.evconstraint1, before), (clause.evconstraint2, before))
        elif isinstance(clause, (Sequence, JustSequence)):
            if len(clause.events) != 2:
                raise NotEnforceableSpecError(f"{source}: expected two events")
            first, second = clause.events
            events = ((first, False), (second, negated))
        elif isinstance(clause, ForAll):
            events = ((clause.evconstraint, not negated),)
        elif isinstance(clause, Exists):
            events = ((clause.evconstraint, negated),)
        else:
            raise NotEnforceableSpecError(f"{source}: expected a temporal clause in NNF")

        # The second predicate can reference variables bound by the first.
        bound = set()
        for item, allowed in events:
            location = f"{source}, {item.event.name}"
            for term in item.event.args.values():
                if isinstance(term, Variable):
                    bound.add(term.name)
                for read in state_reads(term):
                    raise NotEnforceableSpecError(f"{location}: {read} in argument pattern")
            for read in state_reads(item.constraint):
                if not allowed:
                    raise NotEnforceableSpecError(
                        f"{location}: {read} must be evaluated at the current trigger"
                    )
                if not isinstance(read.term, StateTransformedVar):
                    raise NotEnforceableSpecError(f"{location}: {read} requires a state function")
                for arg in read.term.args:
                    if arg.name not in bound:
                        raise NotEnforceableSpecError(
                            f"{location}: {read} has unbound argument {arg.name}"
                        )

    for number, spec in enumerate(specs, 1):
        visit(spec, number)


def validate_global(specs: Iterable[Formula]) -> bool:
    """Reject unavailable observations and return whether the policy is pure past."""
    specs = tuple(specs)
    if is_pure_past(specs):
        return True

    def observation(node):
        if isinstance(node, (FromState, Output)):
            return node
        if isinstance(node, (BinaryOperator, Concat)):
            return observation(node.left) or observation(node.right)
        if isinstance(node, UnaryOperator):
            return observation(node.expression)
        if isinstance(node, RegExMatch):
            return observation(node.string) or observation(node.pattern)
        if isinstance(node, EventWithConstraints):
            return observation(node.constraint)
        if isinstance(node, (ForAll, Exists)):
            return observation(node.evconstraint)
        if isinstance(node, (Before, JustBefore, After, JustAfter)):
            return observation(node.evconstraint1) or observation(node.evconstraint2)
        if isinstance(node, (Sequence, JustSequence)):
            return observation(node.events[0]) or observation(node.events[1])
        return None

    # Adjacency restrictions can force a future call even on an unrelated tool.
    for number, spec in enumerate(specs, 1):
        read = observation(spec)
        if read is not None:
            raise NotEnforceableSpecError(
                f"spec {number}: {read} is not allowed in a policy requiring future reasoning"
            )
    return False


def validate_and_classify(specs: Iterable[Formula]) -> bool:
    """Validate the policy and reuse its global classification for prefix bounds."""
    normalized = tuple(to_nnf(spec) for spec in specs)
    validate_local_outputs(normalized)
    validate_local_state(normalized)
    return validate_global(normalized)


def validate_enforceable(specs: Iterable[Formula]) -> None:
    """Validate observation availability within and across all parsed specifications."""
    validate_and_classify(specs)


def is_pure_past(specs: Iterable[Formula]) -> bool:
    """Check if the given specifications are pure past (can be checked without any refs to future events). The specifications must be in negation normal form (NNF)."""
    # TODO: Support finer-grained pure-past analysis (per-predicate) instead of one bool for the 
    # entire specification
    return all(_is_pure_past(spec) for spec in specs)


def _is_pure_past(spec: Formula) -> bool:
    if isinstance(spec, (And, Or)):
        return _is_pure_past(spec.left) and _is_pure_past(spec.right) # sound, but conservative
    if isinstance(spec, Not):
        return isinstance(spec.operand, (Exists, Sequence, JustSequence))
    return isinstance(spec, (Before, JustBefore, ForAll))
