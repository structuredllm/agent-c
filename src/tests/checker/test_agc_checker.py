"""Checker construction, tool registration, invocation validation and session lifecycle."""

import unittest

from z3 import sat, unsat

from agent_c import AgentCChecker, AgentCTypeError
from agent_c.exceptions import NotEnforceableSpecError


class TestCheckerConstruction(unittest.TestCase):
    def test_constructor_classifies_implication_in_nnf(self):
        checker = AgentCChecker(
            tools={"start": {}, "finish": {}},
            specs=["exists(start(), True) => before(finish(), True, start(), True)"],
        )
        self.assertTrue(checker.past_only)
        with self.assertRaises(AttributeError):
            checker.past_only = False

    def test_constructor_rejects_observations_in_a_future_policy(self):
        tools = {"start": {}, "finish": {}, "review": {}}
        future = "after(start(), True, finish(), True)"
        observed = 'before(start(), True, r:review(), output(r) == "ok")'
        for specs in ((future, observed), (observed, future)):
            with self.subTest(specs=specs), self.assertRaisesRegex(
                NotEnforceableSpecError, "future reasoning"
            ):
                AgentCChecker(tools, specs)

    def test_future_clause_disables_prefix_bounds_in_either_spec_order(self):
        tools = {"start": {}, "finish": {}}
        prohibition = "forall(finish(), False)"
        obligation = "after(start(), True, finish(), True)"
        for specs in ((prohibition, obligation), (obligation, prohibition)):
            with self.subTest(specs=specs):
                checker = AgentCChecker(tools, specs)
                self.assertFalse(checker.past_only)
                self.assertFalse(checker.check({"name": "start", "arguments": {}}))

    def test_constructor_rejects_ambiguous_or_ill_typed_prerequisites(self):
        tools = {"ship": {"id": "int"}, "approve": {"id": "int"}}
        for prerequisite in (
            "approve(id=42), True",
            "approve(id=x), True",
            "approve(id=y), id == x",
            "approve(id=y), y == true",
        ):
            with self.subTest(prerequisite=prerequisite), self.assertRaises(AgentCTypeError):
                AgentCChecker(tools, f"before(ship(id=x), True, {prerequisite})")

        checker = AgentCChecker(tools, "before(ship(id=x), True, approve(id=y), x == y)")
        self.assertTrue(checker.check({"name": "approve", "arguments": {"id": 5}}))
        self.assertFalse(checker.check({"name": "ship", "arguments": {"id": 42}}))
        self.assertTrue(checker.check({"name": "ship", "arguments": {"id": 5}}))

    def test_constructor_rejects_contradictory_specifications(self):
        with self.assertRaisesRegex(ValueError, "unsat"):
            AgentCChecker(
                {"start": {}},
                ["exists(start(), True)", "~exists(start(), True)"],
            )

    def test_empty_tool_registry_can_terminate(self):
        checker = AgentCChecker({}, [])
        self.assertTrue(checker.past_only)
        self.assertEqual(checker.required_outputs, set())
        self.assertEqual(checker.can_end(), sat)
        self.assertEqual(checker.solver.check(checker.end_time > 0), unsat)


class TestSolverNames(unittest.TestCase):
    def test_user_tool_named_end_is_not_termination(self):
        checker = AgentCChecker(
            {"start": {}, "end": {}, "report": {}},
            "just_after(start(), True, end(), True)",
        )
        self.assertTrue(checker.check({"name": "start", "arguments": {}}))
        self.assertEqual(checker.can_end(), unsat)
        report = {"name": "report", "arguments": {}}
        self.assertFalse(checker.check(report))
        self.assertTrue(checker.check({"name": "end", "arguments": {}}))
        self.assertTrue(checker.check(report))
        self.assertEqual(checker.can_end(), sat)

    def test_internal_end_cannot_be_registered_or_invoked(self):
        with self.assertRaisesRegex(ValueError, "@end"):
            AgentCChecker({"@end": {}}, [])
        checker = AgentCChecker({"start": {}}, [])
        for name in ("@end", "end"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unknown event"):
                checker.check({"name": name, "arguments": {}})
        self.assertEqual(checker.trace, [])

    def test_tool_name_cannot_collide_with_boolean_argument(self):
        checker = AgentCChecker({"send": {"now": "bool"}, "now_send": {}}, [])
        self.assertTrue(checker.check({"name": "send", "arguments": {"now": True}}))
        self.assertTrue(checker.check({"name": "now_send", "arguments": {}}))

    def test_output_argument_is_independent_of_tool_result(self):
        checker = AgentCChecker(
            {"review": {"output": "string"}, "send": {}},
            'before(send(), True, r:review(), output(r) == "approved")',
        )
        review = {"name": "review", "arguments": {"output": "draft"}}
        self.assertTrue(checker.check(review))
        checker.add_output_constr("approved", 0)
        self.assertTrue(checker.check({"name": "send", "arguments": {}}))


class TestInvocationValidation(unittest.TestCase):
    def test_invocation_requires_exactly_the_declared_arguments(self):
        checker = AgentCChecker({"pay": {"amount": "integer"}}, "forall(pay(amount=x), x > 0)")
        payment = {"name": "pay", "arguments": {"amount": 7}}
        self.assertTrue(checker.check(payment))
        scopes = checker.solver.num_scopes()
        for event in (
            {},
            {"name": "pay"},
            {"name": "pay", "arguments": None},
            {"name": "pay", "arguments": {}},
            {"name": "pay", "arguments": {"amount": 7, "fee": 1}},
        ):
            with self.subTest(event=event), self.assertRaises(ValueError):
                checker.check(event)
        self.assertEqual(checker.trace, [payment])
        self.assertEqual(checker.solver.num_scopes(), scopes)
        self.assertTrue(checker.check(payment))

    def test_invocation_types_do_not_use_implicit_solver_coercions(self):
        signature = {
            "amount": "int", "rate": "real", "send": "bool", "id": "string", "tags": "array"
        }
        checker = AgentCChecker({"pay": signature}, [])
        args = {"amount": 7, "rate": 1, "send": True, "id": "7", "tags": ["ok"]}
        for key, value in (
            ("amount", True), ("amount", "7"), ("amount", 7.0), ("amount", None),
            ("rate", False), ("rate", float("inf")), ("rate", float("nan")),
            ("send", 1), ("id", 7), ("id", ["ok"]), ("tags", "['ok']"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                checker.check({"name": "pay", "arguments": {**args, key: value}})
        self.assertEqual(checker.trace, [])
        self.assertEqual(checker.solver.num_scopes(), 0)
        self.assertTrue(checker.check({"name": "pay", "arguments": args}))
        args["rate"] = 0.5
        self.assertTrue(checker.check({"name": "pay", "arguments": args}))


class TestTraceCommit(unittest.TestCase):
    def test_committed_event_is_independent_of_caller(self):
        checker = AgentCChecker({"charge": {"amount": "int"}}, [])
        event = {"name": "charge", "arguments": {"amount": 7}}
        self.assertTrue(checker.check(event))
        event["arguments"]["amount"] = 100
        checker.add_output_constr("ok", 0)
        self.assertEqual(checker.trace[0]["arguments"]["amount"], 7)
        self.assertNotIn("output", event)

    def test_invalid_candidate_preserves_trace_and_solver_scope(self):
        """Validation exceptions must not commit any candidate state."""
        checker = AgentCChecker({"charge": {"amount": "int"}}, [])
        scopes = checker.solver.num_scopes()
        with self.assertRaisesRegex(ValueError, "Unknown event"):
            checker.check({"name": "not_a_tool", "arguments": {}})
        self.assertEqual((checker.trace, checker.solver.num_scopes()), ([], scopes))

    def test_forall_rejects_invalid_argument_without_committing(self):
        checker = AgentCChecker({"pay": {"amount": "int"}}, "forall(pay(amount=x), x > 0)")
        payment = {"name": "pay", "arguments": {"amount": 5}}
        self.assertTrue(checker.check(payment))
        invalid = {"name": "pay", "arguments": {"amount": 0}}
        self.assertFalse(checker.check(invalid))
        self.assertEqual(checker.trace, [payment])

        # A rejected candidate must not leave constraints at the next time index.
        retry = {"name": "pay", "arguments": {"amount": 1}}
        self.assertTrue(checker.check(retry))
        self.assertEqual(checker.trace, [payment, retry])


class TestCheckerReset(unittest.TestCase):
    def test_soft_reset_leaves_other_checker_history_intact(self):
        tools = {"approve": {}, "ship": {}}
        spec = "before(ship(), True, approve(), True)"
        first = AgentCChecker(tools, spec)
        second = AgentCChecker(tools, spec)
        approve = {"name": "approve", "arguments": {}}
        ship = {"name": "ship", "arguments": {}}
        self.assertTrue(first.check(approve))
        self.assertTrue(second.check(approve))

        first.soft_reset()
        self.assertTrue(second.check(ship))
        self.assertEqual(second.trace, [approve, ship])
        self.assertFalse(first.check(ship))
        self.assertEqual(first.trace, [])

    def test_soft_reset_rebuilds_policy_without_old_outputs_or_observations(self):
        checker = AgentCChecker(
            {"lookup": {}, "read": {"id": "int"}},
            [
                "forall(read(id=x), x > 0)",
                """
                just_before(
                    read(id=x), True,
                    r:lookup(), str_from_state(owner(x)) == output(r)
                )
                """,
            ],
        )
        lookup = {"name": "lookup", "arguments": {}}
        read = {"name": "read", "arguments": {"id": 1}}
        for user in ("Alice", "Bob"):
            owner = [("owner", (1,), user)]
            self.assertFalse(checker.check(read, owner))
            self.assertTrue(checker.check(lookup))
            checker.add_output_constr(user, 0)
            self.assertFalse(checker.check(read, [("owner", (1,), "other")]))
            self.assertTrue(checker.check(read, owner))

            old_ctx = checker.ctx
            checker.soft_reset()
            self.assertIsNot(checker.ctx, old_ctx)
            self.assertEqual(checker.trace, [])
            self.assertEqual(checker.solver.num_scopes(), 0)
            self.assertTrue(checker.past_only)
            self.assertEqual(checker.required_outputs, {"lookup"})
            self.assertEqual(len(checker.prev_specs), 2)
            for expr in checker.prev_specs.values():
                self.assertIs(expr.ctx, checker.ctx)
            self.assertIs(checker.z3_spec.ctx, checker.ctx)
            self.assertIs(checker.trace_length.ctx, checker.ctx)
            self.assertEqual(checker.solver.check(checker.end_time < 0), unsat)

    def test_soft_reset_clears_pending_calls_but_preserves_future_policy(self):
        checker = AgentCChecker({"open": {}, "close": {}}, "after(open(), True, close(), True)")
        start = {"name": "open", "arguments": {}}
        self.assertTrue(checker.check(start))
        self.assertEqual(checker.can_end(), unsat)
        checker.soft_reset()
        self.assertFalse(checker.past_only)
        self.assertEqual(checker.can_end(), sat)
        self.assertTrue(checker.check(start))
        self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(checker.check({"name": "close", "arguments": {}}))
        self.assertEqual(checker.can_end(), sat)

    def test_hard_reset_restores_empty_checker_including_termination(self):
        for spec in (
            "after(lookup(), True, read(id=x), True)",
            "before(read(id=x), True, r:lookup(), str_from_state(owner(x)) == output(r))",
        ):
            with self.subTest(spec=spec):
                checker = AgentCChecker({"lookup": {}, "read": {"id": "int"}}, spec)
                lookup = {"name": "lookup", "arguments": {}}
                self.assertTrue(checker.check(lookup))
                for reset in (checker.hard_reset, checker.soft_reset, checker.hard_reset):
                    reset()
                    self.assertEqual(checker.trace, [])
                    self.assertEqual(checker.types, {})
                    self.assertEqual(checker.prev_specs, {})
                    self.assertIsNone(checker.parsed_spec)
                    self.assertIsNone(checker.z3_spec)
                    self.assertEqual(checker._state_functions, {})
                    self.assertTrue(checker.past_only)
                    self.assertEqual(checker.required_outputs, frozenset())
                    self.assertIs(checker.trace_length.ctx, checker.ctx)
                    self.assertEqual(checker.can_end(), sat)
                    self.assertEqual(checker.solver.check(checker.end_time != 0), unsat)
                    with self.assertRaisesRegex(ValueError, "Unknown event"):
                        checker.check(lookup)
