"""Record tool outputs and evaluate state snapshots for current and historical arguments."""

import unittest

from agent_c import AgentCChecker
from agent_c.exceptions import NotEnforceableSpecError


class TestToolOutputs(unittest.TestCase):
    def test_output_must_be_recorded_after_commit_and_before_next_check(self):
        checker = AgentCChecker(
            {"login": {}, "read": {}, "wait": {}},
            'before(read(), True, l:login(), output(l) == "ok")',
        )
        login = {"name": "login", "arguments": {}}
        with self.assertRaisesRegex(ValueError, "already been executed"):
            checker.check(dict(login, output="ok"))
        self.assertEqual(checker.trace, [])
        self.assertTrue(checker.check(login))
        scopes = checker.solver.num_scopes()
        for name in ("read", "wait", "login"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Missing output"):
                checker.check({"name": name, "arguments": {}})
        self.assertEqual(checker.trace, [login])
        self.assertEqual(checker.solver.num_scopes(), scopes)
        checker.add_output_constr("ok", 0)
        self.assertTrue(checker.check({"name": "wait", "arguments": {}}))
        self.assertTrue(checker.check({"name": "read", "arguments": {}}))

    def test_output_registration_checks_index_type_and_conflicts(self):
        checker = AgentCChecker(
            {"login": {}, "read": {}},
            'before(read(), True, l:login(), output(l) == "ok")',
        )
        login = {"name": "login", "arguments": {}}
        self.assertTrue(checker.check(login))
        for time in (-1, 1, False, 0.0, "0"):
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "timestamp"):
                checker.add_output_constr("ok", time)
        for output in (None, 7, True, ["ok"]):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "string"):
                checker.add_output_constr(output, 0)
        self.assertEqual(checker.trace, [login])
        checker.add_output_constr("", 0)
        checker.add_output_constr("", 0)
        with self.assertRaisesRegex(ValueError, "Conflicting output"):
            checker.add_output_constr("ok", 0)
        self.assertEqual(checker.trace[0]["output"], "")
        self.assertFalse(checker.check({"name": "read", "arguments": {}}))
        self.assertTrue(checker.check(login))
        checker.add_output_constr("ok", 1)
        self.assertTrue(checker.check({"name": "read", "arguments": {}}))

    def test_output_identity_does_not_decode_literal_unicode_escapes(self):
        for output, other in (("alice", r"\u0061lice"), (r"\u{61}lice", "alice")):
            with self.subTest(output=output):
                checker = AgentCChecker(
                    {"login": {}, "read": {"user": "str"}},
                    "before(read(user=u), True, l:login(), output(l) == u)",
                )
                self.assertTrue(checker.check({"name": "login", "arguments": {}}))
                checker.add_output_constr(output, 0)
                wrong = {"name": "read", "arguments": {"user": other}}
                exact = {"name": "read", "arguments": {"user": output}}
                self.assertFalse(checker.check(wrong))
                self.assertTrue(checker.check(exact))

    def test_output_references_cannot_cross_event_constraints(self):
        tools = {"scan": {}, "publish": {}}
        for operator in (
            "before", "after", "sequence", "just_before", "just_after", "just_sequence"
        ):
            spec = f'{operator}(s:scan(), True, publish(), output(s) == "failed")'
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(NotEnforceableSpecError, "own ev_constraint"):
                    AgentCChecker(tools, [spec])

    def test_output_labels_are_local_to_each_prerequisite(self):
        checker = AgentCChecker(
            {name: {"file": "int"} for name in ("scan", "review", "publish")},
            [
                """
                before(
                    publish(file=x), True,
                    a:scan(file=y), (x == y) && (output(a) == "clean")
                )
                """,
                """
                before(
                    publish(file=x), True,
                    a:review(file=y), (x == y) && (output(a) == "approved")
                )
                """,
            ],
        )
        self.assertEqual(checker.required_outputs, {"scan", "review"})
        publish = {"name": "publish", "arguments": {"file": 3}}

        def record(tool, result):
            event = {"name": tool, "arguments": {"file": 3}}
            self.assertTrue(checker.check(event), event)
            checker.add_output_constr(result, len(checker.trace) - 1)

        # Both expected strings exist, but each belongs to the wrong tool.
        record("scan", "approved")
        record("review", "clean")
        self.assertFalse(checker.check(publish))
        record("scan", "clean")
        self.assertFalse(checker.check(publish))
        record("review", "approved")
        self.assertTrue(checker.check(publish))

    def test_before_requires_matching_argument_and_output_on_same_event(self):
        checker = AgentCChecker(
            {"approve": {"order_id": "int"}, "ship": {"order_id": "int"}},
            """
            before(
                ship(order_id=x), True,
                a:approve(order_id=y), (x == y) && (output(a) == "ok")
            )
            """,
        )
        ship = {"name": "ship", "arguments": {"order_id": 7}}
        self.assertFalse(checker.check(ship))

        def approve(order_id, result):
            event = {"name": "approve", "arguments": {"order_id": order_id}}
            self.assertTrue(checker.check(event))
            checker.add_output_constr(result, len(checker.trace) - 1)

        approve(7, "error")
        approve(8, "ok")
        self.assertFalse(checker.check(ship))
        approve(7, "ok")
        approve(8, "error")  # The witness need not be the most recent one.
        self.assertTrue(checker.check(ship))


class TestStateObservations(unittest.TestCase):
    def test_forall_binds_event_argument_to_state_predicate(self):
        """permitted(a) must use the proposed charge's amount."""
        checker = AgentCChecker(
            {"charge": {"amount": "int"}},
            "forall(charge(amount=a), bool_from_state(permitted(a)) == true)",
        )
        event = {"name": "charge", "arguments": {"amount": 7}}
        scopes = checker.solver.num_scopes()
        self.assertFalse(checker.check(event, [("permitted", (7,), False)]))
        self.assertEqual(checker.solver.num_scopes(), scopes)
        self.assertEqual(checker.trace, [])
        self.assertTrue(checker.check(event, [("permitted", (7,), True)]))
        self.assertEqual(checker.solver.num_scopes(), scopes + 1)
        self.assertEqual(checker.trace, [event])

    def test_invalid_observation_discards_the_entire_batch(self):
        checker = AgentCChecker(
            {"charge": {"amount": "int"}},
            "forall(charge(amount=a), bool_from_state(permitted(a)) == true)",
        )
        event = {"name": "charge", "arguments": {"amount": 7}}
        scopes = checker.solver.num_scopes()
        with self.assertRaisesRegex(ValueError, "Invalid result"):
            checker.check(event, [
                ("permitted", (7,), False),
                ("permitted", (8,), "invalid"),
            ])
        self.assertEqual(checker.solver.num_scopes(), scopes)
        self.assertEqual(checker.trace, [])
        self.assertTrue(checker.check(event, observations=[("permitted", (7,), True)]))

    def test_committed_observations_constrain_later_checks(self):
        checker = AgentCChecker(
            {"read": {"id": "int"}},
            """
            forall(read(id=x), bool_from_state(public(x)) == true) ||
            forall(read(id=x), bool_from_state(public(x)) == false)
            """,
        )
        read = {"name": "read", "arguments": {"id": 1}}
        self.assertTrue(checker.check(read, [("public", (1,), True)]))
        # The first snapshot rules out the second branch for the whole trace.
        self.assertFalse(checker.check(read, [("public", (1,), False)]))
        self.assertTrue(checker.check(read, [("public", (1,), True)]))

    def test_state_arguments_and_results_preserve_literal_backslashes(self):
        checker = AgentCChecker(
            {"read": {"id": "str"}},
            'forall(read(id=x), str_from_state(owner(x)) == "alice")',
        )
        doc = r"\u0061"
        read = {"name": "read", "arguments": {"id": doc}}
        self.assertFalse(checker.check(read, [("owner", (doc,), r"\u0061lice")]))
        owners = [("owner", ("a",), "bob"), ("owner", (doc,), "alice")]
        self.assertTrue(checker.check(read, owners))

    def test_before_uses_current_state_for_each_historical_binding(self):
        checker = AgentCChecker(
            {"login": {"user": "string"}, "read": {"document": "int"}},
            """
            before(
                read(document=d), True,
                login(user=u), bool_from_state(owns(u, d)) == true
            )
            """,
        )
        for user in ("Alice", "Bob"):
            login = {"name": "login", "arguments": {"user": user}}
            self.assertTrue(checker.check(login))

        read = {"name": "read", "arguments": {"document": 7}}
        owners = [("owns", ("Alice", 7), True), ("owns", ("Bob", 7), False)]
        self.assertTrue(checker.check(read, owners))
        owners = [("owns", ("Alice", 7), False), ("owns", ("Bob", 7), False)]
        self.assertFalse(checker.check(read, owners))

    def test_just_before_binds_current_state_and_previous_arguments(self):
        checker = AgentCChecker(
            {"review": {"order_id": "int"}, "ship": {"order_id": "int"}},
            """
            just_before(
                ship(order_id=o), True,
                review(order_id=r), (o == r) && (bool_from_state(ready(o)) == true)
            )
            """,
        )
        review = {"name": "review", "arguments": {"order_id": 2}}
        self.assertTrue(checker.check(review))
        for order, ready in [(1, True), (2, False), (2, True)]:
            ship = {"name": "ship", "arguments": {"order_id": order}}
            accepted = checker.check(ship, [("ready", (order,), ready)])
            self.assertEqual(accepted, order == 2 and ready)
