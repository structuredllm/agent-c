"""Checker tests for state observations with historical arguments."""

import unittest
from functools import partial

from agent_c import AgentCChecker
from agent_c.parsers import AgentCSpecParser
from agent_c.utils import to_nnf, validate_enforceable
from tau2.agent.agentc import AgentC, create_agentc_agent
from tau2.domains.airline.environment import get_environment as airline_environment
from tau2.domains.retail.environment import get_environment as retail_environment
from tau2.domains.telecom.environment import get_environment as telecom_environment


class TestStateObservations(unittest.TestCase):
    def configure(self, operator="before"):
        tools = {"lookup": {"user": "string"}, "read": {"document": "int"}}
        spec = f"""
            {operator}(
                read(document=d), True,
                r:lookup(user=u),
                    output(r) == "ok" && bool_from_state(owns(u, d)) == true
            )
        """
        return AgentCChecker(tools, spec)

    def lookup(self, checker, user, output):
        self.assertTrue(checker.check({"name": "lookup", "arguments": {"user": user}}))
        checker.add_output_constr(output, len(checker.trace) - 1)

    def test_older_witness_and_changed_snapshot(self):
        checker = self.configure()
        read = {"name": "read", "arguments": {"document": 7}}
        self.assertFalse(checker.check(read))
        self.lookup(checker, "Alice", "ok")
        self.lookup(checker, "Bob", "ok")
        alice = [("owns", ("Alice", 7), True), ("owns", ("Bob", 7), False)]
        neither = [("owns", ("Alice", 7), False), ("owns", ("Bob", 7), False)]
        bob = [("owns", ("Alice", 7), False), ("owns", ("Bob", 7), True)]
        self.assertTrue(checker.check(read, alice))
        self.assertFalse(checker.check(read, neither))
        self.assertEqual(len(checker.trace), 3)
        self.assertTrue(checker.check(read, bob))

    def test_output_and_state_must_match_the_same_lookup(self):
        checker = self.configure()
        self.lookup(checker, "Alice", "error")
        self.lookup(checker, "Bob", "ok")
        read = {"name": "read", "arguments": {"document": 7}}
        owners = [("owns", ("Alice", 7), True), ("owns", ("Bob", 7), False)]
        self.assertFalse(checker.check(read, owners))

    def test_just_before_uses_current_state_and_previous_output(self):
        checker = self.configure("just_before")
        self.lookup(checker, "Alice", "ok")
        self.lookup(checker, "Bob", "ok")
        read = {"name": "read", "arguments": {"document": 7}}
        self.assertFalse(checker.check(read, [("owns", ("Bob", 7), False)]))

    def test_invalid_observation_does_not_push_a_solver_scope(self):
        checker = self.configure()
        scopes = checker.solver.num_scopes()
        for fact in (
            ("unknown", ("Alice", 7), True),
            ("owns", ("Alice",), True),
            ("owns", ("Alice", "7"), True),
            ("owns", ("Alice", 7), 1),
        ):
            with self.subTest(fact=fact), self.assertRaises(ValueError):
                checker.check({"name": "read", "arguments": {"document": 7}}, [fact])
            self.assertEqual(checker.solver.num_scopes(), scopes)


class TestBenchmarkStateChecks(unittest.TestCase):
    def make_agent(self, domain, environment, state):
        env = environment()
        agent = create_agentc_agent(
            env.get_tools(), env.get_policy(), llm="openai/test", domain_name=domain
        )
        agent.state_checks = partial(getattr(AgentC, f"{domain}_state_checks"), state)
        return agent

    def test_airline_only_accepted_calls_advance_history(self):
        reservation = {"user_id": "Alice"}
        state = {"reservations": {"R": reservation}}
        agent = self.make_agent("airline", airline_environment, state)
        read = {"name": "get_reservation_details", "arguments": {"reservation_id": "R"}}
        lookup = {"name": "get_user_details", "arguments": {"user_id": "Alice"}}
        self.assertIsInstance(agent.checker, AgentCChecker)
        self.assertFalse(agent._check_call(read))
        self.assertEqual(agent.checker.trace, [])
        self.assertTrue(agent._check_call(lookup))
        agent._record_outputs([dict(lookup, output="ok")])
        scopes = agent.checker.solver.num_scopes()
        reservation["user_id"] = "Bob"
        self.assertFalse(agent._check_call(read))
        self.assertEqual(agent.checker.solver.num_scopes(), scopes)
        self.assertEqual(len(agent.checker.trace), 1)
        reservation["user_id"] = "Alice"
        self.assertTrue(agent._check_call(read))
        reservation["user_id"] = "Bob"
        self.assertFalse(agent._check_call(read))
        self.assertEqual(len(agent.checker.trace), 2)
        self.assertTrue(agent._check_call({"name": "list_all_airports", "arguments": {}}))
        self.assertEqual(len(agent.checker.trace), 3)

    def test_airline_passenger_list_in_reservation_update(self):
        state = {"reservations": {"R": {"user_id": "Alice", "passengers": [{}]}}}
        agent = self.make_agent("airline", airline_environment, state)
        lookup = {"name": "get_user_details", "arguments": {"user_id": "Alice"}}
        self.assertTrue(agent._check_call(lookup))
        agent._record_outputs([dict(lookup, output="ok")])
        name = "update_reservation_passengers"
        confirmation = {
            "name": "action_confirmed",
            "arguments": {"action_name": name, "action_id": "R"},
        }
        self.assertTrue(agent._check_call(confirmation))
        passengers = [{"first_name": "Alice", "last_name": "Lee", "dob": "1990-01-01"}]
        proposal = {
            "name": name,
            "arguments": {"reservation_id": "R", "passengers": passengers},
        }
        self.assertTrue(agent._check_call(proposal))
        self.assertEqual(len(agent.checker.trace), 3)
        self.assertEqual(agent.checker.trace[-1], proposal)

    def test_retail_current_only_state(self):
        state = {"orders": {"O": {"user_id": "Alice"}}}
        agent = self.make_agent("retail", retail_environment, state)
        lookup = {"name": "find_user_id_by_email", "arguments": {"email": "a@test.com"}}
        read = {"name": "get_order_details", "arguments": {"order_id": "O"}}
        self.assertFalse(agent._check_call(read))
        self.assertTrue(agent._check_call(lookup))
        agent._record_outputs([dict(lookup, output="Alice")])
        self.assertTrue(agent._check_call(read))

    def test_telecom_name_dob_and_empty_output(self):
        customer = {"full_name": "Alice", "date_of_birth": "1990-01-01", "customer_id": "C1"}
        agent = self.make_agent("telecom", telecom_environment, {"customers": [customer]})
        read = {"name": "get_details_by_id", "arguments": {"id": "C1"}}
        trace = []
        for full_name, dob, output in (
            ("Alice", "1990-01-01", ""),
            ("Bob", "1990-01-01", ""),
            ("Alice", "1991-01-01", "ok"),
        ):
            lookup = {
                "name": "get_customer_by_name",
                "arguments": {"full_name": full_name, "dob": dob},
            }
            self.assertTrue(agent._check_call(lookup))
            trace.append(dict(lookup, output=output))
            agent._record_outputs(trace)
        checks = agent._get_runnable_state_triggers(agent.state_triggers, read, trace)
        name = "get_id_safe_lookup_name_dob"
        self.assertEqual(agent.state_checks(checks), [
            (name, ("Alice", "1990-01-01", "C1"), True),
            (name, ("Bob", "1990-01-01", "C1"), False),
            (name, ("Alice", "1991-01-01", "C1"), False),
        ])
        self.assertFalse(agent._check_call(read))
        customer["date_of_birth"] = "1991-01-01"
        self.assertTrue(agent._check_call(read))

    def test_same_tool_history_and_repeated_bindings(self):
        tools = {"lookup": {"id": "string"}}
        proposal = {"name": "lookup", "arguments": {"id": "new"}}
        trace = [
            {"name": "lookup", "arguments": {"id": value}}
            for value in ("old", "old", "latest")
        ]
        for operator in ("sequence", "just_sequence"):
            spec = AgentCSpecParser().parse_spec(f"""
                ~{operator}(
                    lookup(id=x), True,
                    lookup(id=y), bool_from_state(blocked(x, y, x)) == true
                )
            """, tools)
            validate_enforceable([spec])
            triggers = AgentC.resolve_state_checks(to_nnf(spec))
            checks = AgentC._get_runnable_state_triggers(triggers, proposal, trace)
            expected = [("blocked", ("latest", "new", "latest"))]
            if operator == "sequence":
                expected.insert(0, ("blocked", ("old", "new", "old")))
            self.assertEqual(checks, expected)

    def test_missing_bindings_are_not_silently_skipped(self):
        triggers = {"read": [("owns", (("lookup", "user"), (None, "document")), False)]}
        proposal = {"name": "read", "arguments": {}}
        run = AgentC._get_runnable_state_triggers
        with self.assertRaisesRegex(ValueError, "Missing current"):
            run(triggers, proposal, [])
        proposal["arguments"]["document"] = 7
        with self.assertRaisesRegex(ValueError, "Missing historical"):
            run(triggers, proposal, [{"name": "lookup", "arguments": {}}])
