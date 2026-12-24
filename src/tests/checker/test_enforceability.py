"""Check when state and outputs are available, first per clause and then across the policy."""

import unittest

from agent_c.exceptions import NotEnforceableSpecError
from agent_c.parsers import AgentCSpecParser
from agent_c.utils import (
    to_nnf,
    validate_enforceable,
    validate_local_outputs,
    validate_local_state,
)


class TestLocalEnforceability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()
        cls.tools = {"send": {"id": "int"}, "review": {"id": "int"}}

    def parse(self, text):
        return to_nnf(self.parser.parse_spec(text, self.tools))

    def test_empty_policy(self):
        self.assertIsNone(validate_local_outputs([]))
        self.assertIsNone(validate_local_state([]))

    def test_single_event_clauses_in_both_polarities(self):
        for operator in ("forall", "~forall", "exists", "~exists"):
            with self.subTest(operator=operator):
                output = self.parse(f'{operator}(r:review(), output(r) == "ok")')
                with self.assertRaisesRegex(NotEnforceableSpecError, "strictly earlier"):
                    validate_local_outputs([output])

                state = self.parse(f"{operator}(send(id=x), int_from_state(stock(x)) > 0)")
                if operator in ("forall", "~exists"):
                    validate_local_state([state])
                else:
                    with self.assertRaisesRegex(NotEnforceableSpecError, "current trigger"):
                        validate_local_state([state])

    def test_both_event_positions_in_both_polarities(self):
        review = 'r:review(id=x), output(r) == "ok" && int_from_state(stock(x)) > 0'
        send = "send(), True"
        # Each tuple lists the event positions (1 or 2) allowed to read each value.
        for operators, output_positions, state_positions in (
            (("before", "just_before"), (2,), (1, 2)),
            (("~before", "~just_before"), (), ()),
            (("after", "just_after"), (), ()),
            (("~after", "~just_after"), (), ()),
            (("sequence", "just_sequence"), (), ()),
            (("~sequence", "~just_sequence"), (1,), (2,)),
        ):
            for name in operators:
                for position, args in ((1, (review, send)), (2, (send, review))):
                    spec = self.parse(f"{name}({args[0]}, {args[1]})")
                    for validate, allowed in (
                        (validate_local_outputs, output_positions),
                        (validate_local_state, state_positions),
                    ):
                        with self.subTest(operator=name, position=position, check=validate.__name__):
                            if position in allowed:
                                validate([spec])
                            else:
                                with self.assertRaises(NotEnforceableSpecError):
                                    validate([spec])

    def test_historical_arguments_and_current_state(self):
        specs = [
            self.parse("""
                before(
                    send(id=x), int_from_state(stock(x)) > 0,
                    r:review(id=y), output(r) == "ok" &&
                        bool_from_state(approved(y, x)) == true
                )
            """),
            self.parse("""
                ~just_sequence(
                    r:review(id=y), output(r) == "failed",
                    send(id=x), bool_from_state(approved(y, x)) == false
                )
            """),
        ]
        validate_local_outputs(specs)
        validate_local_state(specs)

    def test_unbound_state_arguments_do_not_leak_across_scopes(self):
        for text in (
            "before(send(id=x), int_from_state(stock(y)) > 0, review(id=y), True)",
            "forall(review(id=y), True) && forall(send(id=x), int_from_state(stock(y)) > 0)",
            "forall(send(id=.*), int_from_state(stock(y)) > 0)",
        ):
            with self.subTest(spec=text), self.assertRaisesRegex(
                NotEnforceableSpecError, "stock.*unbound argument y"
            ):
                validate_local_state([self.parse(text)])

    def test_output_label_must_belong_to_its_own_event(self):
        for text in (
            'before(send(), True, review(), output(missing) == "ok")',
            'before(s:send(), True, r:review(), output(s) == "ok")',
            '~sequence(r:review(), True, send(), output(r) == "failed")',
        ):
            with self.subTest(spec=text), self.assertRaisesRegex(
                NotEnforceableSpecError, "own ev_constraint"
            ):
                validate_local_outputs([self.parse(text)])

    def test_output_labels_are_scoped_to_one_clause(self):
        independent = self.parse("""
            before(send(), True, r:review(), output(r) == "ok") &&
            before(review(), True, r:send(), output(r) == "ok")
        """)
        validate_local_outputs([independent])
        ambiguous = self.parse('before(r:send(), True, r:review(), output(r) == "ok")')
        with self.assertRaisesRegex(NotEnforceableSpecError, "ambiguous label"):
            validate_local_outputs([ambiguous])

    def test_output_and_state_checks_are_independent(self):
        output = self.parse('forall(r:review(), status(r) == "ok")')
        state = self.parse("exists(send(id=x), int_from_state(stock(x)) > 0)")
        validate_local_state([output])
        validate_local_outputs([state])
        with self.assertRaisesRegex(NotEnforceableSpecError, "unsupported status"):
            validate_local_outputs([output])
        with self.assertRaisesRegex(NotEnforceableSpecError, "current trigger"):
            validate_local_state([state])

    def test_policy_implication_reverses_polarity_but_predicate_negation_does_not(self):
        spec = self.parse("""
            sequence(r:review(), ~(strlen(concat(output(r), "!")) < 2), send(), True) =>
            forall(send(id=x), ~(int_from_state(stock(x)) + 1 < 2))
        """)
        validate_local_outputs([spec])
        validate_local_state([spec])

    def test_nested_invalid_reads_report_the_spec_and_clause(self):
        first = self.parse("forall(review(), True)")
        output = self.parse("""
            forall(send(), True) || (
                before(send(), True, r:review(), regex_match(output(r), "ok")) =>
                exists(send(), True)
            )
        """)
        with self.assertRaisesRegex(
            NotEnforceableSpecError, r"spec 2, ~Before, review: output\(r\)"
        ):
            validate_local_outputs([first, output])
        state = self.parse("""
            ~(forall(review(), True) &&
              forall(send(id=x), True => (int_from_state(stock(x)) > 0)))
        """)
        with self.assertRaisesRegex(
            NotEnforceableSpecError, "spec 2, ~ForAll, send: .*stock"
        ):
            validate_local_state([first, state])

    def test_reads_cannot_hide_in_argument_patterns(self):
        # Parse without a registry to exercise the observation validators independently.
        output = self.parser.parse_spec("forall(s:send(id=output(s)), True)")
        state = self.parser.parse_spec("forall(send(id=int_from_state(stock(x))), True)")
        with self.assertRaisesRegex(NotEnforceableSpecError, "argument pattern"):
            validate_local_outputs([output])
        with self.assertRaisesRegex(NotEnforceableSpecError, "argument pattern"):
            validate_local_state([state])


class TestEnforceability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()
        cls.tools = {name: {"id": "int"} for name in ("order", "ship", "pay", "review")}

    def validate(self, *texts):
        specs = (self.parser.parse_spec(text, self.tools) for text in texts)
        return validate_enforceable(specs)

    def test_empty_policy(self):
        self.assertIsNone(self.validate())

    def test_local_errors_are_reported_before_the_global_check(self):
        for invalid, reason in (
            ('forall(s:ship(), output(s) == "ok")', "strictly earlier"),
            ("exists(ship(id=x), bool_from_state(valid(x)) == true)", "current trigger"),
        ):
            with self.subTest(spec=invalid), self.assertRaisesRegex(
                NotEnforceableSpecError, reason
            ):
                self.validate(
                    "after(order(), True, ship(), True)",
                    "forall(ship(id=x), bool_from_state(valid(x)) == true)",
                    invalid,
                )

    def test_future_policy_allows_symbolic_arguments_and_unused_labels(self):
        self.validate("""
            after(order(id=x), True, ship(id=y), x == y) &&
            forall(ship(id=y), y > 0) &&
            before(order(id=x), True, r:review(id=y), x == y)
        """)

    def test_pure_past_policy_allows_both_state_and_output(self):
        self.validate(
            "forall(order(id=x), bool_from_state(valid(x)) == true)",
            'before(ship(), True, r:review(), output(r) == "ok")',
        )

    def test_after_rejects_state_on_trigger_witness_or_unrelated_tool(self):
        for tool in ("order", "ship", "pay"):
            with self.subTest(tool=tool), self.assertRaisesRegex(
                NotEnforceableSpecError, "spec 1: .*valid.*future reasoning"
            ):
                self.validate(f"""
                    after(order(id=x), True, ship(id=y), x == y) &&
                    forall({tool}(id=z), bool_from_state(valid(z)) == true)
                """)

    def test_adjacency_can_force_a_future_state_check(self):
        tools = {"start": {}, "finish": {}, "wait": {"id": "int"}}
        policy = self.parser.parse_spec("""
            after(start(), True, finish(), True) &&
            ~just_sequence(start(), True, finish(), True) &&
            ~sequence(start(), True, start(), True) &&
            forall(wait(id=x), bool_from_state(allowed(x)) == true)
        """, tools)
        with self.assertRaisesRegex(NotEnforceableSpecError, "allowed.*future reasoning"):
            validate_enforceable([policy])

    def test_future_witnesses_in_both_polarities(self):
        restriction = "~exists(ship(id=x), int_from_state(stock(x)) < 1)"
        for witness in (
            "exists(ship(), True)",
            "~forall(ship(), False)",
            "~before(ship(), True, review(), True)",
            "~just_before(ship(), True, review(), True)",
            "~after(ship(), True, review(), True)",
            "~just_after(ship(), True, review(), True)",
            "just_after(order(), True, ship(), True)",
            "sequence(ship(), True, review(), True)",
            "sequence(review(), True, ship(), True)",
            "just_sequence(ship(), True, review(), True)",
            "just_sequence(review(), True, ship(), True)",
        ):
            with self.subTest(spec=witness), self.assertRaisesRegex(
                NotEnforceableSpecError, "stock.*future reasoning"
            ):
                self.validate(restriction, witness)

    def test_unrelated_output_is_rejected_in_either_spec_order(self):
        future = "after(order(), True, ship(), True)"
        observed = 'before(pay(), True, r:review(), output(r) == "ok")'
        for number, policy in enumerate(((observed, future), (future, observed)), 1):
            with self.subTest(policy=policy), self.assertRaisesRegex(
                NotEnforceableSpecError, rf"spec {number}: output\(r\).*future reasoning"
            ):
                self.validate(*policy)

    def test_negated_implication_and_nested_output_in_a_prohibition(self):
        with self.assertRaisesRegex(NotEnforceableSpecError, r"output\(r\).*future reasoning"):
            self.validate(
                """
                ~(
                    after(order(), True, ship(), True) =>
                    (~before(ship(), True, review(), True))
                )
                """,
                """
                ~sequence(
                    r:order(id=x), contains(concat(output(r), "!"), "hold"),
                    pay(id=y), y == x
                )
                """,
            )

    def test_disjunction_cannot_hide_state_in_a_trigger_guard(self):
        observed = """
            before(
                pay(id=x), (x > 0) && (int_from_state(balance(x)) < 10),
                review(id=y), y == x
            )
        """
        future = "after(order(), True, ship(), True)"
        for left, right in ((future, observed), (observed, future)):
            with self.subTest(left=left), self.assertRaisesRegex(
                NotEnforceableSpecError, "balance.*future reasoning"
            ):
                self.validate(f"{left} || {right}")

    def test_future_trigger_rejects_prerequisite_reads_and_prohibitions(self):
        for restriction, read in (
            ('before(ship(), True, r:review(), regex_match(output(r), "ok"))', "output"),
            (
                "just_before(ship(), True, review(id=x), int_from_state(score(x)) > 0)",
                "score",
            ),
            ('~sequence(r:review(), output(r) == "bad", ship(), True)', "output"),
            (
                """
                ~just_sequence(
                    review(), True,
                    ship(id=x), bool_from_state(blocked(x)) == true
                )
                """,
                "blocked",
            ),
        ):
            with self.subTest(spec=restriction), self.assertRaisesRegex(
                NotEnforceableSpecError, f"{read}.*future reasoning"
            ):
                self.validate("after(order(), True, ship(), True)", restriction)

    def test_implication_polarity_determines_whether_policy_is_pure_past(self):
        observed = "forall(ship(id=x), bool_from_state(valid(x)) == true)"
        self.validate(f"exists(order(), True) => {observed}")
        with self.assertRaisesRegex(NotEnforceableSpecError, "valid.*future reasoning"):
            self.validate(f"forall(order(), True) => {observed}")
