"""Policy analysis: normalization, pure-past classification and required observations."""

import unittest

from agent_c.parse_tree import And, Implies, Not, Or
from agent_c.parsers import AgentCSpecParser
from agent_c.utils import get_required_outputs, is_pure_past, to_nnf


class TestNormalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()

    def assertMatchesNNF(self, normalized, expected_text):
        # Formula nodes lack structural equality, so compare both parsed trees as text.
        expected = self.parser.parse_spec(expected_text)
        self.assertEqual(str(normalized), str(expected))

    def test_single_temporal_predicate(self):
        for clause in (
            "forall(send(), True)",
            "exists(review(), True)",
            "before(send(), True, review(), True)",
            "after(send(), True, notify(), True)",
        ):
            for text, expected in (
                (clause, clause),
                (f"~({clause})", f"~({clause})"),
                (f"~(~({clause}))", clause),
            ):
                with self.subTest(spec=text):
                    self.assertMatchesNNF(
                        to_nnf(self.parser.parse_spec(text)), expected
                    )

    def test_implication_negates_only_the_antecedent(self):
        spec = self.parser.parse_spec("exists(a(), True) => forall(b(), True => False)")
        normalized = to_nnf(spec)
        self.assertIsInstance(normalized, Or)
        self.assertIsInstance(normalized.left, Not)
        self.assertIs(normalized.left.operand, spec.left)
        self.assertIs(normalized.right, spec.right)
        self.assertIsInstance(spec.right.evconstraint.constraint, Implies)
        self.assertTrue(is_pure_past([normalized]))
        self.assertMatchesNNF(
            normalized, "(~exists(a(), True)) || forall(b(), True => False)"
        )

    def test_negated_implication_and_nested_negations(self):
        spec = self.parser.parse_spec("""
            ~(
                forall(a(), True) => (
                    (~forall(b(), True)) ||
                    exists(c(), True)
                )
            )
            """)
        normalized = to_nnf(spec)
        self.assertIsInstance(normalized, And)
        self.assertIsInstance(normalized.right, And)
        self.assertIsInstance(normalized.right.right, Not)
        self.assertTrue(is_pure_past([normalized]))
        self.assertIsInstance(spec.operand, Implies)
        self.assertMatchesNNF(
            normalized,
            """
            forall(a(), True) && (
                forall(b(), True) &&
                (~exists(c(), True))
            )
            """,
        )

    def test_negated_conjunction_becomes_disjunction(self):
        spec = self.parser.parse_spec("~(exists(a(), True) && exists(b(), True))")
        normalized = to_nnf(spec)
        self.assertIsInstance(normalized, Or)
        self.assertIs(normalized.left.operand, spec.operand.left)
        self.assertIs(normalized.right.operand, spec.operand.right)
        self.assertMatchesNNF(
            normalized, "(~exists(a(), True)) || (~exists(b(), True))"
        )

    def test_before_implies_after(self):
        spec = self.parser.parse_spec("""
            before(send(), True, r:review(), output(r) == "ok") =>
            after(send(), True, notify(), True)
            """)
        normalized = to_nnf(spec)
        self.assertMatchesNNF(
            normalized,
            """
            (~before(send(), True, r:review(), output(r) == "ok")) ||
            after(send(), True, notify(), True)
            """,
        )
        self.assertIs(normalized.left.operand, spec.left)
        self.assertIs(normalized.right, spec.right)

    def test_negated_after_implies_before(self):
        spec = self.parser.parse_spec("""
            ~(
                after(order(), True, ship(), True) =>
                before(ship(), True, pay(), True)
            )
            """)
        normalized = to_nnf(spec)
        self.assertMatchesNNF(
            normalized,
            """
            after(order(), True, ship(), True) &&
            (~before(ship(), True, pay(), True))
            """,
        )
        self.assertIs(normalized.left, spec.operand.left)
        self.assertIs(normalized.right.operand, spec.operand.right)

    def test_negated_disjunction_preserves_before_and_after(self):
        before = "before(send(), True, review(), True)"
        after = "after(send(), True, receive(), True)"
        spec = self.parser.parse_spec(f"~((~{before}) || {after})")
        normalized = to_nnf(spec)
        self.assertMatchesNNF(normalized, f"{before} && (~{after})")
        self.assertIs(normalized.left, spec.operand.left.operand)
        self.assertIs(normalized.right.operand, spec.operand.right)


class TestIsPurePast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()

    def test_empty_policy(self):
        self.assertTrue(is_pure_past([]))

    def test_temporal_clauses_in_both_polarities(self):
        # Clause, expected when positive, expected when negated.
        cases = [
            ("before(send(), True, review(), True)", True, False),
            ("after(send(), True, notify(), True)", False, False),
            ("forall(send(), True)", True, False),
            ("exists(send(), True)", False, True),
            ("sequence(review(), True, send(), True)", False, True),
            ("just_before(send(), True, review(), True)", True, False),
            ("just_after(send(), True, notify(), True)", False, False),
            ("just_sequence(review(), True, send(), True)", False, True),
        ]
        for clause, positive, negative in cases:
            for text, expected in [(clause, positive), (f"~({clause})", negative)]:
                with self.subTest(spec=text):
                    spec = self.parser.parse_spec(text)
                    self.assertEqual(is_pure_past([spec]), expected)

    def test_one_future_spec_disables_the_bound_in_any_order(self):
        before = self.parser.parse_spec("before(send(), True, review(), True)")
        forbidden = self.parser.parse_spec("~sequence(send(), True, edit(), True)")
        after = self.parser.parse_spec("after(send(), True, notify(), True)")
        self.assertTrue(is_pure_past([before, forbidden]))
        self.assertFalse(is_pure_past([after, before, forbidden]))
        self.assertFalse(is_pure_past([before, forbidden, after]))

    def test_boolean_combinations_in_nnf(self):
        cases = [
            ("forall(a(), True) && (~exists(b(), True))", True),
            ("exists(a(), True) && forall(b(), True)", False),
            ("forall(a(), True) || exists(b(), True)", False),
            ("(~exists(a(), True)) && (~sequence(b(), True, c(), True))", True),
            ("(~exists(a(), True)) || (~forall(b(), True))", False),
            ("(~exists(a(), True)) || forall(b(), True)", True),
        ]
        for text, expected in cases:
            with self.subTest(spec=text):
                self.assertEqual(is_pure_past([self.parser.parse_spec(text)]), expected)

    def test_nested_future_branch_disables_the_bound(self):
        spec = self.parser.parse_spec("""
            forall(a(), True) && (
                (~exists(b(), True)) ||
                after(c(), True, d(), True)
            )
            """)
        self.assertFalse(is_pure_past([spec]))

    def test_conjoined_before_clauses_are_pure_past(self):
        spec = self.parser.parse_spec("""
            before(send(), True, review(), True) &&
            before(review(), True, draft(), True)
            """)
        self.assertTrue(is_pure_past([spec]))

    def test_nested_policy_with_all_four_past_clause_types(self):
        spec = self.parser.parse_spec(
            """
            (
                forall(pay(amount=x), x > 0) &&
                (~exists(cancel(), True))
            ) || (
                before(ship(), True, review(), True) &&
                (~sequence(ship(), True, edit(), True))
            )
            """,
            {"pay": {"amount": "int"}, "cancel": {}, "ship": {}, "review": {}, "edit": {}},
        )
        self.assertTrue(is_pure_past([spec]))

    def test_negated_universal_in_either_branch_needs_a_witness(self):
        # Violating a universal can require a counterexample beyond this prefix.
        for clause in ("(~forall(a(), False))", "(~before(a(), True, b(), True))"):
            for op in ("&&", "||"):
                past = "(forall(c(), True) && (~exists(d(), True)))"
                for left, right in ((clause, past), (past, clause)):
                    text = f"{left} {op} {right}"
                    with self.subTest(spec=text):
                        spec = self.parser.parse_spec(text)
                        self.assertFalse(is_pure_past([spec]))

    def test_after_clauses_are_not_pure_past_in_either_polarity(self):
        ship = "after(order(), True, ship(), True)"
        deliver = "after(ship(), True, deliver(), True)"
        for text in (f"{ship} && {deliver}", f"(~{ship}) || (~{deliver})"):
            with self.subTest(spec=text):
                spec = self.parser.parse_spec(text)
                self.assertFalse(is_pure_past([spec]))

    def test_historical_output_and_current_state_do_not_require_future_events(self):
        spec = self.parser.parse_spec(
            """
            before(
                ship(order_id=o), True,
                a:approve(order_id=p),
                    (o == p) &&
                    (output(a) == "ok") &&
                    (int_from_state(stock(o)) > 0)
            )
            """,
            {"ship": {"order_id": "int"}, "approve": {"order_id": "int"}},
        )
        self.assertTrue(is_pure_past([spec]))

    def test_predicate_negation_does_not_negate_the_temporal_clause(self):
        spec = self.parser.parse_spec(
            "forall(pay(amount=x), ~(x == 0))", {"pay": {"amount": "int"}}
        )
        self.assertTrue(is_pure_past([spec]))


class TestRequiredOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()

    def test_empty_policy_requires_no_tool_outputs(self):
        self.assertEqual(get_required_outputs([]), set())

    def test_no_tools_require_outputs_when_specs_only_check_invocations(self):
        specs = [
            self.parser.parse_spec("before(send(), True, review(), True)"),
            self.parser.parse_spec("after(send(), True, notify(), True)"),
        ]
        self.assertEqual(get_required_outputs(specs), set())

    def test_unused_label_and_output_string_literal(self):
        spec = self.parser.parse_spec('forall(r:review(), "output(r)" == "ok")')
        self.assertEqual(get_required_outputs([spec]), set())

    def test_single_predicate_with_a_historical_output(self):
        spec = self.parser.parse_spec(
            'before(send(), True, r:review(), output(r) == "ok")'
        )
        self.assertEqual(get_required_outputs([spec]), {"review"})

    def test_labels_are_local_and_tools_are_deduplicated(self):
        texts = [
            """
            before(
                s:ship(), True,
                r:review(), ~(strlen(concat(output(r), "!")) < 2)
            ) || just_before(
                send(), True,
                r:scan(), regex_match(output(r), "ok")
            )
            """,
            """
            just_sequence(
                r:inspect(), contains(output(r), "bad"),
                publish(), True
            ) => forall(r:notify(), True)
            """,
            """
            ~sequence(
                s:scan(), True => (output(s) == "bad"),
                publish(), True
            )
            """,
        ]
        specs = [self.parser.parse_spec(text) for text in texts]
        expected = {"review", "scan", "inspect"}
        self.assertEqual(get_required_outputs(specs), expected)
        self.assertEqual(get_required_outputs(map(to_nnf, specs)), expected)

    def test_outputs_are_collected_across_conjoined_before_clauses(self):
        spec = self.parser.parse_spec("""
            before(ship(), True, r:review(), output(r) == "ok") &&
            before(ship(), True, a:approve(), output(a) == "ok") &&
            before(approve(), True, d:draft(), output(d) != "")
            """)
        self.assertEqual(get_required_outputs([spec]), {"review", "approve", "draft"})

    def test_cross_event_reference_is_not_attributed_to_the_wrong_tool(self):
        spec = self.parser.parse_spec(
            '~sequence(r:review(), True, ship(), output(r) == "ok")'
        )
        with self.assertRaisesRegex(ValueError, "own ev_constraint"):
            get_required_outputs([spec])


class TestStateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()
        cls.tools = {"send": {"id": "int"}, "review": {"id": "int"}}

    def test_before_collects_both_predicates_in_either_operand_order(self):
        for operator in ("before", "just_before"):
            for comparison in ("==", "!="):
                with self.subTest(operator=operator, comparison=comparison):
                    text = f"""
                        {operator}(
                            send(id=x), bool_from_state(ready(x)) {comparison} true,
                            review(id=y), true {comparison} bool_from_state(approved(y, x))
                        )
                    """
                    triggers, comparisons = self.parser.get_state_checks(text, self.tools)
                    self.assertEqual(comparisons, {"Eq": [], "Neq": []})
                    (events, reads), = triggers
                    self.assertEqual([e.name for e in events], ["send", "review"])
                    self.assertEqual([r.term.transformation for r in reads], ["ready", "approved"])
                    self.assertEqual([a.name for a in reads[1].term.args], ["y", "x"])

    def test_forall_and_negated_exists_under_boolean_operators(self):
        text = """
            exists(review(id=y), bool_from_state(blocked(y)) == true) =>
            forall(send(id=x), ~(strlen(concat(str_from_state(label(x)), "!")) < 2))
        """
        triggers, _ = self.parser.get_state_checks(text, self.tools)
        self.assertEqual(
            [([e.name for e in events], [r.term.transformation for r in reads])
             for events, reads in triggers],
            [(["review"], ["blocked"]), (["send"], ["label"])],
        )

    def test_negated_sequence_lists_the_final_event_first(self):
        for operator in ("sequence", "just_sequence"):
            with self.subTest(operator=operator):
                text = f"""
                    ~{operator}(
                        review(id=y), True,
                        send(id=x), bool_from_state(blocked(y, x)) == true
                    )
                """
                triggers, _ = self.parser.get_state_checks(text, self.tools)
                (events, reads), = triggers
                self.assertEqual([e.name for e in events], ["send", "review"])
                self.assertEqual([r.term.transformation for r in reads], ["blocked"])
                self.assertEqual([a.name for a in reads[0].term.args], ["y", "x"])
