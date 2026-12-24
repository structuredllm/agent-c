"""Evaluate event predicates and concrete values through the checker."""

import unittest

from agent_c import AgentCChecker, AgentCTypeError


class TestBooleanPredicates(unittest.TestCase):
    def test_event_negation_binds_before_binary_boolean_operators(self):
        for predicate, amount, allowed in (
            ("~(a == 1) && a == 2", 3, False),
            ("~(a == 1) || a == 2", 2, True),
            ("~(a == 1) => a == 2", 1, True),
            ("~(a == 1 && a == 2)", 3, True),
            ("~~(a == 1) && a == 2", 2, False),
        ):
            with self.subTest(predicate=predicate):
                checker = AgentCChecker(
                    {"charge": {"amount": "int"}},
                    f"forall(charge(amount=a), {predicate})",
                )
                event = {"name": "charge", "arguments": {"amount": amount}}
                self.assertEqual(checker.check(event), allowed)

    def test_forall_enforces_implication_in_event_predicate(self):
        """Only positive amounts must equal seven."""
        checker = AgentCChecker(
            {"charge": {"amount": "int"}},
            "forall(charge(amount=a), a > 0 => a == 7)",
        )
        for amount, allowed in [(0, True), (1, False), (7, True)]:
            with self.subTest(amount=amount):
                event = {"name": "charge", "arguments": {"amount": amount}}
                self.assertEqual(checker.check(event), allowed)


class TestArithmeticPredicates(unittest.TestCase):
    def test_decimal_literals_preserve_exact_policy_bounds(self):
        for predicate, accepted, rejected in (
            ("x <= 9007199254740995.0", 9007199254740995, 9007199254740996),
            ("x < 1.000000000000000000000000000001", 1, 2),
            ("x <= -1.000000000000000000000000000001", -2, -1),
            ("x / 0.10000000000000000001 < 10", 1, 2),
        ):
            with self.subTest(predicate=predicate):
                checker = AgentCChecker(
                    {"pay": {"amount": "int"}}, f"forall(pay(amount=x), {predicate})"
                )
                self.assertFalse(checker.check({"name": "pay", "arguments": {"amount": rejected}}))
                self.assertTrue(checker.check({"name": "pay", "arguments": {"amount": accepted}}))

    def test_positive_integer_exponent_accepts_zero_and_negative_bases(self):
        checker = AgentCChecker({"pay": {"amount": "int"}}, "forall(pay(amount=x), x ^ 2 <= 4)")
        for amount, allowed in ((0, True), (-2, True), (3, False)):
            event = {"name": "pay", "arguments": {"amount": amount}}
            self.assertEqual(checker.check(event), allowed)

    def test_division_requires_nonzero_literal_even_in_negated_predicates(self):
        for divisor in ("0", "0.0", "-0.0", "x", "(x + 1)", "(2 - 1)", "true"):
            with self.subTest(divisor=divisor), self.assertRaisesRegex(
                AgentCTypeError, "nonzero numeric literal"
            ):
                AgentCChecker(
                    {"pay": {"amount": "int"}},
                    f"forall(pay(amount=x), ~(10 / {divisor} == 9))",
                )

    def test_division_accepts_signed_integer_and_real_literals(self):
        for divisor, result in (("2", 3), ("(-2)", -3), ("+0.5", 12)):
            with self.subTest(divisor=divisor):
                checker = AgentCChecker(
                    {"pay": {"amount": "int"}},
                    f"forall(pay(amount=x), x / {divisor} == {result})",
                )
                self.assertTrue(checker.check({"name": "pay", "arguments": {"amount": 6}}))
                self.assertFalse(checker.check({"name": "pay", "arguments": {"amount": 4}}))


class TestStringValues(unittest.TestCase):
    def test_string_literals_preserve_quotes_backslashes_and_unicode(self):
        for literal, value, different in (
            ("'\"alice\"'", '"alice"', "alice"),
            (r'"\u0061lice"', r"\u0061lice", "alice"),
            ('"café😀"', "café😀", "cafe"),
        ):
            with self.subTest(literal=literal):
                checker = AgentCChecker(
                    {"read": {"id": "str"}},
                    f"forall(read(id=x), x == {literal})",
                )
                wrong = {"name": "read", "arguments": {"id": different}}
                exact = {"name": "read", "arguments": {"id": value}}
                self.assertFalse(checker.check(wrong))
                self.assertTrue(checker.check(exact))

    def test_string_outside_solver_range_is_not_silently_reencoded(self):
        checker = AgentCChecker({"read": {"id": "str"}}, [])
        with self.assertRaisesRegex(ValueError, "Unicode range"):
            checker.check({"name": "read", "arguments": {"id": "\U00030000"}})
        self.assertEqual(checker.trace, [])


class TestListValues(unittest.TestCase):
    def test_list_equality_ignores_object_key_order_but_preserves_array_order(self):
        checker = AgentCChecker(
            {"approve": {"items": "list"}, "send": {"items": "array"}},
            "~sequence(approve(items=x), True, send(items=y), x == y)",
        )
        items = [{"product": {"id": 1, "name": "Bob"}}, None]
        reordered = [{"product": {"name": "Bob", "id": 1}}, None]
        self.assertTrue(checker.check({"name": "approve", "arguments": {"items": items}}))
        self.assertFalse(checker.check({"name": "send", "arguments": {"items": reordered}}))
        self.assertTrue(checker.check({"name": "send", "arguments": {"items": items[::-1]}}))

    def test_list_state_observations_use_the_same_encoding_as_invocations(self):
        checker = AgentCChecker(
            {"send": {"items": "list"}},
            "forall(send(items=x), bool_from_state(allowed(x)) == true)",
        )
        event = {"name": "send", "arguments": {"items": [{"id": 1, "name": "Bob"}]}}
        args = ([{"name": "Bob", "id": 1}],)
        self.assertFalse(checker.check(event, [("allowed", args, False)]))
        self.assertTrue(checker.check(event, [("allowed", args, True)]))

    def test_list_arguments_reject_non_json_values_before_commit(self):
        checker = AgentCChecker(
            {"send": {"items": "list"}},
            "forall(send(items=x), bool_from_state(allowed(x)) == true)",
        )
        for value in ({1: "a"}, (1, 2), {1}, float("inf"), float("nan")):
            items = [{"nested": [value]}]
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    checker.check({"name": "send", "arguments": {"items": items}})
                with self.assertRaises(ValueError):
                    checker.check(
                        {"name": "send", "arguments": {"items": []}},
                        [("allowed", (items,), True)],
                    )
        self.assertEqual(checker.trace, [])
        self.assertEqual(checker.solver.num_scopes(), 0)


class TestRegexMatching(unittest.TestCase):
    def test_regex_uses_bound_argument_in_checker_context(self):
        checker = AgentCChecker(
            {"send": {"msg": "string"}},
            'forall(send(msg=x), regex_match(x, "(ab|cd)[0-9]+"))',
        )
        self.assertFalse(checker.check({"name": "send", "arguments": {"msg": "ab"}}))
        self.assertTrue(checker.check({"name": "send", "arguments": {"msg": "cd12"}}))

    def test_regex_preserves_whitespace_and_escaped_literals(self):
        for pattern, accepted, rejected in (
            ("a b", "a b", "ab"),
            ("[a ]", " ", "b"),
            (r"a\.b", "a.b", "axb"),
            (r"a\\b", r"a\b", "ab"),
        ):
            with self.subTest(pattern=pattern):
                checker = AgentCChecker(
                    {"send": {"msg": "string"}},
                    f'forall(send(msg=x), regex_match(x, "{pattern}"))',
                )
                self.assertFalse(checker.check({"name": "send", "arguments": {"msg": rejected}}))
                self.assertTrue(checker.check({"name": "send", "arguments": {"msg": accepted}}))

    def test_regex_rejects_unsupported_escapes_and_invalid_ranges(self):
        for pattern in (
            r"\d", r"[\w]", r"[\s]", r"[\d-z]", "[z-a]", "a{3,1}",
            "a{1,0}", "a{1,2147483648}", "a{2147483648}", "a{2147483648,}",
            "\U00030000",
        ):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                AgentCChecker(
                    {"send": {"msg": "string"}},
                    f'forall(send(msg=x), regex_match(x, "{pattern}"))',
                )

    def test_regex_zero_repetitions_match_only_the_empty_string(self):
        checker = AgentCChecker(
            {"send": {"msg": "string"}},
            'forall(send(msg=x), regex_match(x, "a{0,0}"))',
        )
        self.assertFalse(checker.check({"name": "send", "arguments": {"msg": "a"}}))
        self.assertTrue(checker.check({"name": "send", "arguments": {"msg": ""}}))

    def test_regex_repetition_anchors_and_negated_classes(self):
        for pattern, accepted, rejected in (
            ("(ab){2}", ["abab"], ["ab", "ababab"]),
            ("a{0}", [""], ["a"]),
            ("a{2,}", ["aa", "aaa"], ["", "a"]),
            ("a{0,}", ["", "aaa"], ["b"]),
            ("[^a-c0]", ["d", "1"], ["", "b", "0", "dd"]),
            ("^(abc|xyz)$", ["abc", "xyz"], ["xabc", "xyza"]),
            ("(^ab$|^cd$)", ["ab", "cd"], ["abcd"]),
            ("^$", [""], ["a"]),
        ):
            with self.subTest(pattern=pattern):
                checker = AgentCChecker(
                    {"send": {"msg": "string"}},
                    f'forall(send(msg=x), regex_match(x, "{pattern}"))',
                )
                for msg in rejected + accepted:
                    event = {"name": "send", "arguments": {"msg": msg}}
                    self.assertEqual(checker.check(event), msg in accepted, msg)

    def test_regex_rejects_anchors_away_from_known_boundaries(self):
        for pattern in ("a^b", "a$b", "a(^b|c)", "(a$)b", "(^a)+"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "anchor"):
                AgentCChecker(
                    {"send": {"msg": "string"}},
                    f'forall(send(msg=x), regex_match(x, "{pattern}"))',
                )

    def test_regex_uses_historical_output(self):
        checker = AgentCChecker(
            {"review": {}, "send": {}},
            'before(send(), True, r:review(), regex_match(output(r), "ok"))',
        )
        self.assertTrue(checker.check({"name": "review"}))
        checker.add_output_constr("not ok", 0)
        self.assertFalse(checker.check({"name": "send"}))
        self.assertTrue(checker.check({"name": "review"}))
        checker.add_output_constr("ok", 1)
        self.assertTrue(checker.check({"name": "send"}))
