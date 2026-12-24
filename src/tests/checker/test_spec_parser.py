"""DSL syntax, operator precedence, variable binding and type checking."""

import unittest

from agent_c import AgentCTypeError
from agent_c.parsers import AgentCSpecParser


class TestSpecGrammar(unittest.TestCase):
    def test_boolean_precedence_at_policy_and_event_levels(self):
        parser = AgentCSpecParser()
        clauses = [f"forall({name}(), True)" for name in "abcd"]
        predicates = [f"{i} == 0" for i in range(4)]
        for pattern, grouped in (
            ("{} && {} || {}", "({} && {}) || {}"),
            ("{} || {} && {}", "{} || ({} && {})"),
            ("{} || {} => {} && {}", "({} || {}) => ({} && {})"),
            ("{} => {} => {}", "{} => ({} => {})"),
            ("{} && {} && {}", "({} && {}) && {}"),
            ("{} || {} || {}", "({} || {}) || {}"),
        ):
            with self.subTest(pattern=pattern, level="policy"):
                actual = parser.parse_spec(pattern.format(*clauses))
                expected = parser.parse_spec(grouped.format(*clauses))
                self.assertEqual(str(actual), str(expected))
            with self.subTest(pattern=pattern, level="event"):
                actual = parser.parse_spec(f"forall(pay(), {pattern.format(*predicates)})")
                expected = parser.parse_spec(f"forall(pay(), {grouped.format(*predicates)})")
                self.assertEqual(str(actual), str(expected))

    def test_arithmetic_precedence_and_associativity(self):
        parser = AgentCSpecParser()
        for expression, grouped in (
            ("2 * 3 + 1", "(2 * 3) + 1"),
            ("2 + 3 * 4", "2 + (3 * 4)"),
            ("8 - 3 - 2", "(8 - 3) - 2"),
            ("8 / 2 * 3", "(8 / 2) * 3"),
            ("12 / 3 / 2", "(12 / 3) / 2"),
            ("-2 + 1", "(-2) + 1"),
            ("-2 ^ 2", "-(2 ^ 2)"),
            ("2 * 3 ^ 2", "2 * (3 ^ 2)"),
            ("2 ^ 3 * 2", "(2 ^ 3) * 2"),
        ):
            with self.subTest(expression=expression):
                actual = parser.parse_spec(f"forall(pay(), {expression} == 0)")
                expected = parser.parse_spec(f"forall(pay(), {grouped} == 0)")
                self.assertEqual(str(actual), str(expected))

    def test_exponents_require_positive_integer_literals(self):
        parser = AgentCSpecParser()
        for exponent in ("0", "-1", "0.5", "2.0", "x", "(1 + 1)", "3 ^ 2", "true"):
            with self.subTest(exponent=exponent), self.assertRaisesRegex(
                AgentCTypeError, "positive integer literal"
            ):
                parser.parse_spec(f"forall(pay(amount=x), ~(x ^ {exponent} == 0))")

    def test_case_conversion_is_not_a_string_operator(self):
        parser = AgentCSpecParser()
        for op in ("to_lower", "to_upper"):
            with self.subTest(op=op), self.assertRaises(AgentCTypeError):
                parser.parse_spec(f'forall(send(msg=x), {op}(x) == "abc")')

    def test_regex_requires_a_literal_pattern(self):
        parser = AgentCSpecParser()
        for pattern in ("x", 'concat(x, "abc")', "str_from_state(pattern(x))"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(
                AgentCTypeError, "string literal pattern"
            ):
                parser.parse_spec(f"forall(send(msg=x), regex_match(x, {pattern}))")

    def test_standalone_regex_expression(self):
        text = 'regex_match("abc", "^[a-z]{3}$")'
        spec = AgentCSpecParser().parse_spec(f"forall(send(), {text})")
        expr = spec.evconstraint.constraint
        self.assertEqual(str(expr), text)
        self.assertEqual(repr(expr), text)
        self.assertTrue(expr.to_z3())

    def test_before_and_after_reject_nested_chains(self):
        parser = AgentCSpecParser()
        for operator in ("before", "after"):
            text = f"""
                {operator}(
                    send(), True,
                    exists(review(), True) &&
                    {operator}(review(), True, draft(), True)
                )
            """
            with self.subTest(operator=operator), self.assertRaises(AgentCTypeError):
                parser.parse_spec(text)

    def test_binary_temporal_operators_reject_one_or_three_events(self):
        parser = AgentCSpecParser()
        for operator in (
            "before",
            "after",
            "sequence",
            "just_before",
            "just_after",
            "just_sequence",
        ):
            for text in (
                f"{operator}(open(), True)",
                f"{operator}(open(), True, read(), True, close(), True)",
            ):
                with self.subTest(spec=text), self.assertRaises(AgentCTypeError):
                    parser.parse_spec(text)


class TestSpecificationTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = AgentCSpecParser()
        cls.tools = {
            "pay": {"amount": "integer", "fee": "number", "note": "text"},
            "approve": {"id": "int", "valid": "boolean"},
        }

    def test_tool_and_argument_names_are_checked_before_merging_patterns(self):
        for event, error in (
            ("unknown()", "Unknown tool: unknown"),
            ("p:unknown(id=x)", "Unknown tool: unknown"),
            ("pay(typo=.*)", "Unknown argument typo"),
            ("p:pay(typo=x)", "Unknown argument typo"),
            ("pay(amount=x, amount=y)", "Duplicate argument amount"),
            ("p:pay(amount=.*, amount=x)", "Duplicate argument amount"),
            ("pay(x)", "named argument"),
        ):
            with self.subTest(event=event), self.assertRaisesRegex(AgentCTypeError, error):
                self.parser.parse_spec(f"forall({event}, True)", self.tools)
        with self.assertRaisesRegex(AgentCTypeError, "Unknown tool"):
            self.parser.parse_spec("forall(pay(), True)", {})

    def test_argument_patterns_only_bind_variables_or_wildcards(self):
        for pattern in (
            "42", "-1", "1.5", '"fixed"', "true", "[1, 2]", "x + 1", "+x",
            "strlen(x)", "output(p)", "int_from_state(total(x))",
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(
                AgentCTypeError, "Invalid argument pattern for pay.amount"
            ):
                self.parser.parse_spec(f"forall(p:pay(amount={pattern}), True)", self.tools)

    def test_capitalized_booleans_cannot_be_argument_bindings(self):
        for value in ("True", "False"):
            text = f"before(pay(), True, approve(valid={value}), True)"
            for tools in (None, self.tools):
                with self.subTest(value=value, tools=tools), self.assertRaisesRegex(
                    AgentCTypeError, "Invalid argument pattern for approve.valid"
                ):
                    self.parser.parse_spec(text, tools)
            self.parser.parse_spec(
                f"before(pay(), True, approve(valid=v), v == {value.lower()})", self.tools
            )

    def test_repeated_bindings_are_rejected_for_every_temporal_operator(self):
        for operator in ("forall", "exists"):
            with self.subTest(operator=operator), self.assertRaisesRegex(
                AgentCTypeError, "Repeated binding x"
            ):
                self.parser.parse_spec(f"{operator}(pay(amount=x, fee=x), True)", self.tools)
        for operator in ("before", "after", "sequence", "just_before", "just_after", "just_sequence"):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(AgentCTypeError, "Repeated binding x"):
                    self.parser.parse_spec(
                        f"{operator}(pay(amount=x), True, approve(id=x), True)", self.tools
                    )
                self.parser.parse_spec(
                    f"{operator}(pay(amount=x), True, approve(id=y), x == y)", self.tools
                )

    def test_variables_must_be_bound_in_the_same_clause_before_use(self):
        for text in (
            "forall(pay(amount=x), amount > 0)",
            "forall(pay(amount=.*), amount > 0)",
            "forall(pay(), amount > 0)",
            "before(pay(amount=x), y > 0, approve(id=y), True)",
            "forall(pay(amount=x), True) && forall(approve(id=y), x == y)",
            "forall(pay(note=s), contains(concat(s, missing), s))",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(AgentCTypeError, "Unbound variable"):
                self.parser.parse_spec(text, self.tools)

    def test_incompatible_operand_types_are_rejected(self):
        for predicate in (
            "x == true", 'x != "7"', "s < 2", "x + s > 0", "x * true == 0",
            "strlen(x) > 0", "contains(s, x)", "startswith(x, s)", "endswith(s, x)",
            "concat(s, x) == s", "regex_match(x, s)", "bool_from_state(valid(x)) == 1",
        ):
            with self.subTest(predicate=predicate), self.assertRaises(AgentCTypeError):
                self.parser.parse_spec(f"forall(pay(amount=x, note=s), {predicate})", self.tools)
        with self.assertRaisesRegex(AgentCTypeError, "Cannot compare string and number"):
            self.parser.parse_spec(
                "before(pay(amount=x), True, a:approve(), output(a) == x)", self.tools
            )

    def test_independent_clauses_can_reuse_names_with_different_types(self):
        self.parser.parse_spec("""
            forall(pay(amount=x, fee=y), x + y >= 1.5 && x != y) &&
            forall(pay(note=x, amount=.*), contains(concat(x, "!"), x) && strlen(x) > 0) &&
            forall(approve(valid=x), x == true)
        """, self.tools)
