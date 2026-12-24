"""Enforce temporal ordering, adjacency, prohibitions and future obligations over traces."""

import unittest

from z3 import sat, unsat

from agent_c import AgentCChecker


class TestBefore(unittest.TestCase):
    def test_retry_cannot_serve_as_its_own_prior_attempt(self):
        checker = AgentCChecker(
            {"attempt": {"job": "int", "number": "int"}},
            "before(attempt(job=x, number=n), n > 1, attempt(job=y), x == y)",
        )

        def attempt(job, number):
            return checker.check(
                {"name": "attempt", "arguments": {"job": job, "number": number}}
            )

        self.assertFalse(attempt(1, 2))
        self.assertTrue(attempt(2, 1))
        self.assertFalse(attempt(1, 2))  # Neither the rejected call nor job 2 counts.
        self.assertTrue(attempt(1, 1))
        self.assertTrue(attempt(1, 2))

    def test_just_before_requires_immediately_preceding_success(self):
        checker = AgentCChecker(
            {"review": {}, "edit": {}, "send": {}},
            'just_before(send(), True, r:review(), output(r) == "ok")',
        )
        send = {"name": "send", "arguments": {}}

        def review(result):
            self.assertTrue(checker.check({"name": "review", "arguments": {}}))
            checker.add_output_constr(result, len(checker.trace) - 1)

        self.assertFalse(checker.check(send))  # No event at time -1.
        review("ok")
        self.assertTrue(checker.check({"name": "edit", "arguments": {}}))
        self.assertFalse(checker.check(send))
        review("failed")
        self.assertFalse(checker.check(send))
        review("ok")
        self.assertTrue(checker.check(send))

    def test_disjunction_of_before_policies_requires_one_policy_for_entire_trace(self):
        checker = AgentCChecker(
            {name: {"doc": "int"} for name in ("sign", "review", "publish")},
            """
            (before(publish(doc=x), True, sign(doc=y), x == y)) ||
            (before(publish(doc=x), True, review(doc=y), x == y))
            """,
        )

        def call(action, doc):
            return checker.check({"name": action, "arguments": {"doc": doc}})

        self.assertTrue(call("sign", 1))
        self.assertTrue(call("publish", 1))
        self.assertTrue(call("review", 2))
        # The first publication already rules out the review-only policy.
        self.assertFalse(call("publish", 2))
        self.assertTrue(call("sign", 2))
        self.assertTrue(call("publish", 2))


class TestAfter(unittest.TestCase):
    def test_after_prevents_ending_until_obligation_is_met(self):
        checker = AgentCChecker({"open": {}, "close": {}}, "after(open(), True, close(), True)")
        self.assertEqual(checker.can_end(), sat)
        self.assertTrue(checker.check({"name": "open", "arguments": {}}))
        self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(checker.check({"name": "close", "arguments": {}}))
        self.assertEqual(checker.can_end(), sat)

    def test_after_tracks_overlapping_obligations_by_ticket(self):
        checker = AgentCChecker(
            {"open": {"ticket": "int"}, "close": {"ticket": "int"}},
            "after(open(ticket=x), True, close(ticket=y), x == y)",
        )
        for action, ticket in [("close", 1), ("open", 1), ("open", 2), ("close", 2)]:
            event = {"name": action, "arguments": {"ticket": ticket}}
            self.assertTrue(checker.check(event), event)

        # Closing ticket 2 cannot discharge ticket 1, nor can its earlier close.
        self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(
            checker.check({"name": "close", "arguments": {"ticket": 1}})
        )
        self.assertEqual(checker.can_end(), sat)

    def test_receipt_before_dispatch_does_not_complete_chained_obligations(self):
        checker = AgentCChecker(
            {name: {"order": "int"} for name in ("accept", "dispatch", "receipt")},
            [
                "after(accept(order=x), True, dispatch(order=y), x == y)",
                "after(dispatch(order=y), True, receipt(order=z), y == z)",
            ],
        )

        def record(action, order):
            event = {"name": action, "arguments": {"order": order}}
            self.assertTrue(checker.check(event), event)

        record("accept", 7)
        record("receipt", 7)
        self.assertEqual(checker.can_end(), unsat)
        record("dispatch", 7)
        self.assertEqual(checker.can_end(), unsat)
        record("receipt", 8)
        self.assertEqual(checker.can_end(), unsat)
        record("receipt", 7)
        self.assertEqual(checker.can_end(), sat)

    def test_rejected_completion_preserves_pending_obligation(self):
        checker = AgentCChecker(
            {name: {"job": "int"} for name in ("start", "verify", "finish")},
            [
                "after(start(job=x), True, finish(job=y), x == y)",
                "before(finish(job=x), True, verify(job=y), x == y)",
            ],
        )

        def call(action, job):
            return checker.check({"name": action, "arguments": {"job": job}})

        self.assertTrue(call("start", 1))
        self.assertTrue(call("verify", 2))
        self.assertFalse(call("finish", 1))
        self.assertTrue(call("finish", 2))
        self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(call("verify", 1))
        self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(call("finish", 1))
        self.assertEqual(checker.can_end(), sat)

    def test_just_after_requires_next_call_to_match_trigger(self):
        checker = AgentCChecker(
            {"start": {"job": "int"}, "finish": {"job": "int"}, "wait": {}},
            "just_after(start(job=x), x > 0, finish(job=y), x == y)",
        )
        wait = {"name": "wait", "arguments": {}}
        self.assertTrue(checker.check({"name": "start", "arguments": {"job": 0}}))
        self.assertTrue(checker.check(wait))  # Guard did not fire.
        self.assertTrue(checker.check({"name": "start", "arguments": {"job": 1}}))
        self.assertEqual(checker.can_end(), unsat)
        self.assertFalse(checker.check(wait))
        self.assertFalse(checker.check({"name": "finish", "arguments": {"job": 2}}))
        self.assertTrue(checker.check({"name": "finish", "arguments": {"job": 1}}))
        self.assertEqual(checker.can_end(), sat)

    def test_after_rejects_an_infinite_chain_of_incrementing_calls(self):
        checker = AgentCChecker(
            {"start": {"arg": "int"}},
            "after(start(arg=i), True, start(arg=j), j == i + 1)",
        )
        start = {"name": "start", "arguments": {"arg": 0}}
        self.assertFalse(checker.check(start))
        self.assertEqual(checker.trace, [])


class TestSequence(unittest.TestCase):
    def test_negated_sequence_matches_nonconsecutive_events_by_id(self):
        checker = AgentCChecker(
            {name: {"doc": "int"} for name in ("publish", "archive", "edit")},
            "~sequence(archive(doc=x), True, edit(doc=y), y == x)",
        )

        def call(action, doc):
            return checker.check({"name": action, "arguments": {"doc": doc}})

        self.assertTrue(call("edit", 1))  # Editing before archiving is allowed.
        self.assertTrue(call("archive", 1))
        self.assertTrue(call("publish", 2))
        self.assertFalse(call("edit", 1))  # An intervening call does not break sequence.
        self.assertTrue(call("edit", 2))

    def test_negated_sequence_forbids_edit_only_after_send(self):
        checker = AgentCChecker(
            {"send": {}, "edit": {}}, "~sequence(send(), True, edit(), True)"
        )
        edit = {"name": "edit", "arguments": {}}
        send = {"name": "send", "arguments": {}}
        self.assertTrue(checker.check(edit))
        self.assertTrue(checker.check(send))
        self.assertFalse(checker.check(edit))
        self.assertEqual(checker.trace, [edit, send])

    def test_negated_just_sequence_matches_adjacent_events_by_id(self):
        checker = AgentCChecker(
            {name: {"doc": "int"} for name in ("archive", "edit")},
            "~just_sequence(archive(doc=x), True, edit(doc=y), y == x)",
        )

        def call(name, doc):
            return checker.check({"name": name, "arguments": {"doc": doc}})

        self.assertTrue(call("archive", 1))
        self.assertFalse(call("edit", 1))
        self.assertTrue(call("edit", 2))
        self.assertTrue(call("edit", 1))  # An intervening call breaks adjacency.

    def test_just_sequence_checks_output_in_its_own_event_constraint(self):
        checker = AgentCChecker(
            {"scan": {}, "publish": {}},
            '~just_sequence(s:scan(), output(s) == "failed", publish(), True)',
        )
        scan = {"name": "scan", "arguments": {}}
        publish = {"name": "publish", "arguments": {}}
        self.assertTrue(checker.check(scan))
        checker.add_output_constr("failed", 0)
        self.assertFalse(checker.check(publish))
        self.assertTrue(checker.check(scan))
        checker.add_output_constr("ok", 1)
        self.assertTrue(checker.check(publish))

    def test_just_sequence_requires_two_consecutive_events(self):
        checker = AgentCChecker(
            {"open": {}, "close": {}, "wait": {}},
            "just_sequence(open(), True, close(), True)",
        )
        for name in ("open", "wait", "close", "open"):
            self.assertTrue(checker.check({"name": name, "arguments": {}}))
            self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(checker.check({"name": "close", "arguments": {}}))
        self.assertEqual(checker.can_end(), sat)


class TestExistenceAndFutureWitnesses(unittest.TestCase):
    def test_negated_exists_rejects_either_invalid_amount_or_excess_total(self):
        checker = AgentCChecker(
            {"charge": {"amount": "int", "fee": "int"}},
            "~exists(charge(amount=a, fee=f), (a <= 0) || ((a + f) > 100))",
        )
        cases = [(0, 1, False), (99, 1, True), (99, 2, False), (100, 0, True)]
        for amount, fee, allowed in cases:
            with self.subTest(amount=amount, fee=fee):
                event = {"name": "charge", "arguments": {"amount": amount, "fee": fee}}
                self.assertEqual(checker.check(event), allowed)

    def test_future_policy_allows_future_witnesses(self):
        checker = AgentCChecker(
            {"start": {}, "finish": {}, "wait": {}},
            [
                "exists(finish(), True)",
                "sequence(start(), True, finish(), True)",
                "just_sequence(start(), True, finish(), True)",
            ],
        )
        self.assertFalse(checker.past_only)
        for name in ("wait", "start"):
            self.assertTrue(checker.check({"name": name, "arguments": {}}))
            self.assertEqual(checker.can_end(), unsat)
        self.assertTrue(checker.check({"name": "finish", "arguments": {}}))
        self.assertEqual(checker.can_end(), sat)

    def test_future_obligation_cannot_use_an_empty_step(self):
        checker = AgentCChecker(
            {"start": {}, "finish": {}},
            [
                "after(start(), True, finish(), True)",
                "~just_sequence(start(), True, finish(), True)",
                "~sequence(start(), True, start(), True)",
            ],
        )
        self.assertFalse(checker.check({"name": "start", "arguments": {}}))
        self.assertEqual(checker.trace, [])

    def test_conjoined_prohibitions_leave_no_valid_call_after_start(self):
        checker = AgentCChecker(
            {"start": {}, "finish": {}},
            """
            after(start(), True, finish(), True) &&
            ~just_sequence(start(), True, finish(), True) &&
            ~sequence(start(), True, start(), True)
            """,
        )
        start = {"name": "start", "arguments": {}}
        self.assertFalse(checker.check(start))
        self.assertEqual(checker.trace, [])

    def test_future_obligation_allows_an_intervening_call(self):
        checker = AgentCChecker(
            {"start": {}, "wait": {}, "finish": {}},
            [
                "after(start(), True, finish(), True)",
                "~just_sequence(start(), True, finish(), True)",
                "~sequence(start(), True, start(), True)",
            ],
        )
        for name in ("start", "wait", "finish"):
            self.assertTrue(checker.check({"name": name, "arguments": {}}))
        self.assertEqual(checker.can_end(), sat)
