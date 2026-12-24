"""Multi-rule scenarios and self-contained τ² policies, without benchmark imports."""

import unittest

from agent_c import AgentCChecker


class TestTransactionPolicies(unittest.TestCase):
    def test_transfer_requires_positive_amount_and_two_matching_prerequisites(self):
        checker = AgentCChecker(
            {
                "login": {"account": "int"},
                "authorize": {"account": "int", "limit": "int"},
                "transfer": {"account": "int", "amount": "int"},
            },
            [
                "forall(transfer(amount=n), n > 0)",
                "before(transfer(account=x), True, login(account=y), x == y)",
                """
                before(
                    transfer(account=x, amount=n), True,
                    authorize(account=y, limit=m), (x == y) && (n <= m)
                )
                """,
            ],
        )

        def transfer(amount):
            return checker.check(
                {"name": "transfer", "arguments": {"account": 1, "amount": amount}}
            )

        def authorize(account, limit):
            event = {
                "name": "authorize",
                "arguments": {"account": account, "limit": limit},
            }
            self.assertTrue(checker.check(event))

        authorize(1, 50)
        self.assertFalse(transfer(50))  # Missing login.
        self.assertTrue(
            checker.check({"name": "login", "arguments": {"account": 1}})
        )
        authorize(2, 100)
        self.assertFalse(transfer(75))  # Cannot borrow another account's limit.
        self.assertFalse(transfer(0))  # Both prerequisites hold, but forall fails.
        self.assertTrue(transfer(50))
        authorize(1, 100)
        self.assertTrue(transfer(75))

    def test_purchase_matches_historical_output_and_current_state(self):
        checker = AgentCChecker(
            {"login": {"user": "int"}, "buy": {"item": "int", "quantity": "int"}},
            """
            before(
                buy(item=i, quantity=q), True,
                a:login(user=u),
                    (str_from_state(owner(i)) == output(a)) &&
                    (int_from_state(stock(i)) >= q)
            )
            """,
        )
        self.assertTrue(checker.check({"name": "login", "arguments": {"user": 1}}))
        checker.add_output_constr("Alice", 0)

        def buy(owner, stock):
            return checker.check(
                {"name": "buy", "arguments": {"item": 7, "quantity": 2}},
                [("owner", (7,), owner), ("stock", (7,), stock)],
            )

        self.assertFalse(buy("Bob", 2))
        self.assertFalse(buy("Alice", 1))
        self.assertTrue(buy("Alice", 2))
        # Re-evaluate the same item at the next time step, not the old snapshot.
        self.assertFalse(buy("Alice", 0))
        self.assertTrue(buy("Alice", 3))
        self.assertEqual(
            [e["name"] for e in checker.trace], ["login", "buy", "buy"]
        )

    def test_withdrawal_requires_matching_grant_and_current_account_limit(self):
        checker = AgentCChecker(
            {
                "grant": {"user": "int", "account": "int"},
                "withdraw": {"user": "int", "account": "int", "amount": "int"},
            },
            """
            before(
                withdraw(user=u, account=a, amount=n), True,
                g:grant(user=v, account=b),
                    (u == v) && (a == b) && (output(g) == "ok") &&
                    (int_from_state(limit(u, a)) >= n)
            )
            """,
        )

        def grant(user, account):
            event = {"name": "grant", "arguments": {"user": user, "account": account}}
            self.assertTrue(checker.check(event))
            checker.add_output_constr("ok", len(checker.trace) - 1)

        def withdraw(limit):
            event = {
                "name": "withdraw",
                "arguments": {"user": 1, "account": 7, "amount": 50},
            }
            return checker.check(event, [("limit", (1, 7), limit)])

        grant(1, 8)
        grant(2, 7)
        self.assertFalse(withdraw(100))  # Cannot combine two different grants.
        grant(1, 7)
        self.assertFalse(withdraw(49))
        self.assertTrue(withdraw(50))
        self.assertFalse(withdraw(0))  # The earlier limit is no longer current.


class TestTau2Policies(unittest.TestCase):
    def test_retail_order_details_require_a_lookup_matching_the_owner(self):
        checker = AgentCChecker(
            {
                "get_order_details": {"order_id": "string"},
                "find_user_id_by_email": {"email": "string"},
                "find_user_id_by_name_zip": {
                    "first_name": "string",
                    "last_name": "string",
                    "zip": "string",
                },
            },
            """
            before(
                get_order_details(order_id=o1), True,
                f:find_user_id_by_email(email=.*),
                    output(f) != "Error: User not found" &&
                    str_from_state(get_order_belongs_to(o1)) == output(f)
            ) || before(
                get_order_details(order_id=o1), True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*),
                    output(f) != "Error: User not found" &&
                    str_from_state(get_order_belongs_to(o1)) == output(f)
            )
            """,
        )
        order = {"name": "get_order_details", "arguments": {"order_id": "O1"}}
        owner = [("get_order_belongs_to", ("O1",), "U1")]
        email = {
            "name": "find_user_id_by_email",
            "arguments": {"email": "a@example.org"},
        }
        self.assertTrue(checker.check(email))
        checker.add_output_constr("U2", 0)
        self.assertFalse(checker.check(order, owner))

        by_name = {
            "name": "find_user_id_by_name_zip",
            "arguments": {"first_name": "Sam", "last_name": "Lee", "zip": "12345"},
        }
        self.assertTrue(checker.check(by_name))
        checker.add_output_constr("U1", 1)
        self.assertTrue(checker.check(order, owner))

    def test_airline_certificate_requires_eligibility_and_confirmation(self):
        checker = AgentCChecker(
            {
                "send_certificate": {"user_id": "string", "amount": "int"},
                "get_user_details": {"user_id": "string"},
                "action_confirmed": {"action_name": "string", "action_id": "string"},
            },
            """
            before(
                send_certificate(user_id=user_id_0, amount=amount), True,
                user:get_user_details(user_id=user_id_1),
                    output(user) != "Error: User not found" &&
                    user_id_0 == user_id_1 &&
                    bool_from_state(certificate_eligible(user_id_0, amount)) == true
            ) && before(
                send_certificate(user_id=user_id, amount=amount), True,
                action_confirmed(action_name=a0, action_id=a1),
                    a0 == "send_certificate" && a1 == user_id
            )
            """,
        )
        lookup = {"name": "get_user_details", "arguments": {"user_id": "U1"}}
        self.assertTrue(checker.check(lookup))
        checker.add_output_constr("ok", 0)

        certificate = {
            "name": "send_certificate",
            "arguments": {"user_id": "U1", "amount": 50},
        }

        def send(eligible):
            return checker.check(
                certificate, [("certificate_eligible", ("U1", 50), eligible)]
            )

        self.assertFalse(send(True))  # Missing confirmation.
        confirmation = {
            "name": "action_confirmed",
            "arguments": {"action_name": "send_certificate", "action_id": "U1"},
        }
        self.assertTrue(checker.check(confirmation))
        self.assertFalse(send(False))
        self.assertTrue(send(True))

    def test_telecom_bills_require_a_successful_lookup_for_the_same_id(self):
        checker = AgentCChecker(
            {
                "get_bills_for_customer": {"customer_id": "string", "limit": "int"},
                "get_customer_by_phone": {"phone_number": "string"},
                "get_customer_by_id": {"customer_id": "string"},
                "get_customer_by_name": {"full_name": "string", "dob": "string"},
            },
            """
            before(
                get_bills_for_customer(customer_id=c_id, limit=.*), True,
                f:get_customer_by_phone(phone_number=p_id),
                    output(f) != "Error" &&
                    bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true
            ) || before(
                get_bills_for_customer(customer_id=c_id, limit=.*), True,
                f:get_customer_by_id(customer_id=d_id),
                    output(f) != "Error" && d_id == c_id
            ) || before(
                get_bills_for_customer(customer_id=c_id, limit=.*), True,
                f:get_customer_by_name(full_name=fn, dob=b),
                    output(f) != "" &&
                    bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true
            )
            """,
        )
        lookup = {"name": "get_customer_by_id", "arguments": {"customer_id": "C1"}}

        def get_bills(customer_id):
            return checker.check(
                {
                    "name": "get_bills_for_customer",
                    "arguments": {"customer_id": customer_id, "limit": 3},
                }
            )

        self.assertTrue(checker.check(lookup))
        checker.add_output_constr("Error", 0)
        self.assertFalse(get_bills("C1"))
        self.assertTrue(checker.check(lookup))
        checker.add_output_constr("ok", 1)
        self.assertFalse(get_bills("C2"))
        self.assertTrue(get_bills("C1"))
