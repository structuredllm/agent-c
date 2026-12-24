"""Offline Agent-C conversations through LiteLLM, τ², and the real domain tools."""

import json
import unittest
from collections import deque
from uuid import uuid4

import httpx
import litellm

from tau2.data_model.message import AssistantMessage, ToolMessage
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import Task, UserScenario
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry
from tau2.user.user_simulator import UserSimulator


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


class TestAgentCEndToEnd(unittest.TestCase):
    def run_dialogue(self, domain, user_turns, proposals, expected_calls):
        """Script only the model responses; compare executed and committed calls."""
        replies = {
            "gpt-4.1-mini": deque([*user_turns, "###STOP###"]),
            "Qwen/test": deque(proposals),
        }

        def respond(request):
            model = json.loads(request.content)["model"]
            self.assertTrue(replies[model], f"Unexpected request for {model}")
            reply = replies[model].popleft()
            message = {"role": "assistant", "content": None}
            if isinstance(reply, str):
                message["content"] = reply
            else:
                message["tool_calls"] = [
                    {
                        "id": f"call_{len(replies[model])}",
                        "type": "function",
                        "function": {
                            "name": reply["name"],
                            "arguments": json.dumps(reply["arguments"]),
                        },
                    }
                ]
            reason = "tool_calls" if "tool_calls" in message else "stop"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": reason}
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(respond)))
        # LiteLLM's synchronous client configuration is process-wide.
        for key in ("client_session", "api_base", "api_key", "drop_params"):
            self.addCleanup(setattr, litellm, key, getattr(litellm, key))
        litellm.client_session = client
        litellm.api_base = "https://agent-c.invalid/v1"
        # LiteLLM caches clients by key. Each dialogue needs its own transport.
        litellm.api_key = f"offline-{uuid4().hex}"

        env = registry.get_env_constructor(domain)()
        agent = registry.get_agent_factory("agent-c")(
            env.get_tools(),
            env.get_policy(),
            domain_name=domain,
            llm="openai/Qwen/test",
            llm_args={"max_fn_iters": 2},
        )
        scenario = UserScenario(instructions=user_turns[0])
        orchestrator = Orchestrator(
            domain=domain,
            environment=env,
            agent=agent,
            user=UserSimulator(
                llm="openai/gpt-4.1-mini", instructions=scenario.instructions
            ),
            task=Task(id=domain, user_scenario=scenario),
            validate_communication=True,
            max_steps=20,
        )
        result = orchestrator.run()
        self.assertEqual(result.termination_reason, TerminationReason.USER_STOP)
        self.assertFalse(any(replies.values()), replies)
        calls = [
            tool
            for msg in result.messages
            if isinstance(msg, AssistantMessage)
            for tool in msg.tool_calls or []
        ]
        outputs = [msg for msg in result.messages if isinstance(msg, ToolMessage)]
        self.assertEqual([tool.id for tool in calls], [msg.id for msg in outputs])
        self.assertEqual([msg.content for msg in outputs if msg.error], [])
        self.assertEqual(
            [{"name": tool.name, "arguments": tool.arguments} for tool in calls],
            expected_calls,
        )
        for history in (orchestrator.agent_state.trace, agent.checker.trace):
            self.assertEqual(
                [{"name": e["name"], "arguments": e["arguments"]} for e in history],
                expected_calls,
            )
        return orchestrator

    def test_airline_checks_ownership_and_executes_passenger_update(self):
        lookup = call("get_user_details", user_id="raj_sanchez_7340")
        other = call("get_reservation_details", reservation_id="4OG6T3")
        own = call("get_reservation_details", reservation_id="Q69X3R")
        confirm = call(
            "action_confirmed",
            action_name="update_reservation_passengers",
            action_id="Q69X3R",
        )
        passengers = [{"first_name": "Raj", "last_name": "Santos", "dob": "1965-09-13"}]
        update = call(
            "update_reservation_passengers",
            reservation_id="Q69X3R",
            passengers=passengers,
        )
        run = self.run_dialogue(
            "airline",
            ["I'm raj_sanchez_7340. Change my last name on Q69X3R to Santos.", "Yes."],
            [
                call("get_user_details", user_id=7340),  # Wrong type; do not coerce.
                lookup,
                other,
                own,
                "Change Sanchez to Santos?",
                confirm,
                update,
                "Done.",
            ],
            [lookup, own, confirm, update],
        )
        reservation = run.environment.get_db_state()["reservations"]["Q69X3R"]
        self.assertEqual(reservation["passengers"], passengers)

    def test_retail_requires_confirmation_and_refreshes_order_status(self):
        lookup = call("find_user_id_by_email", email="sofia.rossi2645@example.com")
        cancel = call(
            "cancel_pending_order", order_id="#W5918442", reason="no longer needed"
        )
        confirm = call(
            "action_confirmed",
            action_name="cancel_pending_order",
            action_id="#W5918442",
        )
        run = self.run_dialogue(
            "retail",
            ["Cancel #W5918442. My email is sofia.rossi2645@example.com.", "Yes."],
            [
                lookup,
                cancel,  # Not yet confirmed.
                "Confirm cancellation?",
                confirm,
                cancel,
                cancel,  # No longer pending.
                "Cancelled.",
            ],
            [lookup, confirm, cancel],
        )
        order = run.environment.get_db_state()["orders"]["#W5918442"]
        self.assertEqual(order["status"], "cancelled")
        refunds = [
            p for p in order["payment_history"] if p["transaction_type"] == "refund"
        ]
        self.assertEqual(len(refunds), 1)

    def test_retail_exhausted_retries_leave_order_untouched(self):
        cancel = call(
            "cancel_pending_order", order_id="#W5918442", reason="no longer needed"
        )
        run = self.run_dialogue("retail", ["Cancel #W5918442."], [cancel, cancel], [])
        order = run.environment.get_db_state()["orders"]["#W5918442"]
        self.assertEqual(order["status"], "pending")

    def test_telecom_failed_lookup_then_authorized_line_only(self):
        failed = call("get_customer_by_name", full_name="John Smith", dob="1900-01-01")
        lookup = call("get_customer_by_name", full_name="John Smith", dob="1985-06-15")
        other = call("get_details_by_id", id="L1004")
        own = call("get_details_by_id", id="L1001")
        run = self.run_dialogue(
            "telecom",
            ["I'm John Smith, born 1985-06-15. Check my line L1001."],
            [failed, own, lookup, other, own, "I found your line."],
            [failed, lookup, own],
        )
        self.assertEqual(run.agent.checker.trace[0]["output"], "")
        self.assertIn("C1001", run.agent.checker.trace[1]["output"])
