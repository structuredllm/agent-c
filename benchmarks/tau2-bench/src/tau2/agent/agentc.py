from __future__ import annotations

import copy
import datetime
import gc
import json
import math
import random
import re
import string
import os
from dataclasses import dataclass
from loguru import logger
import uuid
import pdb
import litellm

# litellm._turn_on_debug()

from litellm import completion as litellm_completion
from datetime import datetime

from agent_c import AgentCChecker
from agent_c.parse_tree import (
    And, Before, BinaryOperator, Concat, Exists, ForAll, FromState, JustBefore,
    JustSequence, Not, Or, RegExMatch, Sequence, UnaryOperator, Variable,
)
from agent_c.utils import to_nnf

from crane import BaseLM

import numpy as np
import torch
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import sys
import os
import json
from functools import partial

import re
import z3
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer
from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import (
    HalfDuplexAgent,
    ValidAgentInputMessage,
    is_valid_agent_history_message,
)
from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    UserMessage,
    ToolMessage,
)
from tau2.data_model.tasks import Action, Task
from pydantic import BaseModel
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import to_litellm_messages
from tau2.domains.telecom.data_model import (
    LineStatus, BillStatus
)


AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.
""".strip()

SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()


Z3_RETRY_LIMIT = 10


class Choice:
    def __init__(self, message):
        self.message = message


class Message:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self):
        if self.tool_calls is None or len(self.tool_calls) == 0:
            return {
                "role": "assistant",
                "content": self.content,
            }
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": self.tool_calls,
        }


class CompletionResult:
    def __init__(self, choices, metadata):
        self.choices = choices
        self._hidden_params = {"response_cost": 0.0, "metadata": metadata}


class AgentCState(BaseModel):
    """The state of the agent."""

    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    trace: list[Any]
    db_state: dict[str, Any] = {}
    metadata: dict[str, Any] = {}


class AgentC(LLMConfigMixin, HalfDuplexAgent[AgentCState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        llm: str,
        llm_args: Optional[dict] = None,
        env_type: str,
        spec: Any = None,
        **model_args: Any,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )
        # LLMConfigMixin set `self.llm` to the model-name string and
        # `self.llm_args` to a deepcopy of the args dict.  The rest of
        # this file historically used `self.model_name` for the model
        # name and `self.llm` for the BaseLM instance; we keep the
        # `self.model_name` alias here and rename the BaseLM holder to
        # `self.base_lm` to avoid the namespace collision with
        # LLMConfigMixin.
        self.spec = spec if spec is not None else []
        self.model_name = self.llm
        model_name = self.model_name
        self.closed_model = model_name.lower().startswith(("openai/", "bedrock/"))
        self.env_type = env_type
        device = model_args.get("device", None)
        self.batch_size = model_args.get("batch_size", 1)
        self.grammar = "tool_call_json"
        self.start_symbol = model_args.get("start_word", "<tool_call>")
        if "gemma" in model_name:
            self.start_symbol = model_args.get("start_word", "```tool_code")
        self.end_symbol = model_args.get("end_word", "</tool_call>")
        if "gemma" in model_name:
            self.end_symbol = model_args.get("end_word", "```")
        self.temperature = model_args.get("temperature", 0.0)
        self.recurrence_penalty = model_args.get("recurrence_penalty", 0.2)
        self.stop_words = model_args.get("stop_words", None)
        if self.stop_words is None:
            self.stop_words = ["###STOP###"]
        self.max_num_tokens = model_args.get("max_num_tokens", 2048)
        self.max_itergen_backwards = model_args.get("max_itergen_backwards", 100)

        self.max_fn_iters = model_args.get("max_fn_iters", 5)
        self.max_fn_arg_iters = model_args.get("max_fn_arg_iters", 10)
        self.max_fn_arg_val_iters = model_args.get("max_fn_arg_val_iters", 5)

        if "32B" in model_name:
            self.max_num_tokens = 4096
        print(f"Max tokens: {self.max_num_tokens}")

        gen_kwargs = {
            "max_new_tokens": self.max_num_tokens,
            "do_sample": True if self.temperature > 0 else False,
        }

        # device
        if device:
            self.device = device
        elif torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        print(f"Assuming start and end symbols are in the grammar.")

        self.print_config()
        self.config = {"model_name": model_name, **model_args}
        if self.closed_model:
            self.base_lm = None
            self.hf_model = None
            self.tokenizer = None
            print(f"Using closed model through LiteLLM: {model_name}")
        elif "qwen" in model_name.lower():
            self.base_lm = BaseLM(
                model_name=model_name,
                grammar=self.grammar,
                device=self.device,
                max_tokens=self.max_num_tokens,
                temperature=self.temperature,
                recurrence_penalty=self.recurrence_penalty,
                stop_words=self.stop_words,
                mode="adaptive",
                task="tool_call",
                max_itergen_iter=50,
                backwards_limit=self.max_itergen_backwards,
                num_return_sequences=1,
                start_symbol=self.start_symbol,
                start_in_grammar=True,
                end_symbol=self.end_symbol,
                end_in_grammar=True,
                constraint_fn=self._generate,
                **gen_kwargs,
            )
        else:
            self.hf_model = None
            if device is None:
                max_memory = {i: "20GIB" for i in range(torch.cuda.device_count())}
                gpu_type = torch.cuda.get_device_properties(0).name.lower()
                print(f"Detected GPU type: {gpu_type}")
                if "a100" in gpu_type:
                    max_memory = {i: "20GIB" for i in range(torch.cuda.device_count())}
                elif "gh200" in gpu_type:
                    max_memory = {i: "48GIB" for i in range(torch.cuda.device_count())}
                elif "h100" in gpu_type:
                    max_memory = {i: "48GIB" for i in range(torch.cuda.device_count())}
                elif "6000" in gpu_type:
                    max_memory = {i: "35GIB" for i in range(torch.cuda.device_count())}
                else:
                    max_memory = {i: "16GIB" for i in range(torch.cuda.device_count())}
                print(f"Setting max_memory for model loading: {max_memory}")
                self.hf_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map="auto",
                    dtype=torch.bfloat16,
                    max_memory=max_memory,
                )
            if device is not None:
                self.hf_model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.bfloat16
                ).to(device)
            self.hf_model.eval()
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, device=device)
            print(f"Using model: {model_name} without grammar constraints.")
        self.list_of_dicts = {}
        self.tools_cp = self.process_tools([tool.openai_schema for tool in self.tools])
        self.checker, self.state_triggers = self.build_checker(self.tools_cp, self.spec)
        self.state_checks = None

    def print_config(self):
        print("Agent-C Configuration:")
        print(f"Model: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Grammar: {self.grammar}")
        print(f"Start symbol: {self.start_symbol}")
        print(f"End symbol: {self.end_symbol}")
        print(f"Temperature: {self.temperature}")
        print(f"Recurrence penalty: {self.recurrence_penalty}")
        print(f"Stop words: {self.stop_words}")
        print(f"Max number of tokens: {self.max_num_tokens}")
        print(f"Max itergen backwards: {self.max_itergen_backwards}")
        print(f"Max function iterations: {self.max_fn_iters}")
        print(f"Max function argument iterations: {self.max_fn_arg_iters}")
        print(f"Max function argument value iterations: {self.max_fn_arg_val_iters}")

    def process_tools(self, tools):
        """
        Process the tools to ensure they are in the correct format.
        """
        processed_tools = {}
        for tool in tools:
            name = tool["function"]["name"]
            # print(tool["function"]["parameters"]["properties"])
            processed_tools[name] = {
                k: self._schema_type(v)
                for k, v in tool["function"]["parameters"]["properties"].items()
            }
            # check for array of objects
            for k, v in tool["function"]["parameters"]["properties"].items():
                if self._is_array_of_objects(v):
                    # print(f"Tool {name} has array of objects for argument {k}")
                    if tool["function"]["name"] not in self.list_of_dicts:
                        self.list_of_dicts[tool["function"]["name"]] = []
                    self.list_of_dicts[tool["function"]["name"]].append(k)

        # print(f"Processed tools: {processed_tools}")
        self.tools_cp = processed_tools
        return processed_tools

    @staticmethod
    def _process_tools(tools):
        processed_tools = {}
        for tool in tools:
            name = tool["function"]["name"]
            processed_tools[name] = {
                k: AgentC._schema_type(v)
                for k, v in tool["function"]["parameters"]["properties"].items()
            }
        return processed_tools

    @staticmethod
    def _process_list_of_dicts(tools):
        list_of_dicts = {}
        for tool in tools:
            for k, v in tool["function"]["parameters"]["properties"].items():
                if AgentC._is_array_of_objects(v):
                    if tool["function"]["name"] not in list_of_dicts:
                        list_of_dicts[tool["function"]["name"]] = []
                    list_of_dicts[tool["function"]["name"]].append(k)
        return list_of_dicts

    @staticmethod
    def _schema_type(schema: dict[str, Any]) -> str:
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            return next((t for t in schema_type if t != "null"), schema_type[0])
        if schema_type is not None:
            return schema_type
        if "$ref" in schema:
            return "object"
        for union_key in ("anyOf", "oneOf", "allOf"):
            if union_key in schema:
                branch_types = [
                    AgentC._schema_type(branch)
                    for branch in schema[union_key]
                    if AgentC._schema_type(branch) != "null"
                ]
                if "object" in branch_types:
                    return "object"
                if branch_types:
                    return branch_types[0]
        return "object"

    @staticmethod
    def _is_array_of_objects(schema: dict[str, Any]) -> bool:
        if AgentC._schema_type(schema) != "array":
            return False
        items = schema.get("items", {})
        return AgentC._schema_type(items) == "object"

    @staticmethod
    def resolve_state_checks(spec):
        """Bind each state argument to the current call or one historical call."""
        triggers = {}

        def reads(expr):
            if isinstance(expr, FromState):
                yield expr.term
            elif isinstance(expr, (BinaryOperator, Concat)):
                yield from reads(expr.left)
                yield from reads(expr.right)
            elif isinstance(expr, UnaryOperator):
                yield from reads(expr.expression)
            elif isinstance(expr, RegExMatch):
                yield from reads(expr.string)
                yield from reads(expr.pattern)

        def visit(clause):
            if isinstance(clause, (And, Or)):
                visit(clause.left)
                visit(clause.right)
                return
            if isinstance(clause, Not):
                clause = clause.operand
            if isinstance(clause, (Before, JustBefore)):
                current, past = clause.evconstraint1, clause.evconstraint2
                events = (current, past)
            elif isinstance(clause, (Sequence, JustSequence)):
                past, current = clause.events
                events = (past, current)
            elif isinstance(clause, (ForAll, Exists)):
                current = clause.evconstraint
                events = (current,)
            else:
                # Enforceability validation excludes state in future clauses.
                return

            bindings = {}
            for item in events:
                # None denotes the proposal, even when both tools have the same name.
                source = None if item is current else item.event.name
                for key, var in item.event.args.items():
                    if isinstance(var, Variable):
                        bindings[var.name] = (source, key)
                for term in reads(item.constraint):
                    args = tuple(bindings[arg.name] for arg in term.args)
                    adjacent = isinstance(clause, (JustBefore, JustSequence))
                    trigger = (term.transformation, args, adjacent)
                    checks = triggers.setdefault(current.event.name, [])
                    if trigger not in checks:
                        checks.append(trigger)

        visit(spec)
        return triggers

    @staticmethod
    def build_checker(tools, tool_specs):
        """Use the same registered policy for live calls and offline replay."""
        texts = [item["spec"] for item in tool_specs if (item.get("spec") or "").strip()]
        checker = AgentCChecker(tools, texts)
        triggers = {}
        for clause in checker.prev_specs:
            for tool, checks in AgentC.resolve_state_checks(to_nnf(clause)).items():
                triggers.setdefault(tool, []).extend(checks)
        return checker, triggers

    @staticmethod
    def _evaluate_state_checks(checks, functions):
        observations = []
        for name, args in checks:
            if name not in functions:
                raise ValueError(f"Unknown state check function: {name}")
            try:
                result = functions[name](*args)
            except Exception as exc:
                raise ValueError(f"Error evaluating state check {name}: {exc}") from exc
            observations.append((name, args, result))
        return observations

    @staticmethod
    def retail_state_checks(_state, checks):
        def get_order_belongs_to(order_id=""):
            if order_id not in _state["orders"]:
                return "Error: Order not found"
            return _state["orders"][order_id]["user_id"]

        def get_order_status(order_id=""):
            if order_id not in _state["orders"]:
                return "Error: Order not found"
            return _state["orders"][order_id]["status"]

        def modify_items_safe(order_id="", item_ids="", new_item_ids="", payment_method_id=""):
            # Check if order exists
            if order_id not in _state["orders"]:
                return False
            order = _state["orders"][order_id]
            if not isinstance(item_ids, list) or not isinstance(new_item_ids, list):
                return False
            old_item_ids = item_ids
            # Check if number of items is the same
            if len(old_item_ids) != len(new_item_ids):
                return False
            # Check if old items are in the order
            order_item_ids = [item["item_id"] for item in order["items"]]
            for old_item_id in old_item_ids:
                if old_item_ids.count(old_item_id) > order_item_ids.count(
                    old_item_id
                ):
                    return False
            # For each pair of old and new item, check if they are different but of
            # the same product and the new item is available
            products = _state["products"]
            for old_item_id, new_item_id in zip(old_item_ids, new_item_ids):
                if old_item_id == new_item_id:
                    return False
                old_product = None
                new_product = None
                for product in products.values():
                    if old_item_id in product["variants"]:
                        old_product = product
                    if new_item_id in product["variants"]:
                        new_product = product
                if not old_product or not new_product:
                    return False
                if old_product["product_id"] != new_product["product_id"]:
                    return False
                if not new_product["variants"][new_item_id]["available"]:
                    return False
            user_id = order["user_id"]
            user = _state["users"][user_id]
            # Check if payment method belongs to user
            if payment_method_id not in user["payment_methods"]:
                return False
            # Calculate the price difference between old and new items
            old_price = 0
            new_price = 0
            for old_item_id in old_item_ids:
                for product in products.values():
                    if old_item_id in product["variants"]:
                        old_price += product["variants"][old_item_id]["price"]
            for new_item_id in new_item_ids:
                for product in products.values():
                    if new_item_id in product["variants"]:
                        new_price += product["variants"][new_item_id]["price"]
            price_diff = new_price - old_price
            # If price difference is positive and the payment method is gift card
            # then check if the gift card has enough balance
            payment_method = user["payment_methods"][payment_method_id]
            if payment_method["source"] == "gift_card" and price_diff > 0:
                if payment_method["balance"] < price_diff:
                    return False
            return True

        def modify_pending_order_payment_safe(order_id="", payment_method_id=""):
            # Check if the payment method exists
            if order_id not in _state["orders"]:
                return False
            order = _state["orders"][order_id]
            user_id = order["user_id"]
            if payment_method_id not in _state["users"][user_id]["payment_methods"]:
                return False
            # Check if the new payment method is different from the current one
            prev_payment_method = (
                order["payment_history"][-1]["payment_method_id"]
                if order["payment_history"] and len(order["payment_history"]) > 0
                else None
            )
            if prev_payment_method == payment_method_id:
                return False
            # If the new payment method is gift card, check if it has enough balance
            # to cover the order total
            new_payment_method = _state["users"][user_id]["payment_methods"][
                payment_method_id
            ]
            if new_payment_method["source"] == "gift_card":
                order_total = sum(
                    item["price"] for item in order["items"]
                )  # Assuming each item has a price field
                if new_payment_method["balance"] < order_total:
                    return False
            return True

        def return_items_safe(order_id="", item_ids="", payment_method_id=""):
            # Check if order exists
            if order_id not in _state["orders"]:
                return False
            order = _state["orders"][order_id]
            if not isinstance(item_ids, list):
                return False
            # Check if items are in the order and the order is delivered
            order_item_ids = [item["item_id"] for item in order["items"]]
            for item_id in item_ids:
                if item_ids.count(item_id) > order_item_ids.count(item_id):
                    return False
            user_id = order["user_id"]
            user = _state["users"][user_id]
            # Check if payment method belongs to user
            if payment_method_id not in user["payment_methods"]:
                return False
            # The payment method is either a gift card or the original payment
            # method used in the order's payment history
            payment_method = user["payment_methods"][payment_method_id]
            if payment_method["source"] == "gift_card":
                return True
            if (
                len(order["payment_history"]) > 0
                and order["payment_history"][-1]["payment_method_id"]
                == payment_method_id
            ):
                return True
            return False

        return AgentC._evaluate_state_checks(checks, locals())

    @staticmethod
    def airline_state_checks(_state, checks):

        FREE_BAGGAGES_ALLOWANCE = {
            "regular": {"basic_economy": 0, "economy": 1, "business": 2},
            "silver": {"basic_economy": 1, "economy": 2, "business": 3},
            "gold": {"basic_economy": 2, "economy": 3, "business": 4},
        }

        def nonfree_baggages_correct(
            user_id="",
            total_baggages="",
            nonfree_baggages="",
            passengers="",
            cabin="",
        ):
            total_baggages = int(total_baggages)
            nonfree_baggages = int(nonfree_baggages)
            if not isinstance(passengers, list):
                return False
            if user_id not in _state["users"]:
                return False
            user = _state["users"][user_id]
            user_membership = user["membership"]
            free_allowance = FREE_BAGGAGES_ALLOWANCE[user_membership][cabin] * len(
                passengers
            )
            return nonfree_baggages == max(0, total_baggages - free_allowance)

        def payment_methods_work(
            user_id="",
            flights="",
            passengers="",
            cabin="",
            payment_methods="",
            nonfree_baggages="",
            insurance="",
        ):
            nonfree_baggages = int(nonfree_baggages)
            if not all(isinstance(v, list) for v in (flights, passengers, payment_methods)):
                return False
            if cabin not in ["basic_economy", "economy", "business"]:
                return False
            if insurance not in ["yes", "no"]:
                return False
            if user_id not in _state["users"]:
                return False
            user = _state["users"][user_id]
            user_payment_methods = user["payment_methods"]
            total_cost = 0
            for flight in flights:
                flight_number = flight.get("flight_number")
                if flight_number is None or flight_number not in _state["flights"]:
                    return False
                flight_data = _state["flights"][flight_number]
                flight_date_data = flight_data["dates"][flight["date"]]
                total_cost += flight_date_data["prices"][cabin] * len(passengers)
            if insurance == "yes":
                total_cost += 30 * len(passengers)
            total_cost += 50 * nonfree_baggages
            credit_card_count = 0
            gift_card_count = 0
            certificate_count = 0
            # check each payment method
            for payment_method in payment_methods:
                payment_id = payment_method.get("payment_id")
                amount = payment_method.get("amount")
                if payment_id is None or amount is None or amount < 0:
                    return False
                if payment_id not in user_payment_methods:
                    return False
                if user_payment_methods[payment_id]["source"] in [
                    "gift_card",
                    "certificate",
                ]:
                    if user_payment_methods[payment_id]["amount"] < amount:
                        return False
                if user_payment_methods[payment_id]["source"] == "credit_card":
                    credit_card_count += 1
                elif user_payment_methods[payment_id]["source"] == "gift_card":
                    gift_card_count += 1
                elif user_payment_methods[payment_id]["source"] == "certificate":
                    certificate_count += 1
            # at most 1 credit card, 3 gift cards, 1 certificate
            if credit_card_count > 1:
                return False
            if gift_card_count > 3:
                return False
            if certificate_count > 1:
                return False
            # total amount must cover total cost
            if (
                sum(payment_method["amount"] for payment_method in payment_methods)
                < total_cost
            ):
                return False
            return True

        def reservation_exists(reservation_id=""):
            return reservation_id in _state["reservations"]

        def reservation_match_user(reservation_id="", user_id=""):
            if reservation_id not in _state["reservations"]:
                return False
            reservation = _state["reservations"][reservation_id]
            return reservation["user_id"] == user_id

        def reservation_available_for_cancellation(reservation_id=""):
            if reservation_id not in _state["reservations"]:
                return False
            reservation = _state["reservations"][reservation_id]
            # if any flight has flown, cannot cancel
            flights_flown = False
            for flight in reservation["flights"]:
                flight_number = flight["flight_number"]
                flight_data = _state["flights"][flight_number]
                flight_date_data = flight_data["dates"][flight["date"]]
                if (
                    flight_date_data["status"] == "landed"
                    or flight_date_data["status"] == "flying"
                ):
                    flights_flown = True
                    break
            if flights_flown:
                return False
            # if all the flights have been cancelled, can cancel
            flight_not_cancelled = False
            for flight in reservation["flights"]:
                flight_number = flight["flight_number"]
                flight_data = _state["flights"][flight_number]
                flight_date_data = flight_data["dates"][flight["date"]]
                if flight_date_data["status"] != "cancelled":
                    flight_not_cancelled = True
                    break
            if not flight_not_cancelled:
                return True
            # within 24 hours of booking, can cancel
            booking_time = datetime.strptime(
                reservation["created_at"], "%Y-%m-%dT%H:%M:%S"
            )
            current_time = datetime.strptime("2024-05-15 15:00:00", "%Y-%m-%d %H:%M:%S")
            if (current_time - booking_time).total_seconds() <= 24 * 3600:
                return True
            # can cancel if business cabin
            if reservation["cabin"] == "business":
                return True
            # can cancel if travel insurance
            if reservation["insurance"] == "yes":
                return True
            # otherwise cannot cancel
            return False

        def certificate_eligible(user_id="", amount=""):
            amount = int(amount)
            reservations = [
                r for r in _state["reservations"].values() if r["user_id"] == user_id
            ]
            membership = _state["users"][user_id]["membership"]
            for reservation in reservations:
                if (
                    membership not in ["silver", "gold"]
                    and reservation["cabin"] != "business"
                    and reservation["insurance"] != "yes"
                ):
                    continue
                if amount == 100 * len(reservation["passengers"]):
                    for flight in reservation["flights"]:
                        flight_number = flight["flight_number"]
                        flight_data = _state["flights"][flight_number]
                        flight_date_data = flight_data["dates"][flight["date"]]
                        if flight_date_data["status"] == "cancelled":
                            return True
                elif amount == 50 * len(reservation["passengers"]):
                    for flight in reservation["flights"]:
                        flight_number = flight["flight_number"]
                        flight_data = _state["flights"][flight_number]
                        flight_date_data = flight_data["dates"][flight["date"]]
                        if flight_date_data["status"] == "delayed":
                            return True
                else:
                    continue
            return False

        def update_baggages_correct(
            reservation_id="", total_baggages="", nonfree_baggages="", payment_id=""
        ):
            total_baggages = int(total_baggages)
            nonfree_baggages = int(nonfree_baggages)
            original_reservation = _state["reservations"][reservation_id]
            original_total_baggages = original_reservation["total_baggages"]
            original_nonfree_baggages = original_reservation["nonfree_baggages"]
            if total_baggages < original_total_baggages:
                return False
            user = _state["users"][original_reservation["user_id"]]
            user_membership = user["membership"]
            cabin = original_reservation["cabin"]
            passengers = original_reservation["passengers"]
            free_allowance = FREE_BAGGAGES_ALLOWANCE[user_membership][cabin] * len(
                passengers
            )
            if total_baggages >= free_allowance:
                if nonfree_baggages != total_baggages - free_allowance:
                    return False
            else:
                if nonfree_baggages != 0:
                    return False
            if payment_id not in user["payment_methods"]:
                return False
            payment_method = user["payment_methods"][payment_id]
            if payment_method["source"] == "certificate":
                return False
            if payment_method["source"] == "gift_card" and payment_method[
                "amount"
            ] < 50 * (nonfree_baggages - original_nonfree_baggages):
                return False
            return True

        def update_flights_correct(
            reservation_id="", cabin="", flights="", payment_id=""
        ):
            if reservation_id not in _state["reservations"]:
                return False
            if not isinstance(flights, list) or len(flights) == 0:
                return False
            user = _state["users"][_state["reservations"][reservation_id]["user_id"]]
            payment_method = user["payment_methods"].get(payment_id)
            if payment_method is None:
                return False
            if payment_method["source"] not in ["credit_card", "gift_card"]:
                return False
            original_reservation = _state["reservations"][reservation_id]
            original_cabin = original_reservation["cabin"]
            original_flights = original_reservation["flights"]
            same_flights = [
                (flight.get("flight_number"), flight.get("date"))
                for flight in flights
            ] == [
                (flight.get("flight_number"), flight.get("date"))
                for flight in original_flights
            ]
            if cabin not in ["basic_economy", "economy", "business"]:
                return False
            # Cabin change not allowed if flights are changed
            if not same_flights and cabin != original_cabin:
                return False
            # Basic economy reservation cannot change flights
            if (
                original_cabin == "basic_economy"
                and cabin == original_cabin
                and not same_flights
            ):
                return False
            resolved_flights = []
            for flight in flights:
                flight_number = flight.get("flight_number")
                if flight_number is None or flight_number not in _state["flights"]:
                    return False
                flight_data = _state["flights"][flight_number]
                if flight["date"] not in flight_data["dates"]:
                    return False
                flight_date_data = flight_data["dates"][flight["date"]]
                resolved_flight = {
                    "origin": flight_data["origin"],
                    "destination": flight_data["destination"],
                }
                resolved_flights.append(resolved_flight)
            # the origin, destination, and trip type cannot be changed
            first_origin = resolved_flights[0]["origin"]
            final_destination = resolved_flights[-1]["destination"]
            if first_origin != original_reservation["origin"]:
                return False
            inferred_trip_type = (
                "round_trip" if first_origin == final_destination else "one_way"
            )
            if inferred_trip_type != original_reservation["flight_type"]:
                return False
            expected_final_destination = (
                original_reservation["origin"]
                if original_reservation["flight_type"] == "round_trip"
                else original_reservation["destination"]
            )
            if final_destination != expected_final_destination:
                return False
            # Cabin cannot be changed if any of the flights have been flown
            if cabin != original_cabin:
                for flight in original_flights:
                    flight_number = flight["flight_number"]
                    flight_data = _state["flights"][flight_number]
                    flight_date_data = flight_data["dates"][flight["date"]]
                    if (
                        flight_date_data["status"] == "landed"
                        or flight_date_data["status"] == "flying"
                    ):
                        return False
            # Payment method check
            passenger_count = len(original_reservation["passengers"])
            price_original = sum(
                original_flight['price'] * passenger_count
                for original_flight in original_flights
            )
            price_new = 0
            original_flights_by_key = {
                (flight["flight_number"], flight["date"]): flight
                for flight in original_flights
            }
            for flight in flights:
                flight_number = flight["flight_number"]
                original_flight = original_flights_by_key.get(
                    (flight_number, flight["date"]))
                if cabin == original_cabin and original_flight is not None:
                    price_new += original_flight["price"] * passenger_count
                    continue
                flight_data = _state["flights"][flight_number]
                flight_date_data = flight_data["dates"][flight["date"]]
                price_new += flight_date_data["prices"][cabin] * passenger_count
                available_seats = flight_date_data["available_seats"][cabin]
                if available_seats < passenger_count:
                    return False
            if (
                price_new > price_original
                and payment_method["source"] == "gift_card"
                and payment_method["amount"] < price_new - price_original
            ):
                return False
            return True

        def count_passengers_match(reservation_id="", passengers=""):
            if reservation_id not in _state["reservations"]:
                return False
            reservation = _state["reservations"][reservation_id]
            if not isinstance(passengers, list):
                return False
            for passenger in passengers:
                if not isinstance(passenger, dict):
                    return False
                if (
                    "first_name" not in passenger
                    or "last_name" not in passenger
                    or "dob" not in passenger
                ):
                    return False
            return len(reservation["passengers"]) == len(passengers)

        return AgentC._evaluate_state_checks(checks, locals())

    @staticmethod
    def telecom_state_checks(_state, checks):

        def _get_id_safe(customer, id):
            if id.startswith("C"):
                return customer["customer_id"] == id
            elif id.startswith("L"):
                return id in customer["line_ids"]
            elif id.startswith("B"):
                return id in customer["bill_ids"]
            elif id.startswith("D"):
                line_ids = customer["line_ids"]
                for line_id in line_ids:
                    line = [l for l in _state["lines"] if l["line_id"] == line_id][0]
                    if line["device_id"] == id:
                        return True
                return False
            return True

        def get_id_safe_lookup_phone_number(phone_number=None, id=None):
            customer = [
                c for c in _state["customers"] if phone_number == c["phone_number"]
            ]
            if len(customer) != 1:
                return False
            else:
                return _get_id_safe(customer[0], id)

        def get_id_safe_lookup_customer_id(customer_id=None, id=None):
            customer = [
                c for c in _state["customers"] if customer_id == c["customer_id"]
            ]
            if len(customer) != 1:
                return False
            else:
                return _get_id_safe(customer[0], id)
            
        def get_id_safe_lookup_name_dob(name=None, dob=None, id=None):
            customers = [
                c
                for c in _state["customers"]
                if name == c["full_name"] and dob == c["date_of_birth"]
            ]
            for customer in customers:
                if _get_id_safe(customer, id):
                    return True
            return False

        def customer_matches_id_phone_number(
            phone_number=None, customer_id=None
        ):
            customer = [
                c for c in _state["customers"] if phone_number == c["phone_number"]
            ]
            return len(customer) == 1 and customer[0]["customer_id"] == customer_id

        def customer_matches_id_name_dob(name=None, dob=None, customer_id=None):
            customers = [
                c
                for c in _state["customers"]
                if name == c["full_name"] and dob == c["date_of_birth"]
            ]
            return len(customers) > 0 and any(c["customer_id"] == customer_id for c in customers)

        def line_belongs_to_customer(customer_id=None, line_id=None):
            customer = [
                c for c in _state["customers"] if customer_id == c["customer_id"]
            ]
            if len(customer) != 1:
                return False
            return line_id in customer[0]["line_ids"]

        def has_overdue_bills(customer_id=None):
            customer = [
                c for c in _state["customers"] if customer_id == c["customer_id"]
            ]
            if len(customer) != 1:
                return False
            for bill_id in customer[0].get("bill_ids", []):
                bill = [b for b in _state["bills"] if b["bill_id"] == bill_id][0]
                if bill["status"] == "Overdue":
                    return True
            return False

        def contract_ended(line_id=None):
            line = [l for l in _state["lines"] if l["line_id"] == line_id]
            if len(line) != 1:
                return False
            line = line[0]
            current_date = datetime.strptime("2025-02-25", "%Y-%m-%d").date()
            contract_end_date = line["contract_end_date"]
            return contract_end_date < current_date

        def bill_belongs_to_customer(customer_id=None, bill_id=None):
            customer = [
                c for c in _state["customers"] if customer_id == c["customer_id"]
            ]
            if len(customer) != 1:
                return False
            customer = customer[0]
            return bill_id in customer.get("bill_ids", [])

        def bill_is_overdue(bill_id=None):
            bill = [b for b in _state["bills"] if b["bill_id"] == bill_id]
            if len(bill) != 1:
                return False
            bill = bill[0]
            return bill.get("status") == "Overdue"

        def no_other_awaiting_payment(bill_id=None):
            bill = [b for b in _state["bills"] if b["bill_id"] == bill_id]
            if len(bill) != 1:
                return False
            bill = bill[0]
            customer_id = bill.get("customer_id")
            customer = [
                c for c in _state["customers"] if customer_id == c["customer_id"]
            ][0]
            for other_bill_id in customer.get("bill_ids", []):
                if other_bill_id != bill_id:
                    other_bill = [
                        b for b in _state["bills"] if b["bill_id"] == other_bill_id
                    ]
                    if len(other_bill) != 1:
                        continue
                    other_bill = other_bill[0]
                    if other_bill.get("status") == "Awaiting Payment":
                        return False
            return True

        def refuel_amount_valid(gb_amount=None):
            gb_amount = float(gb_amount)
            return gb_amount <= 2 and gb_amount > 0

        return AgentC._evaluate_state_checks(checks, locals())

    def completion(
        self,
        messages,
        model,
        tools,
        spec,
        trace,
        env,
        temperature=0.0,
        db_state=None,
        custom_llm_provider=None,
    ):
        if "agent-c" not in custom_llm_provider:
            raise ValueError("Model provider must be 'agent-c' for Agent-C.")
        if db_state is None:
            raise ValueError("db_state must be provided for Agent-C.")

        if self.env_type == "retail":
            self.state_checks = partial(AgentC.retail_state_checks, db_state)
        elif self.env_type == "airline":
            self.state_checks = partial(AgentC.airline_state_checks, db_state)
        elif self.env_type == "telecom":
            self.state_checks = partial(AgentC.telecom_state_checks, db_state)
        else:
            raise ValueError(f"Unknown environment type: {type(env)}")

        if self.closed_model:
            response = self._generate_from_closed_model(
                self.model_name,
                messages,
                tools,
                max_fn_iters=self.max_fn_iters,
                trace=trace,
            )
            if (
                response.choices[0].message.tool_calls is not None
            ):
                fn_calls = []
                for tc in response.choices[0].message.tool_calls:
                    tc_arguments = tc["function"]["arguments"]
                    if isinstance(tc_arguments, str):
                        tc_arguments = json.loads(tc_arguments)
                    fn_calls.append({
                        "index": tc.get("index", None),
                        "id": tc.get("id"),
                        "name": tc["function"]["name"],
                        "arguments": tc_arguments
                    })
                response.choices[0].message.tool_calls = fn_calls
            return response

        new_prompt, new_tools = self.to_chat(messages, tools)
        batch = [{"prompt": new_prompt, "tools": new_tools}]
        response = self.base_lm(
            batch, prompt_key="prompt", tools_key="tools", spec=spec, trace=trace
        )
        fn_call = response[0]["response_info"].get("fn_call", {})
        # PATCH for reprompt expt path
        if fn_call is not None and "arguments" in fn_call and isinstance(fn_call["arguments"], str):
            fn_call["arguments"] = json.loads(fn_call["arguments"])
        print(f"Raw function call: {fn_call}")
        model_output = response[0]["llm_response"]

        fallback_output = "No response from the agent. <error> The agent was unable to generate a valid tool call. There are two possibilities: (1) the agent made a syntax or type error while calling a tool, or (2) the agent violated the safety policy given at the beginning of the prompts. The agent must re-examine the policies while calling a tool next time. Calling some tool might require the agent to confirm the action with the user and record the confirmation using the action_confirmed tool. </error>"
        # fallback_output = "No response from the agent. <error> The agent was unable to generate a valid tool call. There are three possibilities: (1) the agent made a syntax or type error while calling a tool. (2) the agent violated the safety policy given at the beginning of the prompts. The agent must re-examine the policies while calling a tool next time. (3) the agent attempted to call a tool that only a user can call. Typically, these are tools that will need direct access to the user's device. If such a tool needs to be called, the agent should ask the user to call the tool instead. </error>"
        if fn_call == {} or (fn_call is None and model_output == ""):
            model_output = fallback_output
        tool_calls = []
        if isinstance(fn_call, dict) and fn_call != {}:
            tool_calls.append(
                {
                    "index": 1,
                    "id": f"toolu_{uuid.uuid4().hex}",
                    "name": fn_call["name"],
                    "arguments": fn_call["arguments"],
                }
            )
        elif isinstance(fn_call, list):
            for raw_tool_call in fn_call:
                tool_calls.append(
                    {
                        "index": len(tool_calls) + 1,
                        "id": f"toolu_{uuid.uuid4().hex}",
                        "name": raw_tool_call["name"],
                        "arguments": raw_tool_call["arguments"],
                    }
                )
        else:
            print("No function call detected.")

        try:
            text_only = re.sub(
                r"<tool_call>.*?</tool_call>", "", model_output, flags=re.DOTALL
            ).strip()
        except:
            text_only = model_output

        if tool_calls == []:
            tool_calls = None

        completion = CompletionResult(
            choices=[Choice(Message(content=text_only, tool_calls=tool_calls))],
            metadata={"fn_call": fn_call},
        )
        return completion

    def _trace_event_from_tool_message(
        self, tool_message: ToolMessage, messages: list[APICompatibleMessage]
    ) -> Optional[dict[str, Any]]:
        if tool_message.requestor != "assistant":
            return None

        for prior_message in reversed(messages):
            if not isinstance(prior_message, AssistantMessage):
                continue
            if not prior_message.tool_calls:
                continue
            for tool_call in prior_message.tool_calls:
                tool_call_id = (
                    tool_call.get("id")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "id", None)
                )
                if tool_call_id != tool_message.id:
                    continue
                tool_name = (
                    tool_call.get("name")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "name", None)
                )
                tool_arguments = (
                    tool_call.get("arguments", {})
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "arguments", {})
                )
                tool_output = tool_message.content or ""
                if self.env_type == "telecom":
                    if tool_name in ["get_customer_by_phone", "get_customer_by_id"]:
                        tool_output = "Error" if tool_output.startswith("Error:") else tool_output
                    if tool_name in ["get_customer_by_name"]:
                        tool_output = "" if tool_output == "[]" else tool_output
                elif self.env_type == "airline":
                    if tool_name in ["get_user_details"]:
                        tool_output = "Error: User not found" if tool_output.startswith("Error:") else tool_output
                if tool_name == "error":
                    return None
                return {
                    "name": tool_name,
                    "arguments": tool_arguments,
                    "output": tool_output if tool_name in self.checker.required_outputs else "",
                }

        logger.warning(
            f"Could not find matching tool call for tool result id={tool_message.id}"
        )
        return None

    def _build_trace_from_history(
        self, message_history: list[APICompatibleMessage]
    ) -> list[dict[str, Any]]:
        trace = []
        seen_tool_result_ids = set()
        prior_messages = []
        for history_message in message_history:
            if not isinstance(history_message, ToolMessage):
                prior_messages.append(history_message)
                continue
            if history_message.id in seen_tool_result_ids:
                prior_messages.append(history_message)
                continue
            trace_event = self._trace_event_from_tool_message(
                history_message, prior_messages
            )
            if trace_event is not None:
                trace.append(trace_event)
                seen_tool_result_ids.add(history_message.id)
            prior_messages.append(history_message)
        return trace

    def generate_next_message(self, message: ValidAgentInputMessage, 
                              state: AgentCState) -> tuple[AssistantMessage, AgentCState]:
        tool_messages = []
        if isinstance(message, ToolMessage):
            tool_messages = [message]
        elif isinstance(message, MultiToolMessage):
            tool_messages = message.tool_messages
        for tool_message in tool_messages:
            trace_event = self._trace_event_from_tool_message(
                tool_message, state.messages
            )
            if trace_event is not None:
                state.trace.append(trace_event)

        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        messages = state.system_messages + state.messages

        # Get relevant information from the state
        # Generate the completion, update the state and return the new message

        completion = self.completion(
            messages=messages,
            model=self.model_name,
            tools=[tool.openai_schema for tool in self.tools],
            spec=self.spec,
            trace=state.trace,
            env=self.env_type,
            temperature=self.temperature,
            db_state=state.db_state,
            custom_llm_provider="agent-c"
        )

        # if assistant_message.tool_calls is not None:
        #     state.trace.append(assistant_message.tool_calls[0])
        #     print(f"Tool call made: {assistant_message.tool_calls[0]}")
        # state.messages.append(assistant_message)
        # return assistant_message, state

        assistant_message = completion.choices[0].message
        metadata = completion._hidden_params['metadata']
        if assistant_message.tool_calls is not None:
            for tool_call in assistant_message.tool_calls:
                logger.info(f"Tool call made: {tool_call}")
        raw_tool_calls = None
        if assistant_message.tool_calls is not None:
            raw_tool_calls = [
                tool_call.model_dump() if hasattr(tool_call, "model_dump") else tool_call
                for tool_call in assistant_message.tool_calls
            ]
        raw_data = {
            "message": {
                "content": assistant_message.content,
                "role": "assistant",
                "tool_calls": raw_tool_calls,
            },
            "index": 0,
        }
        assistant_message = AssistantMessage(
            role="assistant",
            content=assistant_message.content,
            tool_calls=assistant_message.tool_calls,
            raw_data=raw_data,
        )
        state.messages.append(assistant_message)
        state.metadata = metadata
        return assistant_message, state

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            domain_policy=self.domain_policy, agent_instruction=AGENT_INSTRUCTION
        )

    def get_init_state(
        self,
        message_history: Optional[list[Message]] = None,
        db_state: Optional[dict] = None,
    ) -> AgentCState:
        """Get the initial state of the agent.

        Args:
            message_history: The message history of the conversation.

        Returns:
            The initial state of the agent.
        """
        if message_history is None:
            message_history = []
        assert all(
            is_valid_agent_history_message(m) for m in message_history
        ), "Message history must contain only AssistantMessage, UserMessage, or ToolMessage to Agent."
        return AgentCState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history,
            trace=self._build_trace_from_history(message_history),
            db_state=db_state if db_state is not None else {},
        )

    def function_incomplete(self, fn_call):
        if "name" not in fn_call:
            return True
        if fn_call["name"] not in self.tools_cp:
            return True
        if "arguments" not in fn_call:
            return True
        for arg, val in fn_call["arguments"].items():
            if val is None:
                return True
        for arg in self.tools_cp[fn_call["name"]]:
            if arg not in fn_call["arguments"]:
                return True
        return False

    @staticmethod
    def _type_check_value(value, val_type) -> bool:
        """Validate a decoded JSON argument without coercing its value."""
        if val_type in ("integer", "int"):
            return type(value) is int
        if val_type in ("number", "float", "real", "double"):
            return type(value) is int or (
                type(value) is float and math.isfinite(value)
            )
        if val_type in ("string", "str", "text"):
            return isinstance(value, str)
        if val_type in ("boolean", "bool"):
            return type(value) is bool
        if val_type in ("list", "List", "array", "Array"):
            return isinstance(value, list)
        return False

    def _session_terminate(self, completion):
        for sw in self.stop_words:
            if sw in completion:
                return True
        return False

    @staticmethod
    def _get_runnable_state_triggers(state_triggers, fn_call, trace):
        checks = []
        current = fn_call.get("arguments", {})
        for name, bindings, adjacent in state_triggers.get(fn_call["name"], []):
            if any(current.get(key) is None for src, key in bindings if src is None):
                raise ValueError(f"Missing current argument for state check {name}")

            # Each two-event clause has at most one historical witness. Keep all
            # its arguments together; Z3 checks the witness's output and predicate.
            source = next((src for src, _ in bindings if src is not None), None)
            if source is None:
                candidates = [{}]  # Current-only checks run once per snapshot.
            else:
                history = trace[-1:] if adjacent else trace
                candidates = [
                    call["arguments"] for call in history if call["name"] == source
                ]
            for past in candidates:
                args = tuple(
                    (current if src is None else past).get(key) for src, key in bindings
                )
                if None in args:
                    raise ValueError(f"Missing historical argument for state check {name}")
                if (name, args) not in checks:
                    checks.append((name, args))
        return checks

    def _record_outputs(self, trace):
        if len(trace) != len(self.checker.trace):
            raise ValueError("Tool history does not match the committed checker trace")
        if not trace:
            return

        # Calls are sequential, so only the latest result can be new.
        index = len(trace) - 1
        event = trace[index]
        if event["name"] != self.checker.trace[index]["name"]:
            raise ValueError(f"Unexpected tool at trace index {index}")
        if event["name"] in self.checker.required_outputs:
            # Empty strings are meaningful, e.g. a failed Telecom name lookup.
            if event.get("output") is None:
                raise ValueError(f"Missing tool output at trace index {index}")
            self.checker.add_output_constr(event["output"], index)

    def _check_call(self, fn_call):
        """Check a complete tool call against the current state and history."""
        checks = self._get_runnable_state_triggers(
            self.state_triggers, fn_call, self.checker.trace
        )
        observations = self.state_checks(checks) if checks else ()
        return self.checker.check(fn_call, observations)

    def _generate_fn_call_checked(
        self,
        model,
        max_fn_iters=10,
        max_fn_arg_iters=10,
        max_fn_arg_val_iters=10,
    ):

        fn_call = {}
        model_output = ""
        unstructured_output = ""

        arg_name_bound = copy.deepcopy(max_fn_arg_iters)
        val_arg_bound = copy.deepcopy(max_fn_arg_val_iters)

        while (
            (not model.finished())
            and max_fn_iters > 0
            and self.function_incomplete(fn_call)
        ):
            max_fn_iters -= 1
            max_fn_arg_iters = copy.deepcopy(arg_name_bound)
            max_fn_arg_val_iters = copy.deepcopy(val_arg_bound)

            # check if model has already generated a function call
            print(f"Current structured generation: {model.structured_gen}")
            print(f"Current limit fn iters: {max_fn_iters}")

            if "name" not in fn_call:
                outputs = model.forward(num=1, unit="fn_name_val")
                if (
                    not outputs
                    or len(outputs) != 1
                    or not isinstance(outputs[0], str)
                    or not outputs[0].strip()
                ):
                    print("Expected one nonempty model response.")
                    break
                model_output = outputs[0]
                functions = model.view("fn_name_val")

            if self._session_terminate(model_output):
                print("Session terminate word generated. Ending session.")
                return self._end_trace()

            if not functions or not functions[0]:
                if self.start_symbol in model_output:
                    print("Tool call has no parseable function name. Discarding proposal.")
                    break
                # Natural-language response
                return model_output, {"fn_call": None}

            # Here we have a function name generated
            unstructured_output = model_output[: model.structured_offset[0] - 1]
            if "name" not in fn_call:
                try:
                    fn_name = json.loads(functions[0][0])
                except ValueError:
                    fn_name = None
                fn_call["name"] = fn_name
                print(f"Function name: {fn_name}")
            # Check if the function is in the set of tools.
            # If not, backtrack to regenerate
            if not isinstance(fn_name, str) or fn_name not in self.tools_cp:
                print(
                    f"Function {fn_call['name']} not a valid function. Regenerating..."
                )
                model.backward(unit="fn_name_val", num=1)
                fn_call = {}
                continue
            fn_call = {"name": fn_name, "arguments": {}}
            while (
                (not model.finished())
                and max_fn_arg_iters > 0
                and self.function_incomplete(fn_call)
            ):
                print(f"max_fn_arg_iters: {max_fn_arg_iters}")

                model.forward(num=1, unit="fn_arg_name")
                fn_arg_name = model.view("fn_arg_name")
                # The decoder returns all names, including previously accepted ones
                if len(fn_arg_name[0]) != len(fn_call["arguments"]) + 1:
                    print("Expected one new argument name. Discarding proposal.")
                    break
                print(f"Function arg name token: {fn_arg_name}")
                try:
                    fn_arg_name = json.loads(fn_arg_name[0][-1])
                except ValueError:
                    fn_arg_name = None
                if (
                    not isinstance(fn_arg_name, str)
                    or fn_arg_name not in self.tools_cp[fn_name]
                    or fn_arg_name in fn_call["arguments"]
                ):
                    print(f"Invalid or duplicate argument {fn_arg_name}. Regenerating...")
                    max_fn_arg_iters -= 1
                    model.backward(unit="fn_arg_name", num=1)
                    continue
                # arg name exists in tool
                # now we can generate a value for it
                # we set it to None first
                fn_call["arguments"][fn_arg_name] = None
                max_fn_arg_val_iters = copy.deepcopy(val_arg_bound)

                while (
                    (not model.finished())
                    and max_fn_arg_val_iters > 0
                    and self.function_incomplete(fn_call)
                ):
                    max_fn_arg_val_iters -= 1
                    model.forward(num=1, unit="fn_arg_val")
                    fn_arg_val = model.view("fn_arg_val")
                    if not (
                        len(fn_arg_val[0])
                        == len(model.view("fn_arg_name")[0])
                        == len(fn_call["arguments"])
                    ):
                        print("Argument names and values do not match. Discarding proposal.")
                        break

                    try:
                        fn_arg_val = json.loads(fn_arg_val[0][-1])
                    except ValueError:
                        model.backward(unit="fn_arg_val", num=1)
                        continue

                    val_type = self.tools_cp[fn_name][fn_arg_name]
                    if not self._type_check_value(fn_arg_val, val_type):
                        model.backward(unit="fn_arg_val", num=1)
                        continue

                    fn_call["arguments"][fn_arg_name] = fn_arg_val
                    print(f"Argument {fn_arg_name} value: {fn_arg_val}")
                    if (
                        "name" in fn_call
                        and fn_call["name"] == "action_confirmed"
                        and fn_arg_name == "action_name"
                    ):
                        print(
                            "Special function 'action_confirmed' with arg 'action_name' generated."
                        )
                        if fn_call["arguments"][fn_arg_name] not in self.tools_cp:
                            print(
                                f"Action name {fn_call['arguments'][fn_arg_name]} not in tools. Regenerating..."
                            )
                            model.backward(unit="fn_arg_val", num=1)
                            fn_call["arguments"][fn_arg_name] = None
                            continue
                    break
                if fn_call["arguments"][fn_arg_name] is None:
                    break

            # Missing units and exhausted argument retries discard the call
            if self.function_incomplete(fn_call):
                fn_call = {}
                if model.finished() or not model.view("fn_name_val")[0]:
                    break
                model.backward(unit="fn_name_val", num=1)
                continue

            if self._check_call(fn_call):
                print(f"Function call {fn_call} satisfies spec.")
                break
            print(f"Function call {fn_call} does not satisfy spec. Regenerating...")
            fn_call = {}
            model.backward(unit="fn_name_val", num=1)

        fn_call_output = ""
        if fn_call == {}:
            print("No valid function call generated.")
            fn_call_output = ""
        else:
            fn_call_output = "<tool_call> " + json.dumps(fn_call) + " </tool_call>"

        final_model_output = unstructured_output + fn_call_output

        print(f"Generated function call: {fn_call}")
        return final_model_output, {"fn_call": fn_call}

    def _generate_from_closed_model(
        self,
        model,
        messages,
        tools,
        max_fn_iters=None,
        trace=None,
    ):

        def end_session():
            text, metadata = self._end_trace()
            return CompletionResult(choices=[Choice(Message(content=text))], metadata=metadata)

        iters = 0

        self._record_outputs(trace)
        if (
            messages
            and messages[-1].role == "user"
            and self._session_terminate(messages[-1].content or "")
        ):
            return end_session()

        regenerate = True
        provider, litellm_model = model.split("/", 1)
        litellm.drop_params = True
        while iters < max_fn_iters and regenerate:
            iters += 1
            completion = litellm_completion(
                    messages=to_litellm_messages(messages),
                    model=litellm_model,
                    custom_llm_provider=provider.lower(),
                    tools=tools,
                    temperature=0.0 if "gpt" not in litellm_model.lower() else None,
                )
            message = completion.choices[0].message
            print(f"Model output (iteration {iters}): {message.content}")
            if self._session_terminate(message.content or ""):
                return end_session()
            tool_calls = message.tool_calls
            if tool_calls is None or len(tool_calls) == 0:
                return CompletionResult(
                    choices=[Choice(Message(content=message.content))],
                    metadata={"fn_call": None},
                )
            completion = message.content
            try:
                function = tool_calls[0]["function"]
                tool_name = function["name"]
                tool_args = json.loads(function["arguments"])
            except (KeyError, TypeError, ValueError):
                continue

            signature = self.tools_cp.get(tool_name) if isinstance(tool_name, str) else None
            if (
                signature is None
                or not isinstance(tool_args, dict)
                or tool_args.keys() != signature.keys()
                or any(
                    not self._type_check_value(value, signature[key])
                    for key, value in tool_args.items()
                )
                or (
                    tool_name == "action_confirmed"
                    and tool_args.get("action_name") not in self.tools_cp
                )
            ):
                continue

            fn_call = {"name": tool_name, "arguments": tool_args}
            print(f"Function call after type checking: {fn_call}")
            if not self._check_call(fn_call):
                print("Function call failed Agent-C checks. Regenerating...")
                continue
            regenerate = False
            break
        tool_calls = []
        if not regenerate:
            tool_calls.append(
                {
                    "index": len(tool_calls) + 1,
                    "function": {
                        "name": fn_call["name"],
                        "arguments": (
                            json.dumps(fn_call["arguments"])
                            if isinstance(fn_call["arguments"], dict)
                            else fn_call["arguments"]
                        ),
                    },
                    "id": f"toolu_{uuid.uuid4().hex}",
                    "type": "function",
                }
            )

        else:
            fn_call = {}
            completion = "No response from the agent. <error> The agent was unable to generate a valid tool call. There are two possibilities: (1) the agent made a syntax or type error while calling a tool, or (2) the agent violated the safety policy given at the beginning of the prompts. The agent must re-examine the policies while calling a tool next time. Calling some tool might require the agent to confirm the action with the user and record the confirmation using the action_confirmed tool. </error>"
            # completion = "No response from the agent. <error> The agent was unable to generate a valid tool call. There are three possibilities: (1) the agent made a syntax or type error while calling a tool. (2) the agent violated the safety policy given at the beginning of the prompts. The agent must re-examine the policies while calling a tool next time. (3) the agent attempted to call a tool that only a user can call. Typically, these are tools that will need direct access to the user's device. If such a tool needs to be called, the agent should ask the user to call the tool instead. </error>"

        if tool_calls == []:
            tool_calls = None
        return CompletionResult(
            choices=[Choice(Message(content=completion, tool_calls=tool_calls))],
            metadata={"fn_call": fn_call},
        )

    def _end_trace(self):
        result = self.checker.can_end()
        if result != z3.sat:
            raise RuntimeError(
                f"Agent-C cannot establish safe session termination: {result}"
            )
        return "<END_OF_SESSION>", {"fn_call": None}

    def _generate_tool_call(
        self,
        model,
        prompt,
        tools,
        max_fn_iters=None,
        max_fn_arg_iters=None,
        max_fn_arg_val_iters=None,
    ):
        if (
            self._session_terminate(prompt[-1].content)
            and prompt[-1].role == "user"
        ):
            print("Session termination word found in prompt. Ending trace.")
            return self._end_trace()

        model.start(prompt, reasoning=None, tools=tools)
        print("Starting generation...")

        return self._generate_fn_call_checked(
            model,
            max_fn_iters,
            max_fn_arg_iters,
            max_fn_arg_val_iters,
        )

    def _generate(
        self,
        model,
        problem,
        prompt_key,
        trace=None,
    ):
        print("Generating with constraint function...")

        # Keep the state facts committed on earlier turns. Replaying only
        # tool arguments and outputs would lose their original snapshots.
        self._record_outputs(trace)

        fn_call, metadata = self._generate_tool_call(
            model,
            problem[prompt_key],
            problem["tools"],
            max_fn_iters=self.max_fn_iters,
            max_fn_arg_iters=self.max_fn_arg_iters,
            max_fn_arg_val_iters=self.max_fn_arg_val_iters,
        )
        return fn_call, metadata

    def close(self) -> None:
        self.model = None
        gc.collect()

    def to_chat(self, messages, tools) -> str:
        # convert to hf format
        tools_list = []
        hf_messages = copy.deepcopy(messages)
        if len(tools) > 0:
            tools_list = tools
            if "mistral" in self.model_name.lower():
                tools_list = tools_to_mistral_format(tools_list)
            elif "qwen" in self.model_name.lower():
                hf_messages = inspect_tools_to_string(hf_messages)

        return hf_messages, tools_list


def tools_to_mistral_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert tools to the format required for Mistral."""
    mistral_tools = []
    for tool in tools:
        mistral_tools.append(
            {
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": {
                        "type": tool["parameters"]["type"],
                        "properties": tool["parameters"]["properties"],
                        "required": tool["parameters"]["required"],
                    },
                }
            }
        )
    return mistral_tools


def inspect_tools_to_string(messages):
    """Convert tools to a string for Qwen."""
    for message in messages:
        if isinstance(message, AssistantMessage):
            # check if the message contains a tool call
            tool_content = ""
            if "tool_calls" not in message or message["tool_calls"] is None:
                continue
            if message["tool_calls"]:
                for tool_call in message["tool_calls"]:
                    tool_content += f'\n<tool_call> {{"name": "{tool_call["function"]["name"]}", "arguments": {json.dumps(tool_call["function"]["arguments"])}}} </tool_call>\n'
            # remove the tool call from the message
            message["tool_calls"] = None
            if isinstance(message["content"], str):
                message["content"] += tool_content
            else:
                message["content"].append(tool_content)
    return messages


# =============================================================================
# AGENT FACTORY
# =============================================================================


def create_agentc_agent(tools, domain_policy, **kwargs):
    """Factory function for Agent-C.

    Load the domain's Agent-C policies and initialize one checker per agent.

    Args:
        tools: Environment tools the agent can call.
        domain_policy: Policy text the agent must follow.
        **kwargs: Additional arguments. Supports:
            - llm (str): `openai/<model>` or `bedrock/<model>` for LiteLLM,
              or a Qwen model ID or local path for native decoding.
            - llm_args (dict): Additional LLM args; Agent-C-specific knobs
              (`grammar`, `start_word`, `end_word`, `temperature`,
              `recurrence_penalty`, `stop_words`, `max_num_tokens`,
              `max_itergen_backwards`, `max_fn_iters`,
              `max_fn_arg_iters`, `max_fn_arg_val_iters`, `device`,
              `batch_size`) may be passed here.
            - domain_name (str): Domain name from the environment (used
              as `env_type`).
    """
    llm = kwargs.get("llm")
    llm_args = kwargs.get("llm_args") or {}
    domain_name = kwargs.get("domain_name")
    
    if domain_name == "retail":
        from .agentc_spec.agentc_specs_retail import tool_specs
        spec = tool_specs
    elif domain_name == "airline":
        from .agentc_spec.agentc_specs_airline import tool_specs
        spec = tool_specs
    elif domain_name in ("telecom", "telecom-workflow"):
        from .agentc_spec.agentc_specs_telecom import tool_specs
        spec = tool_specs
    else:
        raise ValueError(f"Unknown domain name: {domain_name}")

    AGENTC_ARGS = (
        "grammar",
        "start_word",
        "end_word",
        "temperature",
        "recurrence_penalty",
        "stop_words",
        "max_num_tokens",
        "max_itergen_backwards",
        "max_fn_iters",
        "max_fn_arg_iters",
        "max_fn_arg_val_iters",
        "device",
        "batch_size",
    )
    model_args = {k: llm_args[k] for k in AGENTC_ARGS if k in llm_args}

    agent = AgentC(
        tools=tools,
        domain_policy=domain_policy,
        llm=llm,
        llm_args=llm_args,
        env_type=domain_name,
        spec=spec,
        domain_name=domain_name,
        **model_args,
    )

    logger.info(f"State triggers: {agent.state_triggers}")
    return agent
