import json
import re
import time
import uuid
from typing import Any, Generic, List, Optional, TypeVar

from loguru import logger
from pydantic import BaseModel, Field
import torch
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
    ToolMessage,
    UserMessage,
    ToolCall,
)
from tau2.data_model.tasks import Action
from tau2.environment.tool import Tool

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


class LLMAgentState(BaseModel):
    """The state of the agent."""

    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    trace: list[Action] = Field(default_factory=list)


LLMAgentStateType = TypeVar("LLMAgentStateType", bound="LLMAgentState")


def to_hf_messages(messages: list[Message]) -> list[dict]:
    """
    Convert a list of Tau2 messages to a list of hf messages.
    """
    hf_messages = []
    for message in messages:
        if isinstance(message, UserMessage):
            hf_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            tool_calls = None
            if message.is_tool_call():
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                        "type": "function",
                    }
                    for tc in message.tool_calls
                ]
            hf_messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                }
            )
        elif isinstance(message, ToolMessage):
            hf_messages.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.id,
                }
            )
        elif isinstance(message, SystemMessage):
            hf_messages.append({"role": "system", "content": message.content})
    return hf_messages


class HuggingFaceAgent(
    LLMConfigMixin, HalfDuplexAgent[LLMAgentStateType], Generic[LLMAgentStateType]
):
    """
    A HuggingFace LLM agent for turn-based conversations.
    """

    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
    ):
        """
        Initialize the HuggingFaceAgent.
        """
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )

        # Set up the HuggingFace model
        max_memory = {i: "20GIB" for i in range(torch.cuda.device_count())}
        gpu_type = torch.cuda.get_device_properties(0).name.lower()
        logger.info(f"Detected GPU type: {gpu_type}")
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
        logger.info(f"Setting max_memory for model loading: {max_memory}")
        self.hf_model = AutoModelForCausalLM.from_pretrained(
            self.llm,
            device_map="auto",
            dtype=torch.bfloat16,
            max_memory=max_memory,
        )
        self.hf_model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm)
        self.max_tokens = self.llm_args.pop("max_tokens", 2048)
        if "32B" in self.llm:
            self.max_tokens = 4096
        self.temperature = self.llm_args.pop("temperature", 0.0)

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            domain_policy=self.domain_policy, agent_instruction=AGENT_INSTRUCTION
        )

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> LLMAgentStateType:
        """Get the initial state of the agent.

        Args:
            message_history: The message history of the conversation.

        Returns:
            The initial state of the agent.
        """
        if message_history is None:
            message_history = []
        assert all(is_valid_agent_history_message(m) for m in message_history), (
            "Message history must contain only AssistantMessage, UserMessage, or ToolMessage to Agent."
        )
        return LLMAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history,
            trace=[],
        )

    def _count_tokens(self, text):
        return len(self.tokenizer(str(text), return_tensors="pt").input_ids[0])

    def generate(
        self,
        model: str,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        **kwargs: Any,
    ) -> UserMessage | AssistantMessage:

        messages = to_hf_messages(messages)
        tools = [tool.openai_schema for tool in tools] if tools else None
        try:
            total_start_time = time.perf_counter()
            if self.tokenizer.chat_template is None:
                raise ValueError("Tokenizer does not have a chat template.")

            # Apply the chat template to format the messages and tools for the model
            chat = self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=True,
            )

            # Tokenize the input and move it to the same device as the model
            inputs = self.tokenizer(chat, return_tensors="pt").to(self.hf_model.device)
            if self.temperature == 0.0:
                self.hf_model.generation_config.do_sample = False
                self.hf_model.generation_config.temperature = None
                self.hf_model.generation_config.top_p = None
                self.hf_model.generation_config.top_k = None
            self.hf_model.generation_config.max_new_tokens = self.max_tokens
            do_sample = self.temperature > 0.0

            # Generate the response from the model
            with torch.no_grad():
                if do_sample:
                    outputs = self.hf_model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        temperature=self.temperature,
                    )
                else:
                    outputs = self.hf_model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        do_sample=do_sample,
                    )
                response = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[-1] :],
                    skip_special_tokens=True,
                )
            total_dt = time.perf_counter() - total_start_time
            logger.info(f"Model response time: {total_dt:.2f} seconds")

            # Extract tool calls from the response using regex
            tool_calls = []
            tool_calls_raw = re.findall(
                r"<tool_call>(.*?)</tool_call>", response, re.DOTALL
            )
            try:
                for raw in tool_calls_raw:
                    raw_tool_call = json.loads(raw)
                    args = raw_tool_call.get("arguments", {})
                    tool_calls.append(
                        ToolCall(
                            id=f"toolu_{uuid.uuid4().hex}",
                            name=raw_tool_call["name"],
                            arguments=args,
                        )
                    )
                text_only = re.sub(
                    r"<tool_call>.*?</tool_call>", "", response, flags=re.DOTALL
                ).strip()
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                logger.warning(f"Failed to parse HuggingFace tool call: {e}")
                tool_calls = []
                text_only = response

            max_gpu_memory_allocated = sum(
                [
                    torch.cuda.max_memory_allocated(i)
                    for i in range(torch.cuda.device_count())
                ]
            )
            logger.info(
                f"Max GPU memory allocated during generation: {max_gpu_memory_allocated / (1024**3):.2f} GB"
            )
            torch.cuda.reset_peak_memory_stats()  # Reset for future calls

        except Exception as e:
            logger.error(e)
            raise e
        cost = 0.0
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        usage = {
            "completion_tokens": self._count_tokens(response),
            "prompt_tokens": prompt_tokens,
        }

        if len(tool_calls) == 0:
            tool_calls = None
        assistant_content = None if tool_calls else text_only
        response_dict = {
            "message": {
                "content": assistant_content,
                "role": "assistant",
                "tool_calls": tool_calls,
            },
            "index": 0,
            "metadata": {
                "total_time": total_dt,
                "input_tokens": usage["prompt_tokens"],
                "accepted_tokens": usage["completion_tokens"],
                "rejected_tokens": 0,
                "proposals_rejected": [],
                "checker_times": [],
                "precond_checker_times": [],
                "max_gpu_memory_allocated": max_gpu_memory_allocated,
            },
        }
        message = AssistantMessage(
            role="assistant",
            content=assistant_content,
            tool_calls=tool_calls,
            cost=cost,
            usage=usage,
            raw_data=response_dict,
            generation_time_seconds=total_dt,
        )
        return message

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentStateType
    ) -> tuple[AssistantMessage, LLMAgentStateType]:
        """
        Respond to a user or tool message.
        """
        assistant_message = self._generate_next_message(message, state)
        state.messages.append(assistant_message)
        return assistant_message, state

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentStateType
    ) -> AssistantMessage:
        """
        Generate the next message from a user or tool message.
        """
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        messages = state.system_messages + state.messages
        assistant_message = self.generate(
            model=self.llm,
            tools=self.tools,
            messages=messages,
            **self.llm_args,
        )
        return assistant_message


# =============================================================================
# AGENT FACTORY FUNCTIONS
# =============================================================================


def create_huggingface_agent(tools, domain_policy, **kwargs):
    """Factory function for HuggingFaceAgent.

    Args:
        tools: Environment tools the agent can call.
        domain_policy: Policy text the agent must follow.
        **kwargs: Additional arguments. Supports:
            - llm (str): LLM model name.
            - llm_args (dict): Additional LLM arguments.
    """
    return HuggingFaceAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )
