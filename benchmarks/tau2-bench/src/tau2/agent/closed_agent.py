from typing import List, Optional

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentStateType
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate


class ClosedAgent(LLMAgent[LLMAgentStateType]):
    """
    A LiteLLM-backed agent for closed-source chat models.

    This follows the normal LLMAgent tool-call parsing path while reshaping
    raw_data to expose the same telemetry keys recorded by HuggingFaceAgent.
    """

    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
    ):
        if "gpt" in llm and llm_args is not None:
            llm_args.pop("temperature", None)  # Ensure temperature is not set for GPT models
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )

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
        assistant_message = generate(
            model=self.llm,
            tools=self.tools,
            messages=messages,
            call_name="closed_agent_response",
            **self.llm_args,
        )
        self._set_huggingface_style_raw_data(assistant_message)
        return assistant_message

    @staticmethod
    def _set_huggingface_style_raw_data(
        assistant_message: AssistantMessage,
    ) -> None:
        provider_raw_data = assistant_message.raw_data or {}
        usage = assistant_message.usage or {}
        tool_calls = assistant_message.tool_calls

        assistant_message.raw_data = {
            "message": {
                "content": assistant_message.content,
                "role": assistant_message.role,
                "tool_calls": (
                    [tool_call.model_dump() for tool_call in tool_calls]
                    if tool_calls
                    else None
                ),
            },
            "index": 0,
            "metadata": {
                "total_time": assistant_message.generation_time_seconds or 0.0,
                "input_tokens": usage.get("prompt_tokens", 0),
                "accepted_tokens": usage.get("completion_tokens", 0),
                "rejected_tokens": 0,
                "proposals_rejected": [],
                "checker_times": [],
                "precond_checker_times": [],
            },
            "provider_response": provider_raw_data,
        }


def create_closed_agent(tools, domain_policy, **kwargs):
    """Factory function for ClosedAgent.

    Args:
        tools: Environment tools the agent can call.
        domain_policy: Policy text the agent must follow.
        **kwargs: Additional arguments. Supports:
            - llm (str): LiteLLM model name.
            - llm_args (dict): Additional LiteLLM arguments.
    """
    return ClosedAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )
