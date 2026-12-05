import logging
from collections.abc import Sequence
from enum import Enum

from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion_message_param import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
)
from openai.types.chat.chat_completion_tool_param import ChatCompletionToolParam

from app.models import Provider

log = logging.getLogger(__name__)


class Roles(Enum):
    User = "user"
    Assistant = "assistant"
    # OpenAI uses developer for system prompt
    System = "developer"


class FinishReason(Enum):
    Stop = "stop"
    Length = "length"
    ToolCalls = "tool_calls"
    ContentFilter = "content_filter"
    FunctionCall = "function_call"


class ContentFilterError(Exception):
    def __init__(self, msg: str | None = None):
        self.msg = msg

    def __str__(self) -> str:
        if self.msg is None:
            return "Safety or policy filter triggered on the prompt or output"

        return f"Safety or policy filter triggered on the prompt or output: {self.msg}"


class AsyncChatAgentSession:
    def __init__(
        self,
        client: AsyncOpenAI,
        provider: Provider,
        *,
        tools: Iterable[ChatCompletionToolParam] = [],
        system: str | None = None,
    ):
        self._client = client
        # What type is context supposed to be? Custom type maybe?
        self._context: list[ChatCompletionMessageParam] = []
        self._tools = tools
        self._set_system_prompt(system)

    def _set_system_prompt(self, system: str):
        msg = {"role": Roles.System.value, "content": system}
        if len(self._context) > 1 and self._context[0].role == Roles.System.value:
            self._context[0] = msg
            return

        self._context.insert(0, msg)

    def _push_assistant_choice(self, choice: ChatCompletionMessage):
        self._push_message_into_context(
            ChatCompletionAssistantMessageParam(
                role=Roles.Assistant.value, content=choice.content
            )
        )

    def _push_user_message(self, msg: str):
        self._push_message_into_context({"role": Roles.User.value, "content": msg})

    def _push_message_into_context(self, msg: ChatCompletionMessageParam):
        self._context.append(msg)

    async def _process_chat_response(self, response: ChatCompletion) -> bool:
        """
        _process_chat_reponse handles the agent responses, calls tools,
        processes finish reason ...
        """
        end_turn = False
        if len(response.choices) == 0:
            raise ValueError("Expected at least one choice")

        for choice in response.choices:
            # For now only handle stop and content fitler
            match choice.finish_reason:
                case FinishReason.Stop.value:
                    self._push_assistant_choice(choice.message)
                    end_turn = True
                case FinishReason.ContentFilter.value:
                    log.exception("Agent hit contect filter")
                    raise ContentFilterError()
                case _:
                    log.debug("Agent unexpected finish reason")
                    end_turn = True

        return end_turn

    async def chat(
        self,
        msg: str,
        model: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> Sequence[ChatCompletionMessageParam]:
        self._push_user_message(msg)

        start = len(self._context)
        end_turn = False
        while not end_turn:
            # TODO: Catch-Retry loop
            completion = await self._client.chat.completions.create(
                messages=self._context,
                tools=self._tools,
                model=model,
                max_tokens=max_tokens,
            )

            end_turn = await self._process_chat_response(completion)

        return self._context[start:]
