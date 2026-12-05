from collections.abc import MutableMapping, Sequence
from enum import Enum

import structlog
from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion_message_param import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
)
from pydantic import BaseModel

from app.registry import ToolRegistry, ToolError, ToolErrorResult

log = structlog.getLogger(__name__)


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
        tools: ToolRegistry,
        *,
        system: str | None = None,
    ):
        self._client = client
        self._context: list[ChatCompletionMessageParam] = []
        self._tools = tools
        if system is not None:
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
                role=Roles.Assistant.value,
                content=choice.content,
                tool_calls=choice.tool_calls,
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
        stop = False
        if len(response.choices) == 0:
            raise ValueError("Expected at least one choice")

        choice = response.choices[0]
        match choice.finish_reason:
            case FinishReason.ToolCalls.value:
                self._push_assistant_choice(choice.message)
                results: MutableMapping[str, BaseModel] = {}
                for call in choice.message.tool_calls:
                    if call.type != "function":
                        log.warning(
                            "invalid function call type",
                            response_id=response.id,
                            type=call.type,
                        )
                        continue
                    tool = self._tools.get(call.function.name)
                    if tool is None:
                        # TODO: Propagate to model
                        raise ValueError("Expected tool name")

                    # TODO: Propagate invalid request shape to model
                    arguments = tool.request.model_validate_json(
                        call.function.arguments
                    )

                    try:
                        result = tool.invoke(arguments)
                        results[call.id] = result
                    except ToolError as e:
                        log.debug("invocation resulted in error", error=e)
                        results[call.id] = ToolErrorResult(
                            code=e.code, message=e.message
                        )

                for id, result in results.items():
                    content = result.model_dump_json()
                    self._context.append(
                        ChatCompletionToolMessageParam(
                            tool_call_id=id, content=content, role="tool"
                        )
                    )
            case FinishReason.Stop.value:
                self._push_assistant_choice(choice.message)
                stop = True
            case FinishReason.ContentFilter.value:
                log.exception("Agent hit contect filter")
                raise ContentFilterError()
            case _:
                log.debug("Agent unexpected finish reason")
                stop = True

        return stop

    async def chat(
        self,
        msg: str,
        model: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> Sequence[ChatCompletionMessageParam]:
        self._push_user_message(msg)
        tools = self._tools.definitions()

        start = len(self._context)
        end_turn = False
        # TODO: Add iteration limit
        while not end_turn:
            # TODO: Catch-Retry loop
            completion = await self._client.chat.completions.create(
                messages=self._context,
                tools=tools,
                model=model,
                max_tokens=max_tokens,
            )

            end_turn = await self._process_chat_response(completion)

        return self._context[start:]
