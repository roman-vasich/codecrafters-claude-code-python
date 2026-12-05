import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel


RequestT = TypeVar("RequestT", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class ToolHeader:
    """
    ToolHeader is runtime description and configuration object for the invocable
    name, description and strict are used for the model input, whereas other parameters are
    agentic loop configuration specific.
    """

    name: str
    description: str
    strict: bool = True
    run_in_thread: bool = False


class ToolErrorResult(BaseModel):
    code: str
    message: str


class ToolError(Exception):
    def __init__(self, tool: str, code: str, message: str):
        self.code = code
        self.message = message
        self._tool = tool
        super().__init__(
            f"{tool} tool invocation failed with {message} and {code} code"
        )


class CallableTool(Protocol[RequestT]):
    @property
    def request(self) -> type[RequestT]: ...

    def describe(self) -> ToolHeader: ...

    def invoke(self, arguments: RequestT) -> BaseModel: ...


class ToolRegistry:
    """ToolRegistry is an associative dict wrapper class to interact and get invocable LLM tool definitions"""

    def __init__(self):
        self._registry: dict[str, CallableTool[RequestT]] = {}

    def register(self, name: str, tool: CallableTool[RequestT]):
        if name in self._registry:
            raise ValueError("Tool already registered under that name")

        self._registry[name] = tool

    def get(self, tool: str) -> CallableTool[RequestT] | None:
        if tool in self._registry:
            return self._registry[tool]
        return None

    def definition(self, tool: str) -> dict | None:
        if tool in self._registry:
            return ToolRegistry._schema(self._registry[tool])
        return None

    def definitions(self) -> Sequence[dict]:
        return [ToolRegistry._schema(tool) for tool in self._registry.values()]

    def _schema(tool: CallableTool[RequestT]) -> dict:
        requestT: type[RequestT] = tool.request
        header = tool.describe()
        return {
            "type": "function",
            "function": {
                "name": header.name,
                "description": header.description,
                "parameters": requestT.model_json_schema(),
                "strict": header.strict,
            },
        }
