import pytest
from pydantic import BaseModel, Field

from app.registry import ToolHeader, ToolRegistry


class ExampleRequest(BaseModel):
    path: str = Field(description="Path to inspect")
    limit: int = 10


class ExampleResponse(BaseModel):
    content: str


class ExampleTool:
    @property
    def request(self) -> type[ExampleRequest]:
        return ExampleRequest

    def describe(self) -> ToolHeader:
        return ToolHeader(name="example", description="Inspect a path", strict=False)

    def invoke(self, arguments: ExampleRequest) -> ExampleResponse:
        return ExampleResponse(content=arguments.path)


def test_register_and_get_tool():
    registry = ToolRegistry()
    tool = ExampleTool()

    registry.register("example", tool)

    assert registry.get("example") is tool


def test_register_rejects_duplicate_name():
    registry = ToolRegistry()
    registry.register("example", ExampleTool())

    with pytest.raises(ValueError):
        registry.register("example", ExampleTool())


def test_get_unknown_tool_returns_none():
    registry = ToolRegistry()

    assert registry.get("missing") is None


def test_definition_describes_request_model():
    registry = ToolRegistry()
    registry.register("example", ExampleTool())

    definition = registry.definition("example")

    assert definition is not None
    assert set(definition) == {"type", "function"}
    assert definition["type"] == "function"
    function = definition["function"]
    assert function["name"] == "example"
    assert function["description"] == "Inspect a path"
    assert function["strict"] is False
    assert function["parameters"]["properties"]["path"]["type"] == "string"
    assert function["parameters"]["required"] == ["path"]


def test_definitions_returns_all_registered_tools():
    registry = ToolRegistry()
    registry.register("example", ExampleTool())

    definitions = registry.definitions()

    assert len(definitions) == 1
    assert definitions[0]["type"] == "function"
    function = definitions[0]["function"]
    assert function["name"] == "example"
    assert function["parameters"]["properties"]["limit"]["type"] == "integer"


def test_definition_returns_none_for_unknown_tool():
    registry = ToolRegistry()

    assert registry.definition("missing") is None
