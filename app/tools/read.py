from pydantic import BaseModel, Field

from app.registry import ToolError, ToolHeader


class ReadQuery(BaseModel):
    file_path: str = Field(
        description="The path to the file to read, path is resolved relative to the current working directoty"
    )


class ReadResponse(BaseModel):
    content: str


class ReadTool:
    @property
    def request(self) -> type[ReadQuery]:
        return ReadQuery

    def describe(self) -> ToolHeader:
        return ToolHeader(
            name="Read", description="Read a full contect of a file under given path"
        )

    def invoke(self, arguments: ReadQuery) -> ReadResponse:
        try:
            # TODO: Resolve path first
            with open(arguments.file_path, "r", encoding="utf-8") as file:
                content = file.read()
        except FileNotFoundError as exc:
            raise ToolError(
                "Read", "file_not_found", "The file does not exist. Check the path."
            ) from exc
        except PermissionError as exc:
            raise ToolError(
                "Read", "permission_denied", "Permission denied while reading the file."
            ) from exc
        except IsADirectoryError as exc:
            raise ToolError(
                "Read", "expected_file", "The path is a directory. Supply a file path."
            ) from exc
        except UnicodeDecodeError as exc:
            raise ToolError(
                "Read", "invalid_encoding", "The file could not be decoded as UTF-8."
            ) from exc
        except OSError as exc:
            raise ToolError(
                "Read", "read_failed", "An operating system error prevented the read."
            ) from exc
        return ReadResponse(content=content, number_of_lines=len(content.splitlines()))
