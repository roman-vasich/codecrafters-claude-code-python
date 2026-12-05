import argparse
import asyncio
import os
from typing import Literal

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.agent import AsyncChatAgentSession
from app.models import AnthropicProvider, OpenAIProvider, Provider, Providers

import logging
import httpx

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")
BASE_MODEL = os.getenv("OPENROUTER_BASE_MODEL", default="anthropic/claude-haiku-4.5")
PROVIDER: Literal["OPENROUTER", "OPENAI", "ANTHROPIC"] = "OPENROUTER"


class ReadQuery(BaseModel):
    file_path: str = Field(description="The path to the file to read")


logger = logging.getLogger(__name__)


async def log_request(request: httpx.Request):
    logger.debug(f"Request: {request.method} {request.url}")


async def log_response(response: httpx.Response):
    await response.aread()
    logger.debug(f"Response: {response.status_code} - {response.text}")


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    provider: Provider | None = None
    match PROVIDER:
        case "OPENROUTER" | "OPENAI":
            provider = OpenAIProvider
        case Providers.Anthropic.value:
            provider = AnthropicProvider
        case _:
            raise ValueError(f"Unsuported model passed: {BASE_MODEL}")

    read = provider.tool_schema(
        ReadQuery, name="Read", description="Read and return the contents of a file"
    )

    async with httpx.AsyncClient(
        event_hooks={"request": [log_request], "response": [log_response]},
        http2=True,
    ) as http_client:
        client = AsyncOpenAI(
            api_key=API_KEY, base_url=BASE_URL, http_client=http_client
        )
        agent = AsyncChatAgentSession(client, provider, tools=[read])
        for param in await agent.chat(args.p, BASE_MODEL):
            print(param["content"])


if __name__ == "__main__":
    asyncio.run(main())
