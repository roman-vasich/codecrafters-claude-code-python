import argparse
import asyncio

import httpx
import structlog
from openai import AsyncOpenAI

from app.agent import AsyncChatAgentSession
from app.registry import ToolRegistry
from app.tools.read import ReadTool
from core.config import Settings

logger = structlog.getLogger(__name__)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    settings = Settings()
    settings.configure_logging()

    logger.info("Starting up with configuration", settings=settings)

    registry = ToolRegistry()
    registry.register("Read", ReadTool())
    async with httpx.AsyncClient(
        http2=True,
    ) as http_client:
        client = AsyncOpenAI(
            api_key=settings.api_key.get_secret_value(),
            base_url=settings.base_url,
            http_client=http_client,
        )
        agent = AsyncChatAgentSession(client, registry)
        responses = await agent.chat(args.p, settings.base_model)
        print(responses[-1]["content"])


if __name__ == "__main__":
    asyncio.run(main())
