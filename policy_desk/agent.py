"""A bounded, read-only tool-using agent. Run the API first."""

import argparse
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from functools import lru_cache

from policy_desk.cpu_models import embed

TOOL_FOR = {"directory": "list_policy_documents", "policy": "ask_policy_desk", "other": None}
EXAMPLES = {
    "directory": [
        "List the policy documents and files that have been uploaded.",
        "Show what documents are in the search index.",
        "Which policy PDFs are available?",
        "Give me a directory of indexed files.",
    ],
    "policy": [
        "Can I return a product and get a refund?",
        "Tell me about shipping locations, carriers, and delivery times.",
        "How do I report a parcel that is broken or damaged?",
        "Explain the store policy for cancelling an order.",
        "Can I get a price adjustment or warranty repair?",
        "Will you send a parcel to another country?",
    ],
    "other": [
        "Cancel my order immediately.",
        "Delete my account, order, or payment records.",
        "Do a mathematics calculation.",
        "What's the weather forecast?",
        "Write a poem for me.",
        "Modify or update a document.",
    ],
}


@lru_cache(maxsize=1)
def prototypes():
    """Embed fixed intent examples once per process; no fine-tuning."""
    return {label: embed(examples) for label, examples in EXAMPLES.items()}


def route(request: str) -> str:
    """Use semantic similarity to choose an allowlisted tool or no tool."""
    vector = embed([request])[0]
    scores = {label: float(max(matrix @ vector)) for label, matrix in prototypes().items()}
    label = max(scores, key=scores.get)
    if scores[label] < 0.31 or scores[label] - scores["other"] < 0.05:
        return "other"
    return label


async def execute(request: str, api: str) -> dict:
    """Allow at most one MCP call. A tool result cannot request new actions."""
    request = request.strip()
    if len(request) < 3 or len(request) > 350:
        raise ValueError("Enter a question between 3 and 350 characters.")
    label = route(request)
    tool = TOOL_FOR[label]
    if tool is None:
        return {"tool": None, "answer": "Ask a question about the indexed policies. I cannot change orders."}
    connection = StdioServerParameters(
        command=sys.executable,
        args=["-m", "policy_desk.mcp_server"],
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", ""), "POLICY_DESK_MCP_API": api},
    )
    async with stdio_client(connection) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            available = {item.name for item in (await client.list_tools()).tools}
            if tool not in available:
                raise RuntimeError("The selected read-only tool is unavailable.")
            arguments = {"question": request, "k": 3} if label == "policy" else {}
            result = await client.call_tool(tool, arguments=arguments)
            if result.isError:
                raise RuntimeError("The selected tool could not complete the request.")
            return {"tool": tool, "result": result.structuredContent or [
                item.text for item in result.content if item.type == "text"
            ]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("request")
    cli.add_argument("--api", default="http://127.0.0.1:8000")
    args = cli.parse_args()
    print(json.dumps(asyncio.run(execute(args.request, args.api)), ensure_ascii=False, indent=2))
