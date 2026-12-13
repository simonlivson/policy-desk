"""Test the agent, real stdio MCP tools, HTTP, and CPU inference in one run."""

import asyncio
from pathlib import Path
import socket
import tempfile
from threading import Thread
from time import sleep

import uvicorn

from policy_desk.agent import execute
from policy_desk.api import create_app


async def main():
    with tempfile.TemporaryDirectory() as work, socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        app = create_app(Path(work) / "test.sqlite3", "ml")
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                sleep(0.05)
            assert server.started
            endpoint = f"http://127.0.0.1:{port}"
            documents = await execute("Show me the policy files you have", endpoint)
            assert documents["tool"] == "list_policy_documents"
            assert len(documents["result"]["documents"]) == 5
            damage = await execute(
                "My parcel arrived damaged. How soon should I report it, and what proof do I need?",
                endpoint,
            )
            assert damage["tool"] == "ask_policy_desk"
            assert "7 calendar days" in damage["result"]["answer"]
            assert any(p["document"] == "support.txt" and p["used"] for p in damage["result"]["sources"])
            action = await execute("Cancel order 882 now", endpoint)
            assert action["tool"] is None
            assert "cannot change orders" in action["answer"]
            print("3 MCP agent integration paths passed: list, cited search, no action.")
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
