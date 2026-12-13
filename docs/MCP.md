# Optional MCP integration

MCP is a standard way for an external assistant to discover and call tools.
This server exposes two operations over local standard input/output:
`list_policy_documents` and `ask_policy_desk`. Neither can upload or modify
policy material, take an action on an order, or control the computer. A search
has the same logging behavior as a search made in the app.

```text
MCP client → local stdio adapter → FastAPI → same evidence as the Streamlit UI
```

1. Start the Policy Desk API using the top-level README.
2. Use the project virtual environment with dependencies installed from `requirements.txt`.
3. Configure an MCP client that supports stdio with the following example
   (the exact file and config format depend on the client). Replace
   both paths with absolute local paths. On Windows the venv's interpreter is
   usually `.venv/Scripts/python.exe`; paths with forward slashes avoid JSON escaping.

```json
{
  "mcpServers": {
    "policy-desk": {
      "command": "/absolute/path/to/project/.venv/bin/python",
      "args": ["/absolute/path/to/project/policy_desk/mcp_server.py"],
      "env": {"POLICY_DESK_MCP_API": "http://127.0.0.1:8000"}
    }
  }
}
```

Smoke test: list the tools, call `list_policy_documents`, then call
`ask_policy_desk` on one seeded policy question and one unsupported question.
Check that a grounded result includes passages and that the unsupported query
abstains. The MCP adapter is not itself an autonomous agent. No external
assistant needs to be connected for the Streamlit demo.

## Optional bounded agent, no API key

With the CPU model files downloaded and the app running in ML mode:

```bash
python -m policy_desk.agent "Show me the policy files you have"
python -m policy_desk.agent "How soon must I report damage?"
python -m policy_desk.agent "Cancel order 882 now"
```

MiniLM embeds the request and compares it with small sets of example intents.
The router chooses at most one allowlisted tool, or abstains on weak or unclear
matches. The answer tool still runs the normal evidence and summary checks.
This is a small, model-routed agent demo, not an autonomous or multi-step agent
and not an LLM function-calling benchmark. It has no write or purchase tools.
The 14 author-written diagnostics in `eval/agent-results.json` informed the
design; they do not establish accuracy on unseen users.

One query to discuss: Antarctica is not a good example of missing evidence.
The store ships only to mainland U.S. addresses, so the policy can rule it out.
Student discounts are absent from the corpus and are the app's abstention demo.

The integration check `python -m tests.check_mcp` starts a temporary local API,
opens a real MCP stdio session, and checks document listing, a sourced answer,
and a request for an order action that invokes no tool.
