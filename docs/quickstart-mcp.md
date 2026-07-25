# Connecting an agent to Beacon over MCP

Beacon exposes its knowledge-base tools (`kb_search`, `kb_answer`, `kb_sync_status`, `kb_list_collections`) over the Model Context Protocol.
There are two transports.
Use stdio when the agent host launches Beacon as a local subprocess (Claude Desktop, Claude Code on a workstation).
Use streamable HTTP when Beacon already runs as a server and the agent connects to it over the network.

All configuration is read from `BEACON_`-prefixed environment variables with `__` as the nesting delimiter.
Every secret below is referenced by environment-variable name only; never paste a key value into a config file.
The variables you will most often set are:

- `BEACON_STATE__DB_PATH`: absolute path to the SQLite state database.
- `BEACON_QDRANT__PATH`: absolute path to the embedded Qdrant storage directory (used when `BEACON_QDRANT__URL` is unset).
- `BEACON_QDRANT__URL`: URL of an external Qdrant server; set this instead of `BEACON_QDRANT__PATH` when several processes share one store.
- `BEACON_QDRANT__API_KEY`: API key for that external Qdrant, when required.
- `BEACON_MODELS__LLM_API_KEY`: API key for the answer model used by `kb_answer`.

## Before you start

Install the server extras into the environment you will launch Beacon from:

```bash
uv pip install -e '.[server]'
```

Note the absolute path to that environment's Python interpreter; the agent host needs it to spawn the stdio subprocess.
From an activated virtual environment you can print it with:

```bash
python -c "import sys; print(sys.executable)"
```

## A note on the embedded Qdrant lock

When `BEACON_QDRANT__URL` is unset, Beacon runs Qdrant embedded and takes an exclusive lock on `BEACON_QDRANT__PATH`.
A stdio subprocess and a separate `beacon serve` process cannot both hold that lock on the same path at the same time.
If you want one agent talking to a store that a running server also uses, point both at an external Qdrant via `BEACON_QDRANT__URL` instead of a shared embedded path.

## Claude Desktop (stdio)

Claude Desktop reads its MCP servers from `claude_desktop_config.json`.
Add a `beacon` entry under `mcpServers` whose command is the interpreter from the environment where you installed Beacon and whose arguments run the stdio module.

```json
{
  "mcpServers": {
    "beacon": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "beacon.server.mcp_stdio"],
      "env": {
        "BEACON_STATE__DB_PATH": "/absolute/path/to/beacon.db",
        "BEACON_QDRANT__PATH": "/absolute/path/to/qdrant",
        "BEACON_MODELS__LLM_API_KEY": "${BEACON_MODELS__LLM_API_KEY}"
      }
    }
  }
}
```

The `command` must be an absolute interpreter path, because Claude Desktop does not resolve names against your shell `PATH`.
Keep the `BEACON_MODELS__LLM_API_KEY` value as an environment reference so the real key stays in your shell environment or secret manager, not in the config file.
In stdio mode Beacon writes all diagnostics to stderr, which the host surfaces in its MCP server log; stdout carries only protocol frames.

## Claude Code (stdio)

Claude Code discovers project-scoped MCP servers from a `.mcp.json` file at the repository root.

```json
{
  "mcpServers": {
    "beacon": {
      "type": "stdio",
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "beacon.server.mcp_stdio"],
      "env": {
        "BEACON_STATE__DB_PATH": "/absolute/path/to/beacon.db",
        "BEACON_QDRANT__PATH": "/absolute/path/to/qdrant",
        "BEACON_MODELS__LLM_API_KEY": "${BEACON_MODELS__LLM_API_KEY}"
      }
    }
  }
}
```

Equivalently, register the same server from the command line with `claude mcp add`.
The arguments after the `--` are the command Claude Code will spawn.

```bash
claude mcp add beacon \
  --env BEACON_STATE__DB_PATH=/absolute/path/to/beacon.db \
  --env BEACON_QDRANT__PATH=/absolute/path/to/qdrant \
  --env BEACON_MODELS__LLM_API_KEY=$BEACON_MODELS__LLM_API_KEY \
  -- /absolute/path/to/.venv/bin/python -m beacon.server.mcp_stdio
```

Pass the API key through the current shell environment (`$BEACON_MODELS__LLM_API_KEY`) so its value never lands in shell history or the stored config.

## Streamable HTTP (a running Beacon server)

Start Beacon as a server; it mounts the MCP surface at `/mcp` alongside the REST API.

```bash
BEACON_STATE__DB_PATH=/absolute/path/to/beacon.db \
BEACON_QDRANT__PATH=/absolute/path/to/qdrant \
BEACON_MODELS__LLM_API_KEY=$BEACON_MODELS__LLM_API_KEY \
beacon serve
```

The server listens on `127.0.0.1:8000` by default, so the MCP endpoint is `http://localhost:8000/mcp`.
Override the bind address with `BEACON_SERVER__HOST` and `BEACON_SERVER__PORT` if you need a different one.

Point Claude Code at the running server with an HTTP entry in `.mcp.json`:

```json
{
  "mcpServers": {
    "beacon": {
      "type": "http",
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

Or register it from the command line:

```bash
claude mcp add --transport http beacon http://localhost:8000/mcp
```

If you enabled the server API key by setting `BEACON_SERVER__API_KEY`, non-localhost callers must present it as a bearer token; add an `Authorization` header carrying that token when connecting from another host.
Keep the token itself in your environment or secret manager and reference it by name, exactly as with the model key above.
