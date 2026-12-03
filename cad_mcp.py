"""Local stdio MCP server and CAD host adapter. Each server owns one private design session."""

from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from datetime import timedelta
from secrets import token_urlsafe
import argparse
import json
import sys
from typing import Any

from cad_decision_loop import diagnostic
from history import DesignError


def server_for(env):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("CAD environment", log_level="WARNING")
    current = "root"
    states = {current: env.initial}
    parents = {}

    def state(handle):
        if handle not in states:
            raise DesignError("Unknown or stale CAD state handle.")
        return states[handle]

    def checked(fn, *args):
        try:
            return {"ok": True, "result": fn(*args)}
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            return {"ok": False, "diagnostic": diagnostic(exc)}

    @server.tool()
    def cad_observe(handle: str) -> dict[str, Any]:
        """Read symbols, geometry, solver, CAE and stage observations for a state handle."""
        return checked(env.observe, state(handle))

    @server.tool()
    def cad_inspect(handle: str, target: str) -> dict[str, Any]:
        """Inspect an existing symbol, feature, service or operation signature."""
        return checked(
            env.inspect, state(handle), {"kind": "inspect", "target": target}
        )

    @server.tool()
    def cad_trial(handle: str, action: dict[str, Any]) -> dict[str, Any]:
        """Compile and replay one proposed symbolic action on a speculative child."""
        outcome = checked(env.apply, state(handle), action)
        if outcome["ok"]:
            node = outcome.pop("result")
            # Evaluate observers before publishing a speculative handle.
            observation = checked(env.observe, node)
            if not observation["ok"]:
                return observation
            child = token_urlsafe(16)
            states[child], parents[child] = node, handle
            outcome["result"] = {"handle": child, "observation": observation["result"]}
        return outcome

    @server.tool()
    def cad_finish(handle: str) -> dict[str, Any]:
        """Test all declared completion conditions at this state."""
        return checked(env.finish, state(handle))

    @server.tool()
    def cad_adopt(handle: str) -> dict[str, Any]:
        """Adopt a checked immediate child inside this private workspace."""
        nonlocal current
        node = state(handle)
        if parents.get(handle) != current:
            raise DesignError("This child does not belong to the active revision.")
        if hasattr(env, "commit"):
            env.commit(node)
        current = handle
        states.clear()
        parents.clear()
        states[current] = node
        return {"ok": True, "result": {"handle": current}}

    @server.tool()
    def cad_edit(handle: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Apply a designer revision in memory and invalidate outstanding children."""
        nonlocal current
        if handle != current:
            raise DesignError("Edit the active revision.")
        outcome = checked(env.edit, state(current), changes)
        if outcome["ok"]:
            node = outcome.pop("result")
            observation = checked(env.observe, node)
            if not observation["ok"]:
                return observation
            current = token_urlsafe(16)
            states.clear()
            parents.clear()
            states[current] = node
            outcome["result"] = {
                "handle": current,
                "observation": observation["result"],
            }
        return outcome

    return server


class RemoteCheckError(DesignError):
    def __init__(self, detail):
        self.diagnostic = detail
        self.rewind = detail.get("revise_committed_index")
        super().__init__(detail.get("detail") or detail["code"])


class McpEnvironment:
    def __init__(self, call):
        self.call = call
        self.initial = {
            "handle": "root",
            "observation": self.call("cad_observe", {"handle": "root"}),
        }

    def observe(self, state):
        return state["observation"]

    def inspect(self, state, action):
        return self.call(
            "cad_inspect", {"handle": state["handle"], "target": action.get("target")}
        )

    def apply(self, state, action):
        return self.call("cad_trial", {"handle": state["handle"], "action": action})

    def finish(self, state):
        return self.call("cad_finish", {"handle": state["handle"]})

    def commit(self, state):
        self.call("cad_adopt", {"handle": state["handle"]})

    def edit(self, state, changes):
        return self.call("cad_edit", {"handle": state["handle"], "changes": changes})


@contextmanager
def connect(args):
    from anyio.from_thread import start_blocking_portal
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command = [str(Path(__file__).resolve()), "--mode", args.mode]
    if args.fixture:
        command.extend(["--fixture", args.fixture, "--work-order", args.work_order])
    elif args.document:
        command.extend(["--document", str(args.document.resolve())])
    if args.context is not None:
        command.extend(["--context", args.context])
    params = StdioServerParameters(command=sys.executable, args=command)

    @asynccontextmanager
    async def session():
        async with (
            stdio_client(params) as (reader, writer),
            ClientSession(
                reader, writer, read_timeout_seconds=timedelta(seconds=120)
            ) as client,
        ):
            await client.initialize()
            catalog = await client.list_tools()
            if {t.name for t in catalog.tools} != {
                "cad_observe",
                "cad_inspect",
                "cad_trial",
                "cad_finish",
                "cad_adopt",
                "cad_edit",
            }:
                raise RuntimeError("The CAD MCP tool contract has changed.")
            yield client

    with (
        start_blocking_portal() as portal,
        portal.wrap_async_context_manager(session()) as client,
    ):

        def call(name, arguments):
            reply = portal.call(client.call_tool, name, arguments)
            if reply.isError:
                raise DesignError(reply.content[0].text)
            packet = reply.structuredContent or json.loads(reply.content[0].text)
            if not packet["ok"]:
                raise RemoteCheckError(packet["diagnostic"])
            return packet["result"]

        yield McpEnvironment(call)


def main():
    from cad_next_step import add_source, open_environment

    parser = argparse.ArgumentParser(description=__doc__)
    add_source(parser)
    server_for(open_environment(parser.parse_args())).run(transport="stdio")


if __name__ == "__main__":
    main()
