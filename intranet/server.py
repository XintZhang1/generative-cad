"""Create a site-owned Streamable HTTP MCP application bound to one design session."""

from .compiler import Rejection


def create_app(session, *, allowed_hosts=None, allowed_origins=()):
    from anyio.to_thread import run_sync
    from mcp.server.fastmcp import FastMCP
    from mcp.server.transport_security import TransportSecuritySettings

    security = None if allowed_hosts is None else TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=list(allowed_hosts), allowed_origins=list(allowed_origins))
    mcp = FastMCP("CAD engineering session", stateless_http=True, json_response=True, transport_security=security)

    @mcp.tool()
    def cad_capabilities() -> dict:
        """Read geometry operations and registered constraint solver capabilities."""
        return session.capabilities()

    @mcp.tool()
    async def cad_observe() -> dict:
        """Read committed solid measurements, symbol bindings and revision."""
        return await run_sync(session.observe)

    @mcp.tool()
    async def cad_next() -> dict:
        """Return the next visible instruction from the model's speculative batch."""
        return await run_sync(session.next)

    @mcp.tool()
    async def cad_accept(ticket: str) -> dict:
        """Compile and apply the one instruction identified by a current ticket."""
        return await run_sync(session.accept, ticket)

    @mcp.tool()
    async def cad_probe(body: str, xyz_symbols: list[str]) -> dict:
        """Classify a point in an existing solid using three symbolic metric coordinates."""
        try:
            return await run_sync(session.probe, body, xyz_symbols)
        except Rejection as exc:
            return {"status": "rejected", "code": exc.code, "detail": exc.detail}

    @mcp.tool()
    async def cad_edge_tolerances(body: str) -> dict:
        """Read native and working per-edge tolerances in metres, scoped to this body and revision."""
        try:
            return await run_sync(session.edge_tolerances, body)
        except Rejection as exc:
            return {"status": "rejected", "code": exc.code, "detail": exc.detail}

    @mcp.tool()
    async def cad_preview(actions: list[dict], revision: int) -> dict:
        """Compile and run a hypothetical batch against a revision; return native or solver evidence."""
        return await run_sync(session.preview, actions, revision)

    return mcp.streamable_http_app()
