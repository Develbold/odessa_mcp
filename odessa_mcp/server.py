"""stdio entry point: advertise and serve the four short extraction tools.

stdout belongs to the MCP transport; every log line goes to stderr. Start the
server with ``python -m odessa_mcp.server`` (OpenCode ``type: "local"``, Claude
Code ``--transport stdio``) and drive ``disclose`` -> ``extract_start`` ->
``extract_status`` -> ``extract_result``. No single call blocks for the whole
crawl.
"""

from __future__ import annotations

import logging
import sys

from mcp.server import MCPServer

from odessa_mcp import __version__
from odessa_mcp.tools import ToolService

logger = logging.getLogger("odessa_mcp.server")


def build_server(service: ToolService | None = None) -> MCPServer:
    """Build the MCP server with the four short tools registered."""
    server = MCPServer(name="odessa-mcp", version=__version__)
    tools = service if service is not None else ToolService()

    @server.tool()
    async def disclose() -> str:
        """Read the odessa3.org robots.txt disclosure and open one run.

        Returns JSON ``{"disclosure", "run_id", "confirm_token"}``. No network
        request is made. Pass the returned run_id and confirm_token to
        extract_start.
        """
        return await tools.disclose()

    @server.tool()
    async def extract_start(
        given_name: str,
        surname: str,
        run_id: str,
        confirm_token: str,
    ) -> str:
        """Start one person's complete extraction after the gate is confirmed.

        Refuses with a structured error and makes no live request when the
        contact is missing/empty or the (run_id, confirm_token) binding is bad
        or already used. Returns at once with ``status == "running"``; poll
        extract_status until ``complete``.
        """
        return await tools.extract_start(given_name, surname, run_id, confirm_token)

    @server.tool()
    async def extract_status(run_id: str) -> str:
        """Report one run's persisted status and request count.

        Status is ``running``, ``complete``, ``failed``, ``interrupted``, or
        ``unknown``.
        """
        return await tools.extract_status(run_id)

    @server.tool()
    async def extract_result(run_id: str) -> str:
        """Return the completed run's flat sourced fact set.

        Each fact carries ``fact_id``, ``person_id``, ``field``, ``value``,
        ``document_url``, ``quotation``, and ``note``. A name nobody matched
        returns ``match_status == "no_match"``; an unfetchable collection keeps
        its name with status ``unfetchable``.
        """
        return await tools.extract_result(run_id)

    return server


def configure_logging() -> None:
    """Send server logs to stderr only; stdout stays reserved for MCP.

    ``odessa_tool`` runs in-process and owns module loggers that can interpolate
    person names; the crawl's own per-run logger is isolated and routed to the
    gitignored sidecar. Close the dependency boundary here so no third-party
    record can reach root (and thereby ``logging.lastResort``/stderr): the
    ``odessa``/``odessa_tool`` loggers get a NullHandler, an ERROR floor, and
    ``propagate = False``. Only the ``odessa_mcp`` logger emits to stderr.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    server_log = logging.getLogger("odessa_mcp")
    server_log.handlers.clear()
    server_log.addHandler(handler)
    server_log.setLevel(logging.INFO)
    server_log.propagate = False

    for name in (
        "odessa",
        "odessa_tool",
        "odessa_tool.graph",
        "odessa_tool.extraction",
    ):
        dependency_log = logging.getLogger(name)
        dependency_log.handlers.clear()
        dependency_log.addHandler(logging.NullHandler())
        dependency_log.setLevel(logging.ERROR)
        dependency_log.propagate = False


def main() -> None:
    """Run the server over stdio until the client disconnects."""
    configure_logging()
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
