"""Start the local DeepLens MCP server for a lens workspace."""

import argparse
import sys
from pathlib import Path


def main():
    """Parse local runtime settings and serve MCP over stdio."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="lens and artifact directory; defaults to the current directory",
    )
    parser.add_argument("--device", default="cpu", help="cpu or an available cuda:N")
    parser.add_argument(
        "--precision", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument(
        "--workspace-only",
        action="store_true",
        help="read lenses only inside the workspace, not temporary directories",
    )
    args = parser.parse_args()
    try:
        from .server import create_server
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"mcp", "mcp_types", "pydantic"}:
            parser.error(
                'Install the MCP extra first: python -m pip install -e ".[mcp]"'
            )
        raise
    try:
        server = create_server(
            args.workspace,
            args.device,
            args.precision,
            read_temporary_dirs=not args.workspace_only,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # Flush startup buffers before the SDK takes ownership of the protocol streams.
    sys.stderr.flush()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
