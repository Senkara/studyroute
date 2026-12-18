"""Compatibility entry point for studyroute.mcp.mcp_server."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("studyroute.mcp.mcp_server", run_name="__main__")
else:
    from studyroute.mcp.mcp_server import *  # Re-export the original public functions.
