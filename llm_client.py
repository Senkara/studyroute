"""Compatibility entry point for studyroute.llm.llm_client."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("studyroute.llm.llm_client", run_name="__main__")
else:
    from studyroute.llm.llm_client import *  # Re-export the original public functions.
