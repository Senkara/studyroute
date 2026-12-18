"""Compatibility entry point for studyroute.retrieval.rag_pipeline."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("studyroute.retrieval.rag_pipeline", run_name="__main__")
else:
    from studyroute.retrieval.rag_pipeline import *  # Re-export the original public functions.
