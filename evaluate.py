"""Compatibility entry point for studyroute.evaluation.evaluate."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("studyroute.evaluation.evaluate", run_name="__main__")
else:
    from studyroute.evaluation.evaluate import *  # Re-export the original public functions.
