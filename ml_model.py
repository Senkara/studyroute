"""Compatibility entry point for studyroute.classification.ml_model."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("studyroute.classification.ml_model", run_name="__main__")
else:
    from studyroute.classification.ml_model import *  # Re-export the original public functions.
