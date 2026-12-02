"""Minimal stand-in for the four xformers pieces microsoft/BitNet gpu/model.py uses, written for ternary-grace's
benchmark because xformers 0.0.36 (the only aarch64 build) no longer ships fmha/rope_padded. Batch size 1 only.
Everything is graph-capturable (no host syncs). See the README for the comparison caveats."""
__version__ = "shim-0.1"
