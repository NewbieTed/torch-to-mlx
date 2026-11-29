"""Capture PyTorch graphs, recognize computations, and execute MLX replacements.

Pattern graphs are prepared before optimization. Model graphs then pass through
canonicalization, fusion, operator coverage checks, and MLX parameter binding.
"""
