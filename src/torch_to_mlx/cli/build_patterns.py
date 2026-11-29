"""Prepare the pattern cache ahead of conversion."""

import argparse

from ..graph.patterns.build import build_patterns, cache_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", help="Pattern cache directory")
    args = parser.parse_args(argv)
    directory = cache_directory() if args.cache_dir is None else args.cache_dir
    patterns = build_patterns(directory)
    print(f"Prepared {len(patterns)} pattern graph(s) in {directory}")
