"""Command-line entry point. Load only the selected command's dependencies."""

import argparse
import sys
from importlib import import_module


COMMANDS = {
    "verify": "Compare an exported forward pass against PyTorch",
    "generate": "Generate text using MLX graphs",
    "export": "Save runnable MLX prefill and decode graphs",
    "benchmark": "Measure saved graphs or a native MLX-LM checkpoint",
    "build-patterns": "Incrementally prepare cached optimization pattern graphs",
}


def main(argv=None):
    """Dispatch the selected subcommand without importing unused command dependencies.

    Inputs:
        argv: Command-line argument strings excluding the executable name; None reads process
            arguments.

    Output:
        None: Runs the selected command; empty argv or top-level help prints usage and returns.
        Help/invalid arguments: argparse exits via SystemExit; failed execution propagates its
            error.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="torch-to-mlx", description="Convert PyTorch inference graphs for MLX on Metal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands\n" + "\n".join(f"  {name:<10} {help_text}" for name, help_text in COMMANDS.items()),
    )
    parser.add_argument("command", choices=COMMANDS)
    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    import_module(f".cli.{command.replace('-', '_')}", __package__).main(argv[1:])


if __name__ == "__main__":
    main()
