"""Generate text by capturing and lowering autoregressive model graphs."""

import argparse

from transformers import AutoTokenizer

from ..conversion.generation import generate_greedy
from ..models.qwen2 import MODEL_ID, MODEL_REVISION, TOKEN_IDS, load_model


def main(argv=None):
    """Generate text or tiny-model tokens using the requested inference options.

    Inputs:
        argv: Command-line argument strings excluding the executable name; None reads process
            arguments.

    Output:
        None: Prints generated IDs, optional decoded text, stop reason, and comparison results.
        Help/invalid arguments: argparse exits via SystemExit; failed execution propagates its
            error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="User message, or literal text with --raw-prompt")
    parser.add_argument("--raw-prompt", action="store_true", help="Omit the instruct chat template")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--context-length", type=int, help="Fixed capacity, including prompt and output")
    parser.add_argument("--compare", action="store_true", help="Check every step against PyTorch CPU")
    parser.add_argument("--no-cache", action="store_true", help="Recompute the full context each step")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--tiny-random", action="store_true", help="Use fixed token IDs and a tiny model")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.tiny_random and (args.prompt is not None or args.raw_prompt):
        parser.error("--tiny-random uses fixed token IDs; omit --prompt and --raw-prompt")
    model = load_model(tiny_random=args.tiny_random, local_files_only=args.local_files_only)
    tokenizer = None
    if args.tiny_random:
        prompt_ids = list(TOKEN_IDS)
        eos = ()
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        prompt = args.prompt if args.prompt is not None else "What is the capital of France?"
        prompt_ids = (
            tokenizer.encode(prompt, add_special_tokens=False)
            if args.raw_prompt else tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                return_dict=False,
            )
        )
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = () if tokenizer.eos_token_id is None else tokenizer.eos_token_id
    print(f"Prompt tokens: {len(prompt_ids)}; new token limit: {args.max_new_tokens}", flush=True)
    try:
        result = generate_greedy(
            model, prompt_ids, max_new_tokens=args.max_new_tokens,
            context_length=args.context_length, eos_token_ids=eos, compare=args.compare,
            use_cache=not args.no_cache,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Generated token IDs: {result.token_ids}")
    if tokenizer is not None:
        print(f"Response: {tokenizer.decode(result.token_ids, skip_special_tokens=True)}")
    print(f"Stop reason: {result.stop_reason}")
    if args.compare:
        print(f"All {len(result.token_ids)} generated tokens matched PyTorch CPU")
        print(f"Max absolute next-token logits error: {result.max_logit_error:.6g}")


if __name__ == "__main__":
    main()
