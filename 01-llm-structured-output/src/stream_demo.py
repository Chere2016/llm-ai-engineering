"""Stream an answer token by token in the terminal, like a chat app does.

    uv run python src/stream_demo.py                       # local Qwen3 4B
    uv run python src/stream_demo.py --model gemini-3.1-flash-lite "Explain overfitting in 3 sentences."

Without streaming, you see nothing until the whole answer is ready. With streaming, the first words appear
after a fraction of a second. The total time is the same; the wait *feels* much shorter.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm import LOCAL, Reply, stream


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question", nargs="?", default="Explain in about 80 words what a token is in an LLM.")
    parser.add_argument("--model", default=LOCAL)
    args = parser.parse_args()
    for piece in stream(args.model, [{"role": "user", "content": args.question}]):
        if isinstance(piece, Reply):  # the last item: the counts
            print(
                f"\n\n[{piece.model}] first token after {piece.first_token_seconds:.2f} s, "
                f"whole answer after {piece.seconds:.2f} s; "
                f"{piece.input_tokens} tokens in, {piece.output_tokens} tokens out, ${piece.cost:.6f}, "
                f"{piece.network_retries} network retries"
            )
        else:
            print(piece, end="", flush=True)  # flush: show each piece now, not when the line ends


if __name__ == "__main__":
    main()
