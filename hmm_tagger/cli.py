"""Command-line interface for the HMM POS tagger."""
from __future__ import annotations

import argparse
from .model import HMMPOSTagger, load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Tag a sentence with a Hidden Markov Model")
    parser.add_argument("--corpus", required=True, help="JSON tagged corpus")
    parser.add_argument("--text", required=True, help="Whitespace-separated sentence")
    parser.add_argument("--smoothing", type=float, default=1.0)
    args = parser.parse_args()
    corpus = load_corpus(args.corpus)
    model = HMMPOSTagger(args.smoothing).fit(corpus)
    tokens = args.text.split()
    tags = model.predict(tokens)
    print(f"Training sentences: {len(corpus)}")
    print(f"Tokens: {len(tokens)}")
    print("Tags: " + " ".join(f"{token}/{tag}" for token, tag in zip(tokens, tags)))
    print(f"Training accuracy: {model.accuracy(corpus):.2f}")


if __name__ == "__main__":
    main()
