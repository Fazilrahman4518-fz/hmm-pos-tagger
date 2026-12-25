"""Dependency-free Hidden Markov Model POS tagger."""
from .model import HMMPOSTagger, load_corpus

__all__ = ["HMMPOSTagger", "load_corpus"]
