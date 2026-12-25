"""A smoothed Hidden Markov Model part-of-speech tagger."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


TaggedSentence = list[tuple[str, str]]


def load_corpus(path: str | Path) -> list[TaggedSentence]:
    """Load a JSON corpus containing arrays of [token, tag] pairs."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("corpus must be a non-empty JSON array")
    corpus = []
    for sentence in raw:
        if not isinstance(sentence, list) or not sentence:
            raise ValueError("each sentence must be a non-empty array")
        corpus.append([(str(pair[0]), str(pair[1])) for pair in sentence])
    return corpus


class HMMPOSTagger:
    """Train tag transition/emission probabilities and decode with Viterbi."""

    def __init__(self, smoothing: float = 1.0) -> None:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self.tags: list[str] = []
        self.vocabulary: set[str] = set()
        self._start_counts: Counter[str] = Counter()
        self._tag_counts: Counter[str] = Counter()
        self._transition_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._emission_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._fitted = False

    def fit(self, corpus: list[TaggedSentence]) -> "HMMPOSTagger":
        if not corpus:
            raise ValueError("corpus cannot be empty")
        for sentence in corpus:
            if not sentence:
                continue
            self._start_counts[sentence[0][1]] += 1
            previous = None
            for token, tag in sentence:
                self.vocabulary.add(token)
                self._tag_counts[tag] += 1
                self._emission_counts[tag][token] += 1
                if previous is not None:
                    self._transition_counts[previous][tag] += 1
                previous = tag
        if not self._tag_counts:
            raise ValueError("corpus must contain tagged tokens")
        self.tags = sorted(self._tag_counts)
        self._fitted = True
        return self

    def _log_start(self, tag: str, sentence_count: int) -> float:
        return math.log((self._start_counts[tag] + self.smoothing) / (sentence_count + self.smoothing * len(self.tags)))

    def _log_transition(self, previous: str, current: str) -> float:
        denominator = self._tag_counts[previous] - 1 + self.smoothing * len(self.tags)
        return math.log((self._transition_counts[previous][current] + self.smoothing) / denominator)

    def _log_emission(self, tag: str, token: str) -> float:
        vocabulary_size = len(self.vocabulary) + 1
        denominator = self._tag_counts[tag] + self.smoothing * vocabulary_size
        return math.log((self._emission_counts[tag][token] + self.smoothing) / denominator)

    def predict(self, tokens: list[str]) -> list[str]:
        """Return the most likely tag sequence with the Viterbi algorithm."""
        if not self._fitted:
            raise RuntimeError("fit must be called before predict")
        if not tokens:
            raise ValueError("tokens cannot be empty")
        sentence_count = sum(self._start_counts.values())
        scores: dict[str, float] = {tag: self._log_start(tag, sentence_count) + self._log_emission(tag, tokens[0]) for tag in self.tags}
        paths = {tag: [tag] for tag in self.tags}
        for token in tokens[1:]:
            next_scores, next_paths = {}, {}
            for current in self.tags:
                previous = max(self.tags, key=lambda candidate: scores[candidate] + self._log_transition(candidate, current))
                next_scores[current] = scores[previous] + self._log_transition(previous, current) + self._log_emission(current, token)
                next_paths[current] = paths[previous] + [current]
            scores, paths = next_scores, next_paths
        return paths[max(self.tags, key=scores.__getitem__)]

    def accuracy(self, corpus: list[TaggedSentence]) -> float:
        if not corpus:
            raise ValueError("evaluation corpus cannot be empty")
        correct = total = 0
        for sentence in corpus:
            predicted = self.predict([token for token, _ in sentence])
            correct += sum(tag == expected for tag, (_, expected) in zip(predicted, sentence))
            total += len(sentence)
        return correct / total
