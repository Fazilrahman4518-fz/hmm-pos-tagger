# HMM Part-of-Speech Tagger

## Overview

This project implements a smoothed Hidden Markov Model (HMM) part-of-speech tagger from scratch. It learns word-emission and tag-transition probabilities from a small tagged corpus, then uses Viterbi decoding to assign the most likely grammatical tag sequence to a new sentence.

## Problem statement

A natural-language pipeline benefits from knowing whether each word is a noun, verb, determiner, or another grammatical category. The tagger must use both the word identity and the surrounding tag sequence, including for words not seen during training.

## Objectives

- Train an HMM from tagged sentences.
- Estimate initial, transition, and emission probabilities.
- Decode the best tag sequence with the Viterbi algorithm.
- Handle unknown words through additive smoothing.
- Evaluate the model with token-level accuracy.

## Features

- JSON corpus loading and validation.
- Additive Laplace smoothing for unseen events.
- Log-probability Viterbi decoding.
- Command-line tagging of whitespace-separated text.
- Training accuracy evaluation and unit tests.

## Technology stack

Python 3.10+ and standard-library `json`, `argparse`, `math`, `collections`, and `unittest`. No external packages, API keys, or paid services are required.

## Project structure

```text
hmm_tagger/                 reusable NLP package
  model.py                  corpus loading, training, decoding, metrics
  cli.py                    command-line interface
  __init__.py               public exports
data/corpus.json            small tagged training corpus
tests/test_model.py         five unit tests
requirements.txt            dependency declaration
data/sample_input.txt      smoke-test command
```

## Installation

Use Python 3.10 or newer. The project has no runtime dependencies.

```bash
python -m venv .venv
. .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Execution

```bash
PYTHONPATH=. python -m hmm_tagger.cli --corpus data/corpus.json --text "the dog eats fish" --smoothing 1
```

## Input format

The corpus is a JSON array of sentences. Each sentence is an array of `[token, tag]` pairs. The CLI input sentence is whitespace-separated text.

Example:

```json
[
  [["the", "DET"], ["cat", "NOUN"], ["runs", "VERB"]]
]
```

## Sample output

```text
Training sentences: 5
Tokens: 4
Tags: the/DET dog/NOUN eats/VERB fish/NOUN
Training accuracy: 1.00
```

Small differences may occur if the corpus or smoothing value changes.

## Algorithmic intuition

An HMM assumes that the current tag depends primarily on the previous tag and that the observed word depends on its tag. It estimates:

```text
P(tag_1)                 initial tag probability
P(tag_i | tag_{i-1})     transition probability
P(word_i | tag_i)        emission probability
```

Viterbi dynamic programming finds the highest-probability tag path without enumerating every possible sequence. Additive smoothing adds a small count to unseen transitions and emissions so that an unknown event receives a finite log probability instead of stopping the search.

Token accuracy is calculated as correctly predicted tags divided by the total number of tagged tokens:

```text
accuracy = correct_tags / total_tags
```

## Testing

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

## Limitations

- The small corpus is not representative of real language variation.
- The first-order Markov assumption misses long-range context.
- Tags are learned from word-level observations without morphology or embeddings.
- Training and evaluation on the same tiny corpus overstate generalization.

## Future improvements

- Add a train/test split and a confusion matrix.
- Use suffix, capitalization, and punctuation features for unknown words.
- Support larger tagged corpora and configurable tag inventories.
- Compare HMM decoding with a CRF or neural sequence model.
- Add sentence tokenization and richer evaluation metrics.
