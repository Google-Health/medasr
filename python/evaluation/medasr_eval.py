# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dependency-free evaluation helpers for MedASR transcripts.

Provides:
  * `normalize`: one text normalizer shared by references and hypotheses,
    which also removes MedASR's spoken-formatting tokens such as `{period}`
    (including malformed variants like `{next para}graph}`, see issue #16).
  * `error_counts`: substitution / deletion / insertion counts from a
    Levenshtein alignment, at word or character level.
  * `term_recall`: for a user supplied list of terms (e.g. drug names),
    how often a term that occurs in the reference is also found in the
    hypothesis. Overall WER can improve while targeted terms stay wrong
    (see issue #23), so it is useful to report both.

Command line usage (JSON Lines input with "ref" and "hyp" fields):

  python -m evaluation.medasr_eval --input pairs.jsonl [--terms terms.txt]
      [--unit word|char] [--keep-format-tokens]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import dataclasses
import json
import re
import sys
from typing import Any

# Special tokens that can appear in decoded output.
_SPECIAL_TOKENS = ('</s>', '<s>', '<epsilon>', '<pad>', '<unk>')

# A spoken-formatting token such as `{period}` or `{new paragraph}`, plus any
# malformed tail fragments ending in `}`, e.g. `{next para}graph}` or
# `{next} para}graph}` (see issue #16).
_FORMAT_TOKEN_RE = re.compile(r'\{[^{}]*\}(?:\s*[^\s{}]+\})*')

# Everything that is not a word character or an apostrophe becomes a space.
# `\w` is Unicode aware, so non-Latin scripts (e.g. CJK) are kept.
_NON_WORD_RE = re.compile(r"[^\w']+|_+")

# Apostrophes that do not sit between two word characters.
_STRAY_APOSTROPHE_RE = re.compile(r"(?<!\w)'|'(?!\w)")


def normalize(text: str | None, *, keep_format_tokens: bool = False) -> str:
  """Normalizes a reference or hypothesis transcript for scoring.

  Lowercases (casefolds) the text, drops special tokens, removes spoken
  formatting tokens (unless `keep_format_tokens`), replaces punctuation with
  spaces while keeping in-word apostrophes (`patient's`), and collapses
  whitespace.

  Args:
    text: Transcript to normalize. `None` is treated as empty.
    keep_format_tokens: If True, `{period}`-style tokens are kept as plain
      words (braces removed) instead of being dropped.

  Returns:
    The normalized transcript.
  """
  if not text:
    return ''
  text = text.casefold()
  for token in _SPECIAL_TOKENS:
    text = text.replace(token, ' ')
  if not keep_format_tokens:
    text = _FORMAT_TOKEN_RE.sub(' ', text)
  text = _NON_WORD_RE.sub(' ', text)
  text = _STRAY_APOSTROPHE_RE.sub(' ', text)
  return ' '.join(text.split())


def tokenize(text: str, unit: str = 'word') -> list[str]:
  """Splits normalized text into words, or into characters without spaces."""
  if unit == 'word':
    return text.split()
  if unit == 'char':
    return [c for c in text if not c.isspace()]
  raise ValueError(f'Unknown unit: {unit!r}. Expected "word" or "char".')


@dataclasses.dataclass(frozen=True)
class ErrorCounts:
  """Edit operation counts between a reference and a hypothesis."""

  substitutions: int = 0
  deletions: int = 0
  insertions: int = 0
  reference_length: int = 0

  @property
  def errors(self) -> int:
    return self.substitutions + self.deletions + self.insertions

  @property
  def error_rate(self) -> float:
    """WER or CER. Defined as 0 for an empty reference and hypothesis."""
    if self.reference_length == 0:
      return 0.0 if self.errors == 0 else float('inf')
    return self.errors / self.reference_length

  def __add__(self, other: ErrorCounts) -> ErrorCounts:
    return ErrorCounts(
        self.substitutions + other.substitutions,
        self.deletions + other.deletions,
        self.insertions + other.insertions,
        self.reference_length + other.reference_length,
    )


def error_counts(ref: Sequence[str], hyp: Sequence[str]) -> ErrorCounts:
  """Aligns two token sequences and counts edit operations.

  Uses a standard Levenshtein alignment with unit costs. When several
  alignments have the same number of errors, the diagonal move (match or
  substitution) is preferred, which gives the usual S/D/I breakdown.

  Args:
    ref: Reference tokens.
    hyp: Hypothesis tokens.

  Returns:
    The substitution, deletion and insertion counts.
  """
  n, m = len(ref), len(hyp)
  # Each cell holds (errors, substitutions, deletions, insertions).
  prev = [(j, 0, 0, j) for j in range(m + 1)]
  for i in range(1, n + 1):
    cur = [(i, 0, i, 0)] + [None] * m
    for j in range(1, m + 1):
      if ref[i - 1] == hyp[j - 1]:
        diag = prev[j - 1]
      else:
        e, s, d, ins = prev[j - 1]
        diag = (e + 1, s + 1, d, ins)
      e, s, d, ins = prev[j]
      up = (e + 1, s, d + 1, ins)
      e, s, d, ins = cur[j - 1]
      left = (e + 1, s, d, ins + 1)
      # Fewest errors wins; on ties prefer the diagonal (match/substitution).
      best = diag
      for cand in (up, left):
        if cand[0] < best[0]:
          best = cand
      cur[j] = best
    prev = cur
  _, s, d, ins = prev[m]
  return ErrorCounts(s, d, ins, n)


def _contains_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
  k = len(phrase)
  if k == 0:
    return False
  return any(
      list(tokens[i : i + k]) == list(phrase)
      for i in range(len(tokens) - k + 1)
  )


@dataclasses.dataclass(frozen=True)
class TermRecall:
  """Recall of a single term over a set of utterances."""

  term: str
  in_reference: int
  recognized: int

  @property
  def recall(self) -> float | None:
    if self.in_reference == 0:
      return None
    return self.recognized / self.in_reference


def term_recall(
    pairs: Iterable[tuple[str, str]],
    terms: Iterable[str],
    unit: str = 'word',
) -> list[TermRecall]:
  """Computes per-term recall over normalized (reference, hypothesis) pairs.

  A term counts once per utterance: `in_reference` is the number of
  utterances whose reference contains the term, and `recognized` is how many
  of those also contain it in the hypothesis. Matching is on whole token
  boundaries after normalization, so multi-word terms are supported.

  Args:
    pairs: Normalized (reference, hypothesis) transcripts.
    terms: Terms to track. They are normalized the same way as transcripts.
    unit: "word" or "char"; must match how the transcripts are scored.

  Returns:
    One `TermRecall` per distinct normalized term, in input order.
  """
  normalized_terms = []
  for term in terms:
    norm = normalize(term)
    if norm and norm not in normalized_terms:
      normalized_terms.append(norm)
  tokenized_pairs = [(tokenize(r, unit), tokenize(h, unit)) for r, h in pairs]
  results = []
  for term in normalized_terms:
    phrase = tokenize(term, unit)
    in_ref = recognized = 0
    for ref_tokens, hyp_tokens in tokenized_pairs:
      if _contains_phrase(ref_tokens, phrase):
        in_ref += 1
        if _contains_phrase(hyp_tokens, phrase):
          recognized += 1
    results.append(TermRecall(term, in_ref, recognized))
  return results


def evaluate(
    records: Iterable[dict[str, Any]],
    terms: Iterable[str] = (),
    unit: str = 'word',
    keep_format_tokens: bool = False,
) -> dict[str, Any]:
  """Scores records with "ref" and "hyp" fields and returns a summary dict."""
  total = ErrorCounts()
  pairs = []
  for record in records:
    ref = normalize(record['ref'], keep_format_tokens=keep_format_tokens)
    hyp = normalize(record['hyp'], keep_format_tokens=keep_format_tokens)
    pairs.append((ref, hyp))
    total += error_counts(tokenize(ref, unit), tokenize(hyp, unit))
  metric = 'wer' if unit == 'word' else 'cer'
  summary = {
      'utterances': len(pairs),
      'unit': unit,
      metric: total.error_rate,
      'substitutions': total.substitutions,
      'deletions': total.deletions,
      'insertions': total.insertions,
      'reference_length': total.reference_length,
  }
  terms = list(terms)
  if terms:
    summary['terms'] = [
        {
            'term': t.term,
            'in_reference': t.in_reference,
            'recognized': t.recognized,
            'recall': t.recall,
        }
        for t in term_recall(pairs, terms, unit)
    ]
  return summary


def _read_jsonl(path: str) -> list[dict[str, Any]]:
  records = []
  with open(path, encoding='utf-8') as f:
    for line_number, line in enumerate(f, 1):
      line = line.strip()
      if not line:
        continue
      record = json.loads(line)
      if 'ref' not in record or 'hyp' not in record:
        raise ValueError(f'{path}:{line_number}: missing "ref" or "hyp".')
      records.append(record)
  return records


def _read_terms(path: str) -> list[str]:
  with open(path, encoding='utf-8') as f:
    return [
        line.strip()
        for line in f
        if line.strip() and not line.lstrip().startswith('#')
    ]


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  parser.add_argument(
      '--input', required=True, help='JSON Lines file with "ref" and "hyp".'
  )
  parser.add_argument(
      '--terms', help='Optional text file with one term per line.'
  )
  parser.add_argument('--unit', choices=('word', 'char'), default='word')
  parser.add_argument(
      '--keep-format-tokens',
      action='store_true',
      help='Score {period}-style tokens as words instead of dropping them.',
  )
  args = parser.parse_args(argv)
  summary = evaluate(
      _read_jsonl(args.input),
      _read_terms(args.terms) if args.terms else (),
      unit=args.unit,
      keep_format_tokens=args.keep_format_tokens,
  )
  json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
  sys.stdout.write('\n')
  return 0


if __name__ == '__main__':
  sys.exit(main())
