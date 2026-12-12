# MedASR evaluation helpers

`medasr_eval.py` is a small, dependency-free (standard library only) module
for scoring MedASR transcripts against references. It can be used from a
notebook or from the command line.

## Why

*   **One normalizer for references and hypotheses.** MedASR output may
    contain special tokens (`</s>`) and spoken-formatting tokens such as
    `{period}` or `{new paragraph}`. If these are not removed, every
    formatting token is scored as an extra word. Some training transcripts
    also contain malformed variants such as `{next para}graph}`
    ([#16](https://github.com/Google-Health/medasr/issues/16)); these are
    removed as well. In-word apostrophes are kept (`patient's`).
*   **Error breakdown.** Substitutions, deletions and insertions are reported
    separately, at word level (WER) or character level (CER). Character
    level is useful for languages that are not written with spaces.
*   **Targeted term recall.** Overall WER can improve while specific medical
    terms are still misrecognized
    ([#23](https://github.com/Google-Health/medasr/issues/23)). Given a list
    of terms (for example drug names), the tool reports, for each term, how
    many utterances contain it in the reference and in how many of those it
    was also recognized.

## Usage

Input is a JSON Lines file with a `ref` and a `hyp` field per line (any other
fields are ignored). The optional term list has one term per line; empty lines
and lines starting with `#` are ignored, and multi-word terms are supported.

```shell
cd python
python -m evaluation.medasr_eval \
    --input evaluation/testdata/synthetic_pairs.jsonl \
    --terms evaluation/testdata/synthetic_terms.txt
```

Output (abridged):

```json
{
  "utterances": 3,
  "unit": "word",
  "wer": 0.11538461538461539,
  "substitutions": 2,
  "deletions": 0,
  "insertions": 1,
  "reference_length": 26,
  "terms": [
    {"term": "metoprolol", "in_reference": 1, "recognized": 1, "recall": 1.0},
    {"term": "pneumothorax", "in_reference": 1, "recognized": 0, "recall": 0.0},
    ...
  ]
}
```

Options:

*   `--unit char` scores characters instead of words (CER).
*   `--keep-format-tokens` keeps `{period}`-style tokens as words, e.g. to
    evaluate a model that is expected to produce them.

From Python:

```python
from evaluation import medasr_eval

summary = medasr_eval.evaluate(
    [{"ref": "No pneumothorax.", "hyp": "no pneumo thorax {period}"}],
    terms=["pneumothorax"],
)
```

The example data in `testdata/` is synthetic and contains no patient
information.

## Tests

```shell
cd python
python -m evaluation.medasr_eval_test
```

The tests need only `absl-py`.
