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

"""Tests for MedASR evaluation helpers."""

import contextlib
import io
import json
import os

from absl.testing import absltest
from absl.testing import parameterized

from evaluation import medasr_eval

_TESTDATA = os.path.join(os.path.dirname(__file__), 'testdata')


class NormalizeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('lowercase_and_punctuation', 'Heart: normal, rate 72.', 'heart normal rate 72'),
      ('special_tokens', 'stable</s>', 'stable'),
      ('format_tokens', 'stable {period} next {new paragraph}', 'stable next'),
      ('malformed_format_token', 'end {next para}graph} start', 'end start'),
      ('malformed_format_token_2', 'end {next} para}graph} start', 'end start'),
      ('keeps_inner_apostrophe', "Patient's chart", "patient's chart"),
      ('drops_quote_apostrophes', "'quoted' word", 'quoted word'),
      ('underscore', 'a_b', 'a b'),
      ('non_latin_script_kept', '胸部 X 光：正常。', '胸部 x 光 正常'),
      ('none', None, ''),
  )
  def test_normalize(self, text, expected):
    self.assertEqual(medasr_eval.normalize(text), expected)

  def test_keep_format_tokens(self):
    self.assertEqual(
        medasr_eval.normalize('stable {period}', keep_format_tokens=True),
        'stable period',
    )

  def test_reference_and_hypothesis_styles_match(self):
    ref = "Patient's BP is 120/80."
    hyp = "patient's bp is 120 80 {period}</s>"
    self.assertEqual(medasr_eval.normalize(ref), medasr_eval.normalize(hyp))


class ErrorCountsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('identical', 'a b c', 'a b c', (0, 0, 0, 3)),
      ('substitution', 'a b c', 'a x c', (1, 0, 0, 3)),
      ('deletion', 'a b c', 'a c', (0, 1, 0, 3)),
      ('insertion', 'a b c', 'a b x c', (0, 0, 1, 3)),
      ('split_word', 'no pneumothorax', 'no pneumo thorax', (1, 0, 1, 2)),
      ('empty_hyp', 'a b', '', (0, 2, 0, 2)),
      ('empty_ref', '', 'a', (0, 0, 1, 0)),
  )
  def test_word_counts(self, ref, hyp, expected):
    counts = medasr_eval.error_counts(ref.split(), hyp.split())
    self.assertEqual(
        (counts.substitutions, counts.deletions, counts.insertions,
         counts.reference_length),
        expected,
    )

  def test_error_rate(self):
    counts = medasr_eval.error_counts('a b c d'.split(), 'a x c'.split())
    self.assertEqual(counts.errors, 2)
    self.assertAlmostEqual(counts.error_rate, 0.5)

  def test_empty_rates(self):
    self.assertEqual(medasr_eval.ErrorCounts().error_rate, 0.0)
    self.assertEqual(
        medasr_eval.error_counts([], ['a']).error_rate, float('inf')
    )

  def test_char_unit(self):
    ref = medasr_eval.tokenize('胸部 正常', 'char')
    hyp = medasr_eval.tokenize('胸布正常', 'char')
    self.assertEqual(ref, ['胸', '部', '正', '常'])
    counts = medasr_eval.error_counts(ref, hyp)
    self.assertEqual(counts.substitutions, 1)
    self.assertAlmostEqual(counts.error_rate, 0.25)

  def test_unknown_unit(self):
    with self.assertRaises(ValueError):
      medasr_eval.tokenize('a', 'phoneme')


class TermRecallTest(absltest.TestCase):

  def test_term_recall(self):
    pairs = [
        ('start dexamethasone today', 'start dexamet today'),
        ('dexamethasone was held', 'dexamethasone was held'),
        ('small pleural effusion', 'small pleural effusion'),
        ('no effusion', 'no effusion'),
    ]
    results = medasr_eval.term_recall(
        pairs, ['Dexamethasone', 'pleural effusion', 'heparin', 'dexamethasone']
    )
    self.assertEqual(
        [(r.term, r.in_reference, r.recognized, r.recall) for r in results],
        [
            ('dexamethasone', 2, 1, 0.5),
            ('pleural effusion', 1, 1, 1.0),
            ('heparin', 0, 0, None),
        ],
    )

  def test_term_must_match_whole_tokens(self):
    results = medasr_eval.term_recall([('effusions', 'effusions')], ['effusion'])
    self.assertEqual(results[0].in_reference, 0)


class EndToEndTest(absltest.TestCase):

  def test_cli_on_synthetic_data(self):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      medasr_eval.main([
          '--input', os.path.join(_TESTDATA, 'synthetic_pairs.jsonl'),
          '--terms', os.path.join(_TESTDATA, 'synthetic_terms.txt'),
      ])
    summary = json.loads(out.getvalue())
    self.assertEqual(summary['utterances'], 3)
    # Errors: pneumothorax -> "pneumo thorax" (1 sub + 1 ins) and
    # dexamethasone -> dexamet (1 sub). Format tokens are not counted.
    self.assertEqual(
        (summary['substitutions'], summary['deletions'], summary['insertions']),
        (2, 0, 1),
    )
    self.assertEqual(summary['reference_length'], 26)
    self.assertAlmostEqual(summary['wer'], 3 / 26)
    recalls = {t['term']: t['recall'] for t in summary['terms']}
    self.assertEqual(
        recalls,
        {
            'metoprolol': 1.0,
            'pneumothorax': 0.0,
            'pleural effusion': 1.0,
            'dexamethasone': 0.0,
        },
    )

  def test_format_tokens_inflate_wer_when_kept(self):
    records = [{'ref': 'stable.', 'hyp': 'stable {period}'}]
    self.assertEqual(medasr_eval.evaluate(records)['wer'], 0.0)
    self.assertEqual(
        medasr_eval.evaluate(records, keep_format_tokens=True)['wer'], 1.0
    )

  def test_missing_field_raises(self):
    path = self.create_tempfile(content='{"ref": "a"}\n').full_path
    with self.assertRaises(ValueError):
      medasr_eval.main(['--input', path])


if __name__ == '__main__':
  absltest.main()
