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

"""Tests for the local transcription example. No model weights are needed."""

import contextlib
import io
import json
import os
from unittest import mock

from absl.testing import absltest
import numpy as np
from scipy.io import wavfile

from examples import transcribe_local


def _write_wav(path, samples, sample_rate=16000):
  wavfile.write(path, sample_rate, samples)
  return path


class LoadAudioTest(absltest.TestCase):

  def test_int16_stereo_is_mono_float(self):
    path = os.path.join(self.create_tempdir().full_path, 'a.wav')
    _write_wav(path, np.array([[-32768, 0], [16384, 16384]], np.int16))
    waveform = transcribe_local.load_audio(path)
    self.assertEqual(waveform.dtype, np.float32)
    np.testing.assert_allclose(waveform, [-0.5, 0.5], atol=1e-6)

  def test_uint8(self):
    path = os.path.join(self.create_tempdir().full_path, 'a.wav')
    _write_wav(path, np.array([0, 128, 192], np.uint8))
    np.testing.assert_allclose(
        transcribe_local.load_audio(path), [-1.0, 0.0, 0.5], atol=1e-6
    )

  def test_resamples_to_16k(self):
    path = os.path.join(self.create_tempdir().full_path, 'a.wav')
    t = np.arange(8000) / 8000
    _write_wav(path, np.sin(2 * np.pi * 440 * t).astype(np.float32), 8000)
    waveform = transcribe_local.load_audio(path)
    self.assertLen(waveform, 16000)
    self.assertLessEqual(np.max(np.abs(waveform)), 1.1)

  def test_non_wav_without_librosa(self):
    path = self.create_tempfile('a.mp3', content='x').full_path
    with mock.patch.dict('sys.modules', {'librosa': None}):
      with self.assertRaisesRegex(ValueError, 'librosa'):
        transcribe_local.load_audio(path)


class HelpersTest(absltest.TestCase):

  def test_collect_inputs(self):
    root = self.create_tempdir()
    root.create_file('b.wav')
    root.create_file('sub/a.flac')
    root.create_file('notes.txt')
    single = self.create_tempfile('c.wav').full_path
    paths = transcribe_local.collect_inputs([root.full_path, single])
    self.assertEqual(
        sorted(os.path.basename(p) for p in paths), ['a.flac', 'b.wav', 'c.wav']
    )

  def test_collect_inputs_missing(self):
    with self.assertRaises(FileNotFoundError):
      transcribe_local.collect_inputs(['does/not/exist.wav'])

  def test_clean_transcript(self):
    self.assertEqual(
        transcribe_local.clean_transcript(' no  acute {period}</s>'),
        'no acute {period}',
    )

  def test_select_device_explicit(self):
    self.assertEqual(transcribe_local.select_device('cuda:1'), 'cuda:1')

  def test_select_device_without_torch(self):
    with mock.patch.dict('sys.modules', {'torch': None}):
      self.assertEqual(transcribe_local.select_device('auto'), 'cpu')


class TranscribeTest(absltest.TestCase):

  def test_main_writes_jsonl(self):
    root = self.create_tempdir()
    _write_wav(
        os.path.join(root.full_path, 'synthetic_1.wav'),
        np.zeros(32000, np.int16),
    )
    calls = []

    def fake_run(waveform):
      calls.append(len(waveform))
      return {'text': 'no acute findings</s>'}

    out = io.StringIO()
    with mock.patch.object(
        transcribe_local, 'build_pipeline', return_value=fake_run
    ) as build, contextlib.redirect_stdout(out), contextlib.redirect_stderr(
        io.StringIO()
    ):
      transcribe_local.main([root.full_path, '--device', 'cpu'])
    build.assert_called_once_with('google/medasr', 'cpu', 20.0, 2.0, False)
    self.assertEqual(calls, [32000])
    record = json.loads(out.getvalue())
    self.assertEqual(record['id'], 'synthetic_1')
    self.assertEqual(record['hyp'], 'no acute findings')
    self.assertEqual(record['audio_seconds'], 2.0)


if __name__ == '__main__':
  absltest.main()
