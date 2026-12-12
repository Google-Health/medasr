# Copyright 2025 Google LLC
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

"""Tests for MedASR predictor."""

import base64
import io

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from scipy.io import wavfile

from serving import predictor


def _encode_wav(samples: np.ndarray, sample_rate: int = 16000) -> str:
  """Returns a base64 encoded WAV file containing the given samples."""
  buffer = io.BytesIO()
  wavfile.write(buffer, sample_rate, samples)
  return base64.b64encode(buffer.getvalue()).decode('utf-8')


class PredictorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          'testcase_name': 'not_base64',
          'audio_string': 'not_base64',
      },
      {
          'testcase_name': 'not_wav',
          'audio_string': base64.b64encode(b'not_wav').decode('utf-8'),
      },
  )
  def test_bad_file_loading_raises_error(self, audio_string: str):
    with self.assertRaises(ValueError):
      predictor.load_wav(audio_string)

  @parameterized.named_parameters(
      {
          'testcase_name': 'int16',
          'samples': np.array([-32768, -16384, 0, 16384, 32767], np.int16),
          'expected': [-1.0, -0.5, 0.0, 0.5, 32767 / 32768],
      },
      {
          'testcase_name': 'int32',
          'samples': np.array([-(2**31), 0, 2**30], np.int32),
          'expected': [-1.0, 0.0, 0.5],
      },
      {
          'testcase_name': 'uint8',
          'samples': np.array([0, 64, 128, 192, 255], np.uint8),
          'expected': [-1.0, -0.5, 0.0, 0.5, 127 / 128],
      },
      {
          'testcase_name': 'float32',
          'samples': np.array([-1.0, -0.25, 0.0, 0.75], np.float32),
          'expected': [-1.0, -0.25, 0.0, 0.75],
      },
  )
  def test_load_wav_normalizes_to_unit_range(self, samples, expected):
    waveform = predictor.load_wav(_encode_wav(samples))
    np.testing.assert_allclose(waveform, expected, rtol=0, atol=1e-7)
    self.assertLessEqual(np.max(np.abs(waveform)), 1.0)

  def test_load_wav_stereo_is_averaged_then_normalized(self):
    samples = np.array([[-32768, 0], [16384, 16384]], np.int16)
    waveform = predictor.load_wav(_encode_wav(samples))
    np.testing.assert_allclose(waveform, [-0.5, 0.5], rtol=0, atol=1e-7)

  def test_load_wav_wrong_sample_rate_raises_error(self):
    samples = np.zeros(8, np.int16)
    with self.assertRaisesRegex(ValueError, 'not 16000'):
      predictor.load_wav(_encode_wav(samples, sample_rate=8000))


if __name__ == '__main__':
  absltest.main()
