# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for server_gunicorn model origin and HF_TOKEN resolution."""

import os
from unittest import mock

from absl.testing import absltest

from serving import server_gunicorn


class ServerGunicornModelOriginTest(absltest.TestCase):

  def test_main_uses_model_id_and_hf_token_when_model_files_unset(self):
    env = {
        'AIP_HTTP_PORT': '8080',
        'MODEL_REST_PORT': '8600',
        'MODEL_ID': 'google/medasr',
        'HF_TOKEN': 'hf_test_token',
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(server_gunicorn.predictor, 'MedASRPredictor') as mock_pred,
        mock.patch.object(server_gunicorn.server_gunicorn, 'PredictionApplication') as mock_app,
        mock.patch.object(server_gunicorn.inline_prediction_executor, 'InlinePredictionExecutor'),
        mock.patch.object(server_gunicorn.server_health_check, 'TritonServerHealthCheck'),
    ):
      server_gunicorn.main(['server_gunicorn.py'])

    mock_pred.assert_called_once_with(
        model_source='google/medasr',
        token='hf_test_token',
    )
    mock_app.return_value.run.assert_called_once()

  def test_main_prefers_model_files_over_model_id(self):
    env = {
        'AIP_HTTP_PORT': '8080',
        'MODEL_REST_PORT': '8600',
        'AIP_STORAGE_URI': 'gs://bucket/model',
        'MODEL_FILES': '/model_files',
        'MODEL_ID': 'google/medasr',
        'HF_TOKEN': 'hf_test_token',
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(server_gunicorn.predictor, 'MedASRPredictor') as mock_pred,
        mock.patch.object(server_gunicorn.server_gunicorn, 'PredictionApplication'),
        mock.patch.object(server_gunicorn.inline_prediction_executor, 'InlinePredictionExecutor'),
        mock.patch.object(server_gunicorn.server_health_check, 'TritonServerHealthCheck'),
    ):
      server_gunicorn.main(['server_gunicorn.py'])

    mock_pred.assert_called_once_with(
        model_source='/model_files',
        token=None,
    )

  def test_main_raises_when_no_model_origin_configured(self):
    env = {
        'AIP_HTTP_PORT': '8080',
        'MODEL_REST_PORT': '8600',
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(server_gunicorn.server_health_check, 'TritonServerHealthCheck'),
    ):
      with self.assertRaisesRegex(ValueError, 'MODEL_ID or AIP_STORAGE_URI'):
        server_gunicorn.main(['server_gunicorn.py'])


if __name__ == '__main__':
  absltest.main()
