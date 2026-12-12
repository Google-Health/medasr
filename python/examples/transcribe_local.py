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

"""Transcribes local audio files with MedASR on a local GPU or CPU.

Example:

  python -m examples.transcribe_local recordings/ --output hyp.jsonl

Each output line is a JSON object with the file id, path, transcript and
timing. The model is loaded with the Hugging Face `transformers` pipeline from
either the Hugging Face Hub (`google/medasr`, requires accepting the Health AI
Developer Foundations terms and `hf auth login`) or a local directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = ('.wav', '.flac', '.mp3', '.ogg', '.m4a', '.webm')


def _pcm_to_float(waveform: np.ndarray) -> np.ndarray:
  """Converts WAV samples to float32 in [-1, 1]."""
  kind = waveform.dtype.kind
  if kind == 'f':
    return waveform.astype(np.float32)
  if kind == 'i':
    scale = -float(np.iinfo(waveform.dtype).min)
    return (waveform.astype(np.float64) / scale).astype(np.float32)
  if waveform.dtype == np.uint8:
    return ((waveform.astype(np.float64) - 128.0) / 128.0).astype(np.float32)
  raise ValueError(f'Unsupported WAV sample format: {waveform.dtype}.')


def resample(
    waveform: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE
) -> np.ndarray:
  """Resamples a mono waveform with a polyphase filter."""
  if orig_sr == target_sr:
    return waveform
  g = math.gcd(orig_sr, target_sr)
  return signal.resample_poly(waveform, target_sr // g, orig_sr // g).astype(
      np.float32
  )


def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
  """Loads an audio file as mono float32 at `target_sr`.

  WAV files are read with SciPy. Other formats need `librosa` (and its
  audio backend) to be installed.

  Args:
    path: Audio file path.
    target_sr: Output sample rate. MedASR expects 16 kHz.

  Returns:
    Mono waveform as float32 in [-1, 1].
  """
  if path.lower().endswith('.wav'):
    sr, waveform = wavfile.read(path)
    waveform = _pcm_to_float(waveform)
    if waveform.ndim > 1:
      waveform = waveform.mean(axis=1)
    return resample(waveform, sr, target_sr)
  try:
    import librosa  # pylint: disable=g-import-not-at-top
  except ImportError as exp:
    raise ValueError(
        f'{path}: only WAV is supported without librosa; '
        'install librosa to read other formats.'
    ) from exp
  waveform, _ = librosa.load(path, sr=target_sr, mono=True)
  return waveform.astype(np.float32)


def collect_inputs(inputs: Iterable[str]) -> list[str]:
  """Expands directories into the audio files they contain, sorted."""
  paths = []
  for item in inputs:
    if os.path.isdir(item):
      for root, _, files in os.walk(item):
        paths.extend(
            os.path.join(root, f)
            for f in files
            if f.lower().endswith(AUDIO_EXTENSIONS)
        )
    elif os.path.isfile(item):
      paths.append(item)
    else:
      raise FileNotFoundError(item)
  return sorted(paths)


def clean_transcript(text: str) -> str:
  """Removes end-of-sequence tokens and extra whitespace."""
  return ' '.join(text.replace('</s>', ' ').split())


def select_device(requested: str = 'auto') -> str:
  """Returns "cuda" when requested or available, otherwise "cpu"."""
  if requested != 'auto':
    return requested
  try:
    import torch  # pylint: disable=g-import-not-at-top
  except ImportError:
    return 'cpu'
  return 'cuda' if torch.cuda.is_available() else 'cpu'


def build_pipeline(
    model: str,
    device: str,
    chunk_length_s: float,
    stride_length_s: float,
    half_precision: bool = False,
) -> Callable[[np.ndarray], dict[str, Any]]:
  """Builds a transformers ASR pipeline for MedASR."""
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top

  dtype = torch.float16 if half_precision and device != 'cpu' else None
  pipe = transformers.pipeline(
      'automatic-speech-recognition',
      model=model,
      device=device,
      dtype=dtype,
  )

  def run(waveform: np.ndarray) -> dict[str, Any]:
    return pipe(
        {'raw': waveform, 'sampling_rate': SAMPLE_RATE},
        chunk_length_s=chunk_length_s,
        stride_length_s=stride_length_s,
    )

  return run


def transcribe(
    paths: Sequence[str],
    run: Callable[[np.ndarray], dict[str, Any]],
) -> Iterator[dict[str, Any]]:
  """Transcribes each file and yields one result record per file."""
  for path in paths:
    waveform = load_audio(path)
    start = time.perf_counter()
    result = run(waveform)
    elapsed = time.perf_counter() - start
    audio_seconds = len(waveform) / SAMPLE_RATE
    yield {
        'id': os.path.splitext(os.path.basename(path))[0],
        'path': path,
        'hyp': clean_transcript(result['text']),
        'audio_seconds': round(audio_seconds, 3),
        'inference_seconds': round(elapsed, 3),
        'real_time_factor': (
            round(elapsed / audio_seconds, 4) if audio_seconds else None
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  parser.add_argument('inputs', nargs='+', help='Audio files or directories.')
  parser.add_argument(
      '--model',
      default='google/medasr',
      help='Hugging Face model id or local model directory.',
  )
  parser.add_argument(
      '--device', default='auto', help='"auto", "cpu", "cuda" or "cuda:N".'
  )
  parser.add_argument('--chunk-length-s', type=float, default=20.0)
  parser.add_argument('--stride-length-s', type=float, default=2.0)
  parser.add_argument(
      '--half-precision',
      action='store_true',
      help='Load weights in float16 on GPU to reduce memory use.',
  )
  parser.add_argument(
      '--output', help='JSON Lines output file (default: stdout).'
  )
  args = parser.parse_args(argv)

  paths = collect_inputs(args.inputs)
  device = select_device(args.device)
  print(f'Transcribing {len(paths)} file(s) on {device}.', file=sys.stderr)
  run = build_pipeline(
      args.model,
      device,
      args.chunk_length_s,
      args.stride_length_s,
      args.half_precision,
  )
  out = open(args.output, 'w', encoding='utf-8') if args.output else sys.stdout
  try:
    for record in transcribe(paths, run):
      out.write(json.dumps(record, ensure_ascii=False) + '\n')
      out.flush()
  finally:
    if out is not sys.stdout:
      out.close()
  return 0


if __name__ == '__main__':
  sys.exit(main())
