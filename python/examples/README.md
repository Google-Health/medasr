# Local transcription example

`transcribe_local.py` runs MedASR on local audio files, on a GPU when one is
available and otherwise on the CPU, and writes one JSON object per file.

## Setup

1.  Accept the
    [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms)
    on the [model page](https://huggingface.co/google/medasr) and log in with
    `hf auth login`, or download the model to a local directory.
2.  Install the dependencies used by the notebooks:

    ```shell
    pip install torch scipy \
        git+https://github.com/huggingface/transformers.git@65dc261512cbdb1ee72b88ae5b222f2605aad8e5
    ```

    WAV files are read with SciPy. To read other formats (FLAC, MP3, ...),
    also install `librosa`.

## Usage

```shell
cd python
python -m examples.transcribe_local path/to/audio_dir --output hyp.jsonl
```

Options:

*   `--model`: Hugging Face model id (default `google/medasr`) or a local
    model directory.
*   `--device`: `auto` (default; CUDA if available), `cpu`, `cuda` or
    `cuda:N`.
*   `--chunk-length-s` / `--stride-length-s`: chunking for long audio,
    20 and 2 seconds by default as in the quick start notebook.
*   `--half-precision`: load weights in float16 on GPU to reduce memory use.

Audio is converted to mono and resampled to 16 kHz before inference.

Each output line looks like:

```json
{"id": "sample_1", "path": "audio/sample_1.wav", "hyp": "...", "audio_seconds": 12.5, "inference_seconds": 0.41, "real_time_factor": 0.0328}
```

`real_time_factor` is inference time divided by audio duration (lower is
faster), which is useful for comparing GPU and CPU runs. The first file
includes model warm-up time.

## Tests

The tests use a stand-in for the model, so they do not need weights, PyTorch
or a GPU:

```shell
cd python
python -m examples.transcribe_local_test
```
