# 🐍 Python API

Install with:

``` sh
pip install piper-tts
```

The Python package is `piper_tts`. Before 1.9.0 it was `piper`, which clashed with the unrelated [libratbag/piper](https://github.com/libratbag/piper) (#182). `import piper` and `python3 -m piper...` still work but are deprecated, and they will be removed in 2.0.

Download a voice, for example:

``` sh
python3 -m piper_tts.download_voices en_US-lessac-medium
```

Use `PiperVoice.synthesize_wav`:

``` python
import wave
from piper_tts import PiperVoice

voice = PiperVoice.load("/path/to/en_US-lessac-medium.onnx")
with wave.open("test.wav", "wb") as wav_file:
    voice.synthesize_wav("Welcome to the world of speech synthesis!", wav_file)
```

Adjust synthesis:

``` python
from piper_tts import SynthesisConfig

syn_config = SynthesisConfig(
    volume=0.5,  # half as loud
    length_scale=2.0,  # twice as slow
    noise_scale=1.0,  # more audio variation
    noise_w_scale=1.0,  # more speaking variation
    normalize_audio=False, # use raw audio from voice
    sentence_silence=0.5,  # half a second of silence between sentences
)

voice.synthesize_wav(..., syn_config=syn_config)
```

`sentence_silence` is used by `synthesize_wav` (like `--sentence-silence` on the command line). `PiperVoice.synthesize` below yields one chunk per sentence without silence, so add it between chunks yourself when streaming.

None of these values are checked. The ranges below are where voices usually sound right:

| Field | Default | Effect | Usual range |
|---|---|---|---|
| `speaker_id` | the voice's `default_speaker_id` (usually 0) | speaker of a multi-speaker voice | 0 to `num_speakers - 1` |
| `length_scale` | from the voice config, usually 1.0 | speaking speed: above 1 is slower, below 1 is faster | 0.5 to 2.0 |
| `noise_scale` | from the voice config, often 0.667 | variation in the sound of the voice | 0 to 1 |
| `noise_w_scale` | from the voice config, often 0.8 | variation in phoneme durations (rhythm) | 0 to 1 |
| `normalize_audio` | `True` | scale each sentence to full volume before applying `volume` | |
| `volume` | 1.0 | multiplier for the samples; above 1 can clip | 0 to 1 |
| `sentence_silence` | 0.0 | seconds of silence between sentences in `synthesize_wav` | 0 and up |

The voice config defaults come from the `inference` section of the voice's `.onnx.json` file.

To use CUDA for GPU acceleration:

``` python
voice = PiperVoice.load(..., use_cuda=True)
```

This requires the `onnxruntime-gpu` package to be installed.

To run on another device, choose it in the ONNX Runtime session options (onnxruntime 1.23 or later). For example, to prefer an NPU:

``` python
import onnxruntime

session_options = onnxruntime.SessionOptions()
session_options.set_provider_selection_policy(
    onnxruntime.OrtExecutionProviderDevicePolicy.PREFER_NPU
)
voice = PiperVoice.load(..., session_options=session_options)
```

ONNX Runtime can only use devices that it has an execution provider for. If your application installs one separately (for example from OpenVINO or Windows ML), register it with `onnxruntime.register_execution_provider_library` first. The policy is a preference, so the voice still runs on the CPU if there is no NPU. To pick an exact device, use `session_options.add_provider_for_devices` with devices from `onnxruntime.get_ep_devices()` instead.

Use either `use_cuda=True` or session options that choose a device. `PiperVoice.load` raises a `ValueError` if you pass both.

For streaming, use `PiperVoice.synthesize`. It yields one `AudioChunk` per sentence as soon as that sentence is ready:

``` python
import wave
from piper_tts import PiperVoice

voice = PiperVoice.load("/path/to/en_US-lessac-medium.onnx")

with wave.open("test.wav", "wb") as wav_file:
    for i, chunk in enumerate(voice.synthesize("First sentence. Second sentence.")):
        if i == 0:
            wav_file.setframerate(chunk.sample_rate)
            wav_file.setsampwidth(chunk.sample_width)
            wav_file.setnchannels(chunk.sample_channels)

        wav_file.writeframes(chunk.audio_int16_bytes)
```

Replace the WAV file with whatever plays or sends the audio. Each chunk has:

* `sample_rate`, `sample_width` (bytes, 2) and `sample_channels` (1)
* `audio_int16_bytes` - 16-bit PCM samples
* `audio_float_array` - the same samples as a numpy float32 array in [-1, 1]
* `phonemes` and `phoneme_ids` - what was spoken
