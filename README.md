![Piper](etc/logo.png)

A fast and local neural text-to-speech engine that embeds [espeak-ng][] for phonemization.

Install with:

``` sh
pip install piper-tts
```

* 🎧 [Samples][samples]
* 💡 [Demo][demo]
* 🗣️ [Voices][voices]
* ⚖️ [Voice licensing][licensing]
* 💼 [Commercial use][commercial-use]
* 🖥️ [Command-line interface][cli]
* 🌐 [Web server][api-http]
* 🐍 [Python API][api-python]
* 🔧 [C/C++ API][libpiper]
* 🏋️ [Training new voices][training]
* 🛠️ [Building manually][building]

## Telemetry

Speech is synthesized on your machine, but Piper runs voices with [onnxruntime][], and its official packages report usage to Microsoft by default since version 1.29. To turn this off, set `ORT_DISABLE_TELEMETRY=1` in the environment before starting Piper, or before importing `piper_tts` in Python. See onnxruntime's [privacy page][onnxruntime-privacy] for what is collected.

---

## Looking for Maintainers

The Open Home Foundation is looking for maintainers for Piper! If you're interested, please send a message to voice@openhomefoundation.org

---

People/projects using Piper:

* [Home Assistant](https://github.com/home-assistant/addons/blob/master/piper/README.md)
* [NVDA - NonVisual Desktop Access](https://www.nvaccess.org/post/in-process-8th-may-2023/#voices)
* [Image Captioning for the Visually Impaired and Blind: A Recipe for Low-Resource Languages](https://www.techrxiv.org/articles/preprint/Image_Captioning_for_the_Visually_Impaired_and_Blind_A_Recipe_for_Low-Resource_Languages/22133894)
* [Video tutorial by Thorsten Müller](https://youtu.be/rjq5eZoWWSo)
* [Open Voice Operating System](https://github.com/OpenVoiceOS/ovos-tts-plugin-piper)
* [JetsonGPT](https://github.com/shahizat/jetsonGPT)
* [LocalAI](https://github.com/go-skynet/LocalAI)
* [Lernstick EDU / EXAM: reading clipboard content aloud with language detection](https://lernstick.ch/)
* [Natural Speech - A plugin for Runelite, an OSRS Client](https://github.com/phyce/rl-natural-speech)
* [mintPiper](https://github.com/evuraan/mintPiper)
* [Vim-Piper](https://github.com/wolandark/vim-piper)
* [POTaTOS](https://www.youtube.com/watch?v=Dz95q6XYjwY)
* [Narration Studio](https://github.com/phyce/Narration-Studio)
* [Basic TTS](https://basictts.com/) - Simple online text-to-speech converter.
* [QuickPiperAudiobook](https://github.com/C-Loftus/QuickPiperAudiobook/) - Create audiobooks from any text content in one command
* [Apple Piper App](https://github.com/piper-tts-apps/piper-app-apple) - Native iOS/macOS app for offline Piper text-to-speech.
* [asterisk-ai-voice-agent](https://github.com/ictinnovations/asterisk-ai-voice-agent) - Self-hosted AI voice agent for Asterisk phone calls, with Piper as the default local voice
* [piper-tts-server](https://github.com/ictinnovations/piper-tts-server) - Paced, streaming Piper output for real-time voice pipelines (Asterisk AudioSocket, RTP, WebSocket)
* [Tsubaki TTS Engine](https://github.com/MrHryhorii/SmartStack/tree/main/ONNX_Runner) - Local C#/.NET TTS server using Piper, with OpenVoice V2 voice cloning, real-time streaming, and an OpenAI-compatible API for Windows and Linux.
* [VocaRead](https://apps.apple.com/us/app/vocaread/id6757822401) - iOS ebook reader with offline Piper voices through sherpa-onnx.
* [ambivox](https://github.com/whispem/ambivox) - Self-hosted voice calls with live translation, speaking with Piper voices

Bindings to use Piper in programming languages other than Python and C/C++:

* Java: [Piper JNI](https://github.com/jvoice-project/piper-jni)

[![A library from the Open Home Foundation](https://www.openhomefoundation.org/badges/ohf-library.png)](https://www.openhomefoundation.org/)

<!-- Links -->
[espeak-ng]: https://github.com/espeak-ng/espeak-ng
[cli]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md
[api-http]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_HTTP.md
[api-python]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md
[training]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md
[building]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/BUILDING.md
[voices]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md
[licensing]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md
[commercial-use]: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md
[samples]: https://rhasspy.github.io/piper-samples
[demo]: https://rhasspy.github.io/piper-samples/demo.html
[libpiper]: https://github.com/OHF-Voice/piper1-gpl/tree/main/libpiper
[onnxruntime]: https://onnxruntime.ai/
[onnxruntime-privacy]: https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md
