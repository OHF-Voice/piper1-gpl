# 🌐 HTTP API

Install the necessary dependencies:

``` sh
python3 -m pip install 'piper-tts[http]'
```

Download a voice, for example:

``` sh
python3 -m piper_tts.download_voices en_US-lessac-medium
```

Run the web server:

``` sh
python3 -m piper_tts.http_server -m en_US-lessac-medium
```

This will start an HTTP server on port 5000 (use `--host` and `--port` to override).
If you have voices in a different directory, use `--data-dir <DIR>`
Some voices download extra models, like the g2pW model of Chinese voices, to the current directory; use `--extra-models-dir <DIR>` to keep them elsewhere.

## Web Interface

Open [http://localhost:5000](http://localhost:5000) in your browser to test the voice:
enter some text, click **Speak**, and listen to the result. The page also shows
information about the voice (name, language, number of speakers) and, for the most
recently synthesized utterance, the synthesis time along with the phonemes and their
audio alignments.

Under **Settings** you can change the length, noise, and noise W scales before
speaking, and pick a speaker for multi-speaker voices. The settings start at the
voice's defaults (or whatever the command line set), and **Reset to voice
defaults** puts them back.

The same information is available as JSON from the `/info` endpoint:

``` sh
curl localhost:5000/info
```

Alongside the voice name, language, and number of speakers, `/info` reports the
voice's `speakers` (each with an `id` and a `name`) and the `defaults` used when a
synthesis request leaves a setting out.

## Synthesizing Audio

Get WAV files via HTTP by posting to `/synthesize`:

``` sh
curl -X POST -H 'Content-Type: application/json' -d '{ "text": "This is a test." }' -o test.wav localhost:5000/synthesize
```

The JSON data fields are:

* `text` (required) - text to synthesize
* `voice` (optional) - name of voice to use; defaults to `-m <VOICE>`
* `speaker` (optional) - name of speaker for multi-speaker voices
* `speaker_id` (optional) - id of speaker for multi-speaker voices; overrides `speaker`
* `length_scale` (optional) - speaking speed; defaults to 1
* `noise_scale` (optional) - speaking variability
* `noise_w_scale` (optional) - phoneme width variability
* `sentence_silence` (optional) - seconds of silence between sentences; defaults to `--sentence-silence` (0)

Fields that are left out or `null` fall back to the matching command-line argument, and
then to the voice config. See `/info` for the defaults of the current voice.

Get the available voices with:

``` sh
curl localhost:5000/voices
```

Download a voice with `POST /download`, passing a JSON object with a `voice` name
and, optionally, `force_redownload: true`. The response is the name used for the
downloaded files. If the requested name is an alias for a renamed voice, the
response contains its current name. Use that returned name as the `voice` field
in subsequent `/synthesize` requests.

Check that the server is up with `GET /health`, which returns `{"status": "healthy"}`
without synthesizing anything or reading the data directories:

``` sh
curl localhost:5000/health
```
