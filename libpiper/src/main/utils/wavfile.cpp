#include "wavfile.hpp"
#include "wav_headers.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>

void textToWavFile(piper_synthesizer *piper, piper_synthesize_options *options,
                   const char *string, std::ostream &stream, bool seekable) {
  if (piper_synthesize_start(piper, string, options) != PIPER_OK) {
    throw std::runtime_error("Could not start Piper synthesis");
  }

  const auto headerPosition = seekable ? stream.tellp() : std::streampos{};
  constexpr auto maxDataBytes = std::numeric_limits<std::uint32_t>::max() - 36;
  piper_audio_chunk chunk{};
  std::uint32_t dataBytes = 0;
  int sampleRate = 0;
  int status;
  do {
    status = piper_synthesize_next(piper, &chunk);
    if (status != PIPER_OK && status != PIPER_DONE) {
      throw std::runtime_error("Could not synthesize Piper audio");
    }
    if (chunk.num_samples > 0) {
      if (!sampleRate) {
        sampleRate = chunk.sample_rate;
        writeWavStreamHeader(stream, sampleRate);
      }
      const auto bytes =
          static_cast<std::uint64_t>(chunk.num_samples) * sizeof(float);
      if (seekable) {
        if (bytes > maxDataBytes - dataBytes) {
          throw std::runtime_error("Piper audio exceeds the WAV size limit");
        }
        dataBytes += static_cast<std::uint32_t>(bytes);
      }
      stream.write(reinterpret_cast<const char *>(chunk.samples),
                   static_cast<std::streamsize>(bytes));
    }
  } while (status != PIPER_DONE);

  if (seekable && dataBytes) {
    const auto end = stream.tellp();
    stream.seekp(headerPosition);
    writeWavStreamHeader(stream, sampleRate, dataBytes);
    stream.seekp(end);
  }
  if (!stream) {
    throw std::runtime_error("Could not write Piper audio");
  }
}
