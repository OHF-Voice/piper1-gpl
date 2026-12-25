#include "wavfile.hpp"
#include "wav_headers.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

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

void writeRawPcm16(const float *samples, std::size_t count,
                   std::ostream &stream) {
  constexpr float maxPcmValue = 32767.0F;
  constexpr unsigned int lowByteMask = 0xff;
  constexpr unsigned int bitsPerByte = 8;
  if (count == 0) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  bytes.reserve(count * sizeof(std::int16_t));
  for (std::size_t i = 0; i < count; ++i) {
    // Match the Python CLI's scaling/clipping (and avoid casting NaN to int).
    const float sample = std::isnan(samples[i]) ? 0.0F : samples[i];
    const auto pcm = static_cast<std::int16_t>(std::clamp(sample, -1.0F, 1.0F) *
                                               maxPcmValue);
    const auto bits = static_cast<std::uint16_t>(pcm);
    bytes.push_back(static_cast<std::uint8_t>(bits & lowByteMask));
    bytes.push_back(static_cast<std::uint8_t>(bits >> bitsPerByte));
  }
  stream.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

void textToRawStream(piper_synthesizer *piper,
                     piper_synthesize_options *options, const char *string,
                     std::ostream &stream) {
  if (piper_synthesize_start(piper, string, options) != PIPER_OK) {
    throw std::runtime_error("Could not start Piper synthesis");
  }
  piper_audio_chunk chunk{};
  int status;
  do {
    status = piper_synthesize_next(piper, &chunk);
    if (status != PIPER_OK && status != PIPER_DONE) {
      throw std::runtime_error("Could not synthesize Piper audio");
    }
    if (chunk.num_samples > 0) {
      writeRawPcm16(chunk.samples, chunk.num_samples, stream);
      // A reader on a pipe needs the chunk before synthesis of the next one.
      stream.flush();
    }
    if (!stream) {
      throw std::runtime_error("Could not write Piper audio");
    }
  } while (status != PIPER_DONE);
}
