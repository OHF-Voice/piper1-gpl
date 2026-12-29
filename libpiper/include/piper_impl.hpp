#ifndef PIPER_IMPL_H_
#define PIPER_IMPL_H_

#include "chinese_phonemizer.h"
#include "json.hpp"
#include "uni_algo.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

typedef char32_t Phoneme;
typedef int64_t PhonemeId;
typedef int64_t SpeakerId;
// Phoneme to ids, keyed by a single codepoint. This is the fast path used
// for the common single-codepoint lookup (integer comparison, no
// allocation), unchanged from before the diphthong fix.
typedef std::map<Phoneme, std::vector<PhonemeId>> PhonemeIdMap;
// Multi-codepoint phonemes (e.g. diphthongs such as "aɪ") to ids, keyed by
// the full phoneme. Kept separate so a multi-codepoint phoneme can never
// fold onto its first codepoint and corrupt a vowel's entry. Only consulted
// when a vowel cluster matches, so voices without diphthongs never touch
// this map.
typedef std::map<std::vector<Phoneme>, std::vector<PhonemeId>>
    MultiPhonemeIdMap;
typedef std::map<std::string, std::vector<PhonemeId>> PinyinIdMap;

const PhonemeId ID_PAD = 0; // interleaved
const PhonemeId ID_BOS = 1; // beginning of sentence
const PhonemeId ID_EOS = 2; // end of sentence

const Phoneme PHONEME_PAD = U'_';
const Phoneme PHONEME_BOS = U'^';
const Phoneme PHONEME_EOS = U'$';
const Phoneme PHONEME_SEPARATOR = 0;

const float DEFAULT_LENGTH_SCALE = 1.0F;
const float DEFAULT_NOISE_SCALE = 0.667F;
const float DEFAULT_NOISE_W_SCALE = 0.8F;

const int DEFAULT_HOP_LENGTH = 256;

// espeak
#define CLAUSE_INTONATION_FULL_STOP 0x00000000
#define CLAUSE_INTONATION_COMMA 0x00001000
#define CLAUSE_INTONATION_QUESTION 0x00002000
#define CLAUSE_INTONATION_EXCLAMATION 0x00003000

#define CLAUSE_TYPE_CLAUSE 0x00040000
#define CLAUSE_TYPE_SENTENCE 0x00080000

#define CLAUSE_PERIOD (40 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COMMA (20 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_QUESTION (40 | CLAUSE_INTONATION_QUESTION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_EXCLAMATION                                                     \
  (45 | CLAUSE_INTONATION_EXCLAMATION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COLON (30 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_SEMICOLON (30 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)

enum class PhonemeType {
  Invalid = 0,
  Text,
  Espeak,
  Pinyin,
  Japanese,
};

// The first entry is what an unknown value reads as
NLOHMANN_JSON_SERIALIZE_ENUM(PhonemeType,
                             {
                                 {PhonemeType::Invalid, nullptr},
                                 {PhonemeType::Espeak, "espeak"},
                                 {PhonemeType::Text, "text"},
                                 {PhonemeType::Pinyin, "pinyin"},
                                 {PhonemeType::Japanese, "japanese"},
                             })

namespace piper {
class JapanesePhonemizer;
}

struct piper_synthesizer {
  // From config JSON file
  std::string espeak_voice;
  int sample_rate;
  int num_speakers;
  PhonemeIdMap phoneme_id_map;
  // Multi-codepoint phonemes from the voice config (e.g. diphthongs).
  // Only consulted when a vowel cluster matches, so voices without
  // diphthongs never touch this map.
  MultiPhonemeIdMap multi_phoneme_id_map;
  // Known multi-codepoint phonemes (e.g. diphthongs) from the voice config.
  // Adjacent codepoints matching a cluster are merged into one phoneme
  // token before id lookup, mirroring Python's vowel_clusters handling.
  // Empty when the config does not define vowel_clusters.
  std::vector<std::vector<Phoneme>> vowel_clusters;
  PinyinIdMap pinyin_id_map;
  int hop_length = DEFAULT_HOP_LENGTH;
  PhonemeType phoneme_type = PhonemeType::Espeak;

  // Default synthesis settings for the voice
  float synth_length_scale = DEFAULT_LENGTH_SCALE;
  float synth_noise_scale = DEFAULT_NOISE_SCALE;
  float synth_noise_w_scale = DEFAULT_NOISE_W_SCALE;

  // onnx
  std::unique_ptr<Ort::Session> session;

  // Optional split model (<model>.encoder.onnx + <model>.decoder.onnx).
  // When present, the decoder runs in chunks so audio can be streamed
  // before the whole sentence is synthesized.
  std::unique_ptr<Ort::Session> encoder_session;
  std::unique_ptr<Ort::Session> decoder_session;
  // Element type of the decoder's latent ("z") input, queried from the
  // decoder session at creation time. Split fp32 voices expect FLOAT;
  // split fp16 voices expect FLOAT16, and the streaming path converts
  // each latent chunk to this type before feeding the decoder.
  ONNXTensorElementDataType stream_z_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<float> stream_z; // [channels x frames], row-major
  int64_t stream_z_channels = 0;
  int64_t stream_z_frames = 0;
  int64_t stream_z_pos = 0;
  // Pacing: chunk sizes adapt to the measured decoder speed so the next
  // chunk is ready before the audio already returned has been played.
  bool stream_started = false;
  std::chrono::steady_clock::time_point stream_start_time;
  double stream_audio_seconds = 0;
  double stream_seconds_per_frame = 0;
  Ort::AllocatorWithDefaultOptions session_allocator;
  Ort::SessionOptions session_options;
  Ort::Env session_env;

  // g2pw dict dir - for pinyin (zh-CN) - monophonic fallback only (Phase 1)
  // Full BERT disambiguation deferred; see PR 271 review
  std::string g2pw_model_dir;
  std::unique_ptr<piper::ChinesePhonemizer> chinese_phonemizer;

  // OpenJTalk dictionary dir - for Japanese. Resolved from the
  // openjtalk_dict_dir create option, <data_dir>/openjtalk, <data_dir>, or
  // <model_dir>/openjtalk. The pyopenjtalk-plus dictionary is required for
  // training parity; it is downloaded on demand, never bundled.
  std::string openjtalk_dict_dir;
  std::unique_ptr<piper::JapanesePhonemizer> japanese_phonemizer;

  // synthesize state
  std::queue<std::pair<std::vector<Phoneme>, std::vector<PhonemeId>>>
      phoneme_id_queue;
  std::vector<float> chunk_samples;
  std::vector<int> chunk_phoneme_ids;
  std::vector<Phoneme> chunk_phonemes;
  std::vector<int> chunk_alignments;
  float length_scale = DEFAULT_LENGTH_SCALE;
  float noise_scale = DEFAULT_NOISE_SCALE;
  float noise_w_scale = DEFAULT_NOISE_W_SCALE;
  SpeakerId speaker_id = 0;
};

#endif // PIPER_IMPL_H_
