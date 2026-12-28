#ifndef WAVFILE_H_
#define WAVFILE_H_

#include "piper.h"
#include <cstddef>
#include <ostream>

void textToWavFile(piper_synthesizer *piper, piper_synthesize_options *options,
                   const char *string, std::ostream &stream,
                   bool seekable = false);

void writeRawPcm16(const float *samples, std::size_t count,
                   std::ostream &stream);
void textToRawStream(piper_synthesizer *piper,
                     piper_synthesize_options *options, const char *string,
                     std::ostream &stream);

#endif // WAVFILE_H_
