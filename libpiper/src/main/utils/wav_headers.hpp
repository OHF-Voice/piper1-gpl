#ifndef WAV_HEADERS_HPP
#define WAV_HEADERS_HPP

#include <cstdint>
#include <ostream>

void writeWavStreamHeader(std::ostream &stream, int sample_rate,
                          std::uint32_t data_bytes = 0x7ffff000);

#endif // WAV_HEADERS_HPP
