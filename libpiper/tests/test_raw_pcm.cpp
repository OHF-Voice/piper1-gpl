#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <string>

#include "utils/wavfile.hpp"

TEST(RawPcmTest, SignedLittleEndianSamples) {
  constexpr std::array<float, 8> samples{
      -2.0F, -1.0F, -0.5F, 0.0F,
      0.5F,  1.0F,  2.0F,  std::numeric_limits<float>::quiet_NaN()};
  std::ostringstream stream;

  writeRawPcm16(samples.data(), samples.size(), stream);

  const std::string expected("\x01\x80\x01\x80\x01\xc0\x00\x00"
                             "\xff\x3f\xff\x7f\xff\x7f\x00\x00",
                             16);
  EXPECT_EQ(stream.str(), expected);
}

TEST(RawPcmTest, EmptyChunkWritesNothing) {
  std::ostringstream stream;
  writeRawPcm16(nullptr, 0, stream);
  EXPECT_TRUE(stream.str().empty());
}
