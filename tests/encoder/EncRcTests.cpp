/******************************************************************************
 *
 * Copyright (C) 2026 Ittiam Systems Pvt Ltd, Bangalore
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 ******************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "EncHelper.h"
#include "EncTestUtils.h"
#include "TestEnums.h"
#include "TestUtils.h"
#include "YuvSource.h"

namespace libhevc {
namespace test {
namespace {

constexpr size_t kWidth = 640;
constexpr size_t kHeight = 360;
constexpr size_t kFps = 30;
constexpr size_t kBitrateBps = 1500000;
// ihevce_hle_validate_static_params() configures max VBV buffer size as
// 2 * target_bitrate (2000 ms of target bitrate) in CBR mode.
constexpr size_t kCbrVbvSizeBits = kBitrateBps * 2;
constexpr size_t kGopInterval = 300;
constexpr size_t kFastPreset = 6;    // IHEVCE_QUALITY_P6 (uniform slice QP)
constexpr size_t kCuRcPreset = 5;    // IHEVCE_QUALITY_P5 (CU-level RC enabled)
constexpr size_t kLevel3_1 = 93;     // HEVC Level 3.1 (Main Tier MaxCPB 10 Mb)
constexpr int32_t kMinVbvBits = 4096;
constexpr int32_t kLevel3_1MaxCpbBits = 10000000;
constexpr int32_t kLevel5_2MaxCpbBits = 60000000;

std::string fpsParamName(const ::testing::TestParamInfo<size_t>& info) {
  return std::to_string(info.param) + "Fps";
}

size_t vbvBitsForMs(size_t bitrateBps, size_t delayMs) {
  return static_cast<size_t>((static_cast<uint64_t>(bitrateBps) * delayMs) /
                             1000u);
}

class EncRcCbrTest : public ::testing::Test {};

class EncRcCbrCoresTest : public EncRcCbrTest,
                          public ::testing::WithParamInterface<size_t> {};

// Validates CBR_NLDRC steady-state bitrate convergence, VBV leaky-bucket
// compliance, per-frame average QP reporting, and bitstream decodability on
// 1 and 2 cores.
TEST_P(EncRcCbrCoresTest, CbrTargetBitrateAndVbvCompliance) {
  constexpr size_t kNumFrames = 105;
  constexpr size_t kSteadyStart = 30;

  const size_t cores = GetParam();
  const std::string baseName = "hevc_rc_cbr_vbv_c" + std::to_string(cores);
  ScopedTempFile outBitstream(baseName, ".hevc");
  ScopedTempFile reconMd5(baseName + "_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kNumFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(cores);

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper";
  ASSERT_TRUE(helper->encodeFile()) << "Encoding failed";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kNumFrames);

  EXPECT_TRUE(frames[0].isKeyFrame) << "Expected frame 0 to be a key frame";
  EXPECT_GE(frames[0].avgQp, 1u);
  EXPECT_LE(frames[0].avgQp, 51u);
  for (size_t i = 1; i < kNumFrames; ++i) {
    EXPECT_FALSE(frames[i].isKeyFrame)
        << "Unexpected key frame inside GOP at index " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
  }

  double steadyBytesSum = 0.0;
  for (size_t i = kSteadyStart; i < kNumFrames; ++i) {
    steadyBytesSum += static_cast<double>(frames[i].outputBytes);
  }
  const double steadyBitrateBps =
      (steadyBytesSum * 8.0 * static_cast<double>(kFps)) /
      static_cast<double>(kNumFrames - kSteadyStart);
  EXPECT_GE(steadyBitrateBps, kBitrateBps * 0.80)
      << "Steady-state CBR bitrate undershot target: " << steadyBitrateBps
      << " bps";
  EXPECT_LE(steadyBitrateBps, kBitrateBps * 1.20)
      << "Steady-state CBR bitrate overshot target: " << steadyBitrateBps
      << " bps";

  LeakyBucketTrace lb = simulateLeakyBucket(
      frames, static_cast<double>(kBitrateBps), static_cast<double>(kFps));
  double maxPeakBits = 0.0;
  for (size_t i = 0; i < kNumFrames; ++i) {
    maxPeakBits = std::max(maxPeakBits, lb.peakFullnessBits[i]);
  }
  EXPECT_LE(maxPeakBits, static_cast<double>(kCbrVbvSizeBits))
      << "Simulated leaky bucket exceeded 2000 ms VBV budget ("
      << kCbrVbvSizeBits << " bits); max peak=" << maxPeakBits << " bits";

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(),
                                      cores);
}

// Validates dynamic mid-stream bitrate updates in CBR_NLDRC mode:
//   - Segment 1: 60 frames at 1500 kbps
//   - Segment 2: 60 frames at 750 kbps (bitrate drops, avg QP increases)
//   - Segment 3: 60 frames back at 1500 kbps (bitrate recovers, avg QP drops)
TEST_P(EncRcCbrCoresTest, DynamicBitrateStepCbr) {
  constexpr size_t kHighBitrateBps = 1500000;
  constexpr size_t kLowBitrateBps = 750000;
  constexpr size_t kSeg1Frames = 60;
  constexpr size_t kSeg2Frames = 60;
  constexpr size_t kSeg3Frames = 60;
  constexpr size_t kTotalFrames = kSeg1Frames + kSeg2Frames + kSeg3Frames;

  const size_t cores = GetParam();
  const std::string baseName = "hevc_rc_dyn_br_cbr_c" + std::to_string(cores);
  ScopedTempFile outBitstream(baseName, ".hevc");
  ScopedTempFile reconMd5(baseName + "_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kTotalFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kHighBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(cores);

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper";
  ASSERT_TRUE(helper->encodeHeader()) << "Failed to encode header";

  // Segment 1: 60 frames at 1500 kbps.
  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, 0, kSeg1Frames));

  // Segment 2: drop target bitrate to 750 kbps for 60 frames.
  helper->setBitrate(kLowBitrateBps);
  const size_t seg2End = kSeg1Frames + kSeg2Frames;
  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, kSeg1Frames, seg2End));

  // Segment 3: restore target bitrate to 1500 kbps for 60 frames.
  helper->setBitrate(kHighBitrateBps);
  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, seg2End, kTotalFrames));

  ASSERT_TRUE(helper->finishEncoding()) << "Failed to finish encoding";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kTotalFrames);

  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 1; i < kTotalFrames; ++i) {
    EXPECT_FALSE(frames[i].isKeyFrame)
        << "Unexpected key frame on dynamic bitrate change at index " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
  }

  auto avgBitrateBps = [&](size_t startIdx, size_t endIdx) -> double {
    double sumBits = 0.0;
    for (size_t i = startIdx; i < endIdx; ++i) {
      sumBits += static_cast<double>(frames[i].outputBytes) * 8.0;
    }
    return (sumBits * static_cast<double>(kFps)) /
           static_cast<double>(endIdx - startIdx);
  };

  auto meanQp = [&](size_t startIdx, size_t endIdx) -> double {
    double sumQp = 0.0;
    for (size_t i = startIdx; i < endIdx; ++i) {
      sumQp += static_cast<double>(frames[i].avgQp);
    }
    return sumQp / static_cast<double>(endIdx - startIdx);
  };

  // Evaluate steady-state windows (skipping the first 15 frames of each step
  // for async bitrate command latency and RC convergence).
  const double seg1Bitrate = avgBitrateBps(20, kSeg1Frames);
  const double seg2Bitrate = avgBitrateBps(kSeg1Frames + 15, seg2End);
  const double seg3Bitrate = avgBitrateBps(seg2End + 15, kTotalFrames);

  EXPECT_GE(seg1Bitrate, kHighBitrateBps * 0.80)
      << "Segment 1 (1500 kbps) undershot: " << seg1Bitrate << " bps";
  EXPECT_LE(seg1Bitrate, kHighBitrateBps * 1.20)
      << "Segment 1 (1500 kbps) overshot: " << seg1Bitrate << " bps";

  EXPECT_GE(seg2Bitrate, kLowBitrateBps * 0.75)
      << "Segment 2 (750 kbps) undershot: " << seg2Bitrate << " bps";
  EXPECT_LE(seg2Bitrate, kLowBitrateBps * 1.25)
      << "Segment 2 (750 kbps) overshot: " << seg2Bitrate << " bps";

  EXPECT_GE(seg3Bitrate, kHighBitrateBps * 0.80)
      << "Segment 3 (1500 kbps) undershot: " << seg3Bitrate << " bps";
  EXPECT_LE(seg3Bitrate, kHighBitrateBps * 1.20)
      << "Segment 3 (1500 kbps) overshot: " << seg3Bitrate << " bps";

  EXPECT_LT(seg2Bitrate, seg1Bitrate * 0.70)
      << "Bitrate did not step down in Segment 2 (seg1=" << seg1Bitrate
      << ", seg2=" << seg2Bitrate << ")";
  EXPECT_GT(seg3Bitrate, seg2Bitrate * 1.40)
      << "Bitrate did not step back up in Segment 3 (seg2=" << seg2Bitrate
      << ", seg3=" << seg3Bitrate << ")";

  const double seg1Qp = meanQp(20, kSeg1Frames);
  const double seg2Qp = meanQp(kSeg1Frames + 15, seg2End);
  const double seg3Qp = meanQp(seg2End + 15, kTotalFrames);
  EXPECT_GT(seg2Qp, seg1Qp + 1.0)
      << "Expected higher avgQp at 750 kbps (seg1Qp=" << seg1Qp
      << ", seg2Qp=" << seg2Qp << ")";
  EXPECT_LT(seg3Qp, seg2Qp - 1.0)
      << "Expected lower avgQp after returning to 1500 kbps (seg2Qp=" << seg2Qp
      << ", seg3Qp=" << seg3Qp << ")";

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(),
                                      cores);
}

INSTANTIATE_TEST_SUITE_P(RateControlCbr, EncRcCbrCoresTest,
                         ::testing::Values(1, 2), coreCountParamName);

// (a) Validates CBR (i4_rate_control_mode = 5) with a 300 ms VBV
// (ai4_max_vbv_buffer_size = tgt_bitrate * 300 / 1000): verifies that
// ihevce_hle_validate_static_params() retains the requested VBV size instead
// of overwriting it with peak_bitrate, and that CBR encoding converges within
// the 300 ms VBV budget and decodes cleanly.
TEST_F(EncRcCbrTest, CbrVbv300msRetained) {
  constexpr size_t kNumFrames = 90;
  constexpr size_t kSteadyStart = 30;
  constexpr size_t kVbv300msBits = (kBitrateBps * 300) / 1000;

  ScopedTempFile outBitstream("hevc_rc_cbr_vbv_300ms", ".hevc");
  ScopedTempFile reconMd5("hevc_rc_cbr_vbv_300ms_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kNumFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setVbvParams(kVbv300msBits)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  EncHelper::ValidatedParams validated = encBuilder.validateStaticParams();
  ASSERT_TRUE(validated.valid)
      << "Static param validation failed with errorCode="
      << validated.errorCode;
  EXPECT_EQ(validated.peakBitrate, static_cast<int32_t>(kBitrateBps * 2));
  EXPECT_EQ(validated.maxVbvBufferSize, static_cast<int32_t>(kVbv300msBits))
      << "ihevce_hle_validate_static_params() overwrote requested 300 ms VBV ("
      << kVbv300msBits << " bits) with " << validated.maxVbvBufferSize
      << " (peak_bitrate=" << validated.peakBitrate << ")";

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper";
  ASSERT_TRUE(helper->encodeFile()) << "Encoding failed";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kNumFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 0; i < kNumFrames; ++i) {
    EXPECT_GT(frames[i].outputBytes, 0u) << "Empty output at frame " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
    if (i > 0) {
      EXPECT_FALSE(frames[i].isKeyFrame)
          << "Unexpected key frame inside GOP at index " << i;
    }
  }

  double steadyBytesSum = 0.0;
  for (size_t i = kSteadyStart; i < kNumFrames; ++i) {
    steadyBytesSum += static_cast<double>(frames[i].outputBytes);
  }
  const double steadyBitrateBps =
      (steadyBytesSum * 8.0 * static_cast<double>(kFps)) /
      static_cast<double>(kNumFrames - kSteadyStart);
  EXPECT_GE(steadyBitrateBps, kBitrateBps * 0.80)
      << "Steady-state 300 ms VBV CBR bitrate undershot: " << steadyBitrateBps
      << " bps";
  EXPECT_LE(steadyBitrateBps, kBitrateBps * 1.20)
      << "Steady-state 300 ms VBV CBR bitrate overshot: " << steadyBitrateBps
      << " bps";

  LeakyBucketTrace lb = simulateLeakyBucket(
      frames, static_cast<double>(kBitrateBps), static_cast<double>(kFps));
  double maxSteadyPeakBits = 0.0;
  for (size_t i = kSteadyStart; i < kNumFrames; ++i) {
    maxSteadyPeakBits = std::max(maxSteadyPeakBits, lb.peakFullnessBits[i]);
  }
  EXPECT_LE(maxSteadyPeakBits, static_cast<double>(kVbv300msBits) * 1.10)
      << "Steady-state leaky bucket exceeded 300 ms VBV budget ("
      << kVbv300msBits << " bits); max peak=" << maxSteadyPeakBits << " bits";

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

class EncRcCbrSubFrameVbvTest : public EncRcCbrTest,
                                public ::testing::WithParamInterface<size_t> {};

// (b) Validates CBR (i4_rate_control_mode = 5) with a sub-frame 30 ms VBV at
// 15 fps (66.7 ms/frame) and 30 fps (33.3 ms/frame), verifying retention in
// ihevce_hle_validate_static_params() and clean encoding with zero
// divide-by-zero or inverted CLIP().
TEST_P(EncRcCbrSubFrameVbvTest, CbrSubFrame30msVbv) {
  constexpr size_t kNumFrames = 45;
  const size_t fps = GetParam();
  const size_t vbv30msBits = vbvBitsForMs(kBitrateBps, 30);

  const std::string baseName =
      "hevc_rc_cbr_vbv_30ms_" + std::to_string(fps) + "fps";
  ScopedTempFile outBitstream(baseName, ".hevc");
  ScopedTempFile reconMd5(baseName + "_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kNumFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(fps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setVbvParams(vbv30msBits)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  EncHelper::ValidatedParams validated = encBuilder.validateStaticParams();
  ASSERT_TRUE(validated.valid)
      << "Static param validation failed with errorCode="
      << validated.errorCode;
  EXPECT_EQ(validated.maxVbvBufferSize, static_cast<int32_t>(vbv30msBits))
      << "Sub-frame 30 ms VBV (" << vbv30msBits
      << " bits) was not retained by ihevce_hle_validate_static_params()";

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper at " << fps
                             << " fps with 30 ms VBV";
  ASSERT_TRUE(helper->encodeFile())
      << "Encoding failed at " << fps << " fps with sub-frame 30 ms VBV";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kNumFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 0; i < kNumFrames; ++i) {
    EXPECT_GT(frames[i].outputBytes, 0u) << "Empty output at frame " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
  }

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

INSTANTIATE_TEST_SUITE_P(RateControlCbrVbv, EncRcCbrSubFrameVbvTest,
                         ::testing::Values(15, 30), fpsParamName);

// (c) Validates VBV buffer clamping in ihevce_hle_validate_static_params() to
// [4096, level MaxCPB] across sub-4096 requests and requests exceeding both
// default Level 5.2 and explicit Level 3.1 MaxCPB.
TEST_F(EncRcCbrTest, CbrVbvClampingBounds) {
  auto makeBaseBuilder = []() {
    return EncHelper::Builder()
        .setFormat(Format::yuv420p)
        .setResolution(kWidth, kHeight)
        .setFrameRate(kFps * 1000, 1000)
        .setBitrate(kBitrateBps)
        .setRcMode(RcMode::cbrNonLowDelay)
        .setQualityPreset(kFastPreset)
        .setGopParameters(kGopInterval, kGopInterval, 0)
        .setCores(1);
  };

  // Positive values below 4096 must clamp up to 4096.
  for (size_t tinyVbv : {size_t{1}, size_t{1024}, size_t{4096}}) {
    auto validated = makeBaseBuilder().setVbvParams(tinyVbv).validateStaticParams();
    ASSERT_TRUE(validated.valid) << "Validation failed for tinyVbv=" << tinyVbv;
    EXPECT_EQ(validated.maxVbvBufferSize, kMinVbvBits)
        << "VBV size " << tinyVbv << " was not clamped to " << kMinVbvBits;
  }

  // Values exceeding default Level 5.2 Main Tier MaxCPB (60,000,000 bits)
  // must clamp down to Level 5.2 MaxCPB.
  {
    constexpr size_t kHighBitrateBps = 4000000;
    const size_t hugeVbvBits = vbvBitsForMs(kHighBitrateBps, 20000);  // 80 Mb
    auto validated = makeBaseBuilder()
                         .setBitrate(kHighBitrateBps)
                         .setVbvParams(hugeVbvBits)
                         .validateStaticParams();
    ASSERT_TRUE(validated.valid);
    EXPECT_EQ(validated.maxVbvBufferSize, kLevel5_2MaxCpbBits)
        << "80 Mb VBV was not clamped to Level 5.2 MaxCPB ("
        << kLevel5_2MaxCpbBits << " bits)";
  }

  // Values exceeding Level 3.1 Main Tier MaxCPB (10,000,000 bits) must clamp
  // down to Level 3.1 MaxCPB.
  {
    const size_t vbv20sBits = vbvBitsForMs(kBitrateBps, 20000);  // 30 Mb
    auto validated = makeBaseBuilder()
                         .setLevel(kLevel3_1)
                         .setVbvParams(vbv20sBits)
                         .validateStaticParams();
    ASSERT_TRUE(validated.valid);
    EXPECT_EQ(validated.maxVbvBufferSize, kLevel3_1MaxCpbBits)
        << "30 Mb VBV was not clamped to Level 3.1 MaxCPB ("
        << kLevel3_1MaxCpbBits << " bits)";
  }
}

class EncRcCbrLargeVbvTest : public EncRcCbrTest,
                             public ::testing::WithParamInterface<size_t> {};

// (c) Validates CBR (i4_rate_control_mode = 5) with a large 20,000 ms VBV at
// 30 fps and 60 fps followed by a dynamic mid-stream bitrate step up whose
// bitrate * 20,000 ms product exceeds both UINT32_MAX (intermediate) and
// Level 5.2 MaxCPB (60 Mb), verifying zero UWORD32 overflow, valid clamping,
// bitrate step up, and clean decoding.
TEST_P(EncRcCbrLargeVbvTest, CbrLarge20000msVbvAndBitrateStepUp) {
  constexpr size_t kInitBitrateBps = 1000000;
  constexpr size_t kStepUpBitrateBps = 3500000;
  constexpr size_t kVbvDelayMs = 20000;
  constexpr size_t kSeg1Frames = 30;
  constexpr size_t kSeg2Frames = 45;
  constexpr size_t kTotalFrames = kSeg1Frames + kSeg2Frames;

  const size_t fps = GetParam();
  const size_t vbv20sBits = vbvBitsForMs(kInitBitrateBps, kVbvDelayMs);
  const std::string baseName =
      "hevc_rc_cbr_vbv_20s_" + std::to_string(fps) + "fps";
  ScopedTempFile outBitstream(baseName, ".hevc");
  ScopedTempFile reconMd5(baseName + "_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kTotalFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(fps * 1000, 1000)
                        .setBitrate(kInitBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setVbvParams(vbv20sBits)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  EncHelper::ValidatedParams validated = encBuilder.validateStaticParams();
  ASSERT_TRUE(validated.valid)
      << "Static param validation failed with errorCode="
      << validated.errorCode;
  EXPECT_GE(validated.maxVbvBufferSize, kMinVbvBits);
  EXPECT_LE(validated.maxVbvBufferSize, kLevel5_2MaxCpbBits);
  EXPECT_EQ(validated.maxVbvBufferSize, static_cast<int32_t>(vbv20sBits))
      << "20,000 ms VBV (" << vbv20sBits
      << " bits) was not retained within [4096, level MaxCPB]";

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper at " << fps
                             << " fps with 20,000 ms VBV";
  ASSERT_TRUE(helper->encodeHeader()) << "Failed to encode header";

  // Segment 1: encode at initial 1 Mbps with 20,000 ms VBV.
  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, 0, kSeg1Frames));

  // Segment 2: step up bitrate to 3.5 Mbps (3.5M * 20,000 = 70e9 > UINT32_MAX,
  // and 70 Mb > Level 5.2 MaxCPB 60 Mb).
  helper->setBitrate(kStepUpBitrateBps);
  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, kSeg1Frames, kTotalFrames));
  ASSERT_TRUE(helper->finishEncoding()) << "Failed to finish encoding";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kTotalFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 0; i < kTotalFrames; ++i) {
    EXPECT_GT(frames[i].outputBytes, 0u) << "Empty output at frame " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
    if (i > 0) {
      EXPECT_FALSE(frames[i].isKeyFrame)
          << "Unexpected key frame on dynamic bitrate step up at index " << i;
    }
  }

  auto avgBitrateBps = [&](size_t startIdx, size_t endIdx) -> double {
    double sumBits = 0.0;
    for (size_t i = startIdx; i < endIdx; ++i) {
      sumBits += static_cast<double>(frames[i].outputBytes) * 8.0;
    }
    return (sumBits * static_cast<double>(fps)) /
           static_cast<double>(endIdx - startIdx);
  };

  const double seg1Bitrate = avgBitrateBps(10, kSeg1Frames);
  const double seg2Bitrate = avgBitrateBps(kSeg1Frames + 15, kTotalFrames);
  EXPECT_GT(seg2Bitrate, seg1Bitrate * 1.30)
      << "Bitrate failed to step up at " << fps
      << " fps with 20,000 ms VBV (seg1=" << seg1Bitrate
      << " bps, seg2=" << seg2Bitrate << " bps)";

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

INSTANTIATE_TEST_SUITE_P(RateControlCbrVbv, EncRcCbrLargeVbvTest,
                         ::testing::Values(30, 60), fpsParamName);

// (d) Validates CBR (i4_rate_control_mode = 5) with ai4_max_vbv_buffer_size = 0
// preserves the legacy peak_bitrate default in
// ihevce_hle_validate_static_params() and encodes/decodes cleanly.
TEST_F(EncRcCbrTest, CbrZeroVbvUsesLegacyPeakBitrateDefault) {
  constexpr size_t kNumFrames = 60;
  constexpr size_t kSteadyStart = 20;

  ScopedTempFile outBitstream("hevc_rc_cbr_vbv_zero", ".hevc");
  ScopedTempFile reconMd5("hevc_rc_cbr_vbv_zero_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kNumFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setVbvParams(0)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  EncHelper::ValidatedParams validated = encBuilder.validateStaticParams();
  ASSERT_TRUE(validated.valid)
      << "Static param validation failed with errorCode="
      << validated.errorCode;
  EXPECT_EQ(validated.peakBitrate, static_cast<int32_t>(kBitrateBps * 2));
  EXPECT_EQ(validated.maxVbvBufferSize, validated.peakBitrate)
      << "ai4_max_vbv_buffer_size = 0 did not preserve legacy peak_bitrate "
         "default";

  // Also check when 2 * tgt_bitrate exceeds level max bitrate (Level 3.1 max
  // bitrate is 10 Mbps): peak_bitrate and default VBV both cap at 10 Mbps.
  {
    constexpr size_t kHighBitrateL3_1 = 8000000;
    auto highBrValidated = EncHelper::Builder()
                               .setFormat(Format::yuv420p)
                               .setResolution(kWidth, kHeight)
                               .setFrameRate(kFps * 1000, 1000)
                               .setBitrate(kHighBitrateL3_1)
                               .setLevel(kLevel3_1)
                               .setRcMode(RcMode::cbrNonLowDelay)
                               .setVbvParams(0)
                               .setQualityPreset(kFastPreset)
                               .setGopParameters(kGopInterval, kGopInterval, 0)
                               .setCores(1)
                               .validateStaticParams();
    ASSERT_TRUE(highBrValidated.valid);
    EXPECT_EQ(highBrValidated.peakBitrate, kLevel3_1MaxCpbBits);
    EXPECT_EQ(highBrValidated.maxVbvBufferSize, highBrValidated.peakBitrate);
  }

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper with VBV=0";
  ASSERT_TRUE(helper->encodeFile()) << "Encoding failed with VBV=0";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kNumFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 0; i < kNumFrames; ++i) {
    EXPECT_GT(frames[i].outputBytes, 0u) << "Empty output at frame " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
  }

  double steadyBytesSum = 0.0;
  for (size_t i = kSteadyStart; i < kNumFrames; ++i) {
    steadyBytesSum += static_cast<double>(frames[i].outputBytes);
  }
  const double steadyBitrateBps =
      (steadyBytesSum * 8.0 * static_cast<double>(kFps)) /
      static_cast<double>(kNumFrames - kSteadyStart);
  EXPECT_GE(steadyBitrateBps, kBitrateBps * 0.80);
  EXPECT_LE(steadyBitrateBps, kBitrateBps * 1.20);

  LeakyBucketTrace lb = simulateLeakyBucket(
      frames, static_cast<double>(kBitrateBps), static_cast<double>(kFps));
  double maxPeakBits = 0.0;
  for (size_t i = 0; i < kNumFrames; ++i) {
    maxPeakBits = std::max(maxPeakBits, lb.peakFullnessBits[i]);
  }
  EXPECT_LE(maxPeakBits, static_cast<double>(kCbrVbvSizeBits))
      << "Legacy default VBV (peak_bitrate=" << kCbrVbvSizeBits
      << " bits) exceeded; max peak=" << maxPeakBits << " bits";

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

// Validates VBR_STREAMING mode with a dynamic mid-stream bitrate update and
// verifies valid avgQp reporting and bitstream decodability.
TEST_F(EncRcCbrTest, VbrModeAndDynamicBitrate) {
  constexpr size_t kFramesBefore = 45;
  constexpr size_t kTotalFrames = 90;

  ScopedTempFile outBitstream("hevc_rc_vbr", ".hevc");
  ScopedTempFile reconMd5("hevc_rc_vbr_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kTotalFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::vbr)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper";
  ASSERT_TRUE(helper->encodeHeader()) << "Failed to encode header";

  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, 0, kFramesBefore));
  helper->setBitrate(kBitrateBps / 2);
  ASSERT_NO_FATAL_FAILURE(
      encodeFrameRange(*helper, kFramesBefore, kTotalFrames));
  ASSERT_TRUE(helper->finishEncoding()) << "Failed to finish encoding";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kTotalFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  for (size_t i = 0; i < kTotalFrames; ++i) {
    EXPECT_GT(frames[i].outputBytes, 0u) << "Empty output at frame " << i;
    EXPECT_GE(frames[i].avgQp, 1u) << "Invalid avgQp at frame " << i;
    EXPECT_LE(frames[i].avgQp, 51u) << "Invalid avgQp at frame " << i;
  }

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

// Validates mid-stream forced IDR insertion (i4_force_idr_flag) inside a long
// GOP in CBR mode.
TEST_F(EncRcCbrTest, ForceKeyFrameMidStreamCbr) {
  constexpr size_t kForceIdrIdx = 30;
  constexpr size_t kTotalFrames = 60;

  ScopedTempFile outBitstream("hevc_rc_force_idr", ".hevc");
  ScopedTempFile reconMd5("hevc_rc_force_idr_md5", ".txt");

  auto encBuilder = EncHelper::Builder()
                        .setYuvSource(YuvSource::createSynthetic(
                            kWidth, kHeight, kTotalFrames))
                        .setOutFilePath(outBitstream.path())
                        .setOutputReconMd5Path(reconMd5.path())
                        .setFormat(Format::yuv420p)
                        .setResolution(kWidth, kHeight)
                        .setFrameRate(kFps * 1000, 1000)
                        .setBitrate(kBitrateBps)
                        .setRcMode(RcMode::cbrNonLowDelay)
                        .setQualityPreset(kFastPreset)
                        .setGopParameters(kGopInterval, kGopInterval, 0)
                        .setCores(1);

  std::unique_ptr<EncHelper> helper = encBuilder.build();
  ASSERT_NE(helper, nullptr) << "Failed to build EncHelper";
  ASSERT_TRUE(helper->encodeHeader()) << "Failed to encode header";

  ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, 0, kForceIdrIdx));
  helper->requestKeyFrame();
  ASSERT_NO_FATAL_FAILURE(
      encodeFrameRange(*helper, kForceIdrIdx, kTotalFrames));
  ASSERT_TRUE(helper->finishEncoding()) << "Failed to finish encoding";

  const auto& frames = helper->encodedFrames();
  ASSERT_EQ(frames.size(), kTotalFrames);
  EXPECT_TRUE(frames[0].isKeyFrame);
  EXPECT_TRUE(frames[kForceIdrIdx].isKeyFrame)
      << "Forced IDR was not emitted at frame " << kForceIdrIdx;
  for (size_t i = 1; i < kTotalFrames; ++i) {
    if (i != kForceIdrIdx) {
      EXPECT_FALSE(frames[i].isKeyFrame)
          << "Unexpected key frame at index " << i;
    }
    EXPECT_GE(frames[i].avgQp, 1u);
    EXPECT_LE(frames[i].avgQp, 51u);
  }

  verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(), 1);
}

class EncRcQpTest : public ::testing::Test {};

// Validates static QP range bounds (i4_min_frame_qp / i4_max_frame_qp) in
// CBR_NLDRC mode: clamping to a high QP range produces bounded QPs and lower
// bitrate than clamping to a low QP range.
TEST_F(EncRcQpTest, QpBoundsEnforcementCbr) {
  constexpr size_t kNumFrames = 45;
  constexpr size_t kHighMinQp = 38;
  constexpr size_t kHighMaxQp = 44;
  constexpr size_t kLowMinQp = 18;
  constexpr size_t kLowMaxQp = 24;

  auto runWithQpRange = [&](const std::string& tag, size_t minQp, size_t maxQp,
                            std::vector<EncHelper::FrameInfo>& outFrames) {
    ScopedTempFile outBitstream(tag, ".hevc");
    ScopedTempFile reconMd5(tag + "_md5", ".txt");

    auto encBuilder = EncHelper::Builder()
                          .setYuvSource(YuvSource::createSynthetic(
                              kWidth, kHeight, kNumFrames))
                          .setOutFilePath(outBitstream.path())
                          .setOutputReconMd5Path(reconMd5.path())
                          .setFormat(Format::yuv420p)
                          .setResolution(kWidth, kHeight)
                          .setFrameRate(kFps * 1000, 1000)
                          .setBitrate(kBitrateBps)
                          .setRcMode(RcMode::cbrNonLowDelay)
                          .setQpRange(minQp, maxQp)
                          .setQualityPreset(kFastPreset)
                          .setGopParameters(kGopInterval, kGopInterval, 0)
                          .setCores(1);

    std::unique_ptr<EncHelper> helper = encBuilder.build();
    ASSERT_NE(helper, nullptr) << "Failed to build EncHelper for " << tag;
    ASSERT_TRUE(helper->encodeFile()) << "Encoding failed for " << tag;
    outFrames = helper->encodedFrames();
    verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(),
                                        1);
  };

  std::vector<EncHelper::FrameInfo> highQpFrames;
  std::vector<EncHelper::FrameInfo> lowQpFrames;
  ASSERT_NO_FATAL_FAILURE(runWithQpRange("hevc_rc_qp_bounds_high", kHighMinQp,
                                         kHighMaxQp, highQpFrames));
  ASSERT_NO_FATAL_FAILURE(runWithQpRange("hevc_rc_qp_bounds_low", kLowMinQp,
                                         kLowMaxQp, lowQpFrames));

  ASSERT_EQ(highQpFrames.size(), kNumFrames);
  ASSERT_EQ(lowQpFrames.size(), kNumFrames);

  size_t highQpBytes = 0;
  size_t lowQpBytes = 0;
  for (size_t i = 0; i < kNumFrames; ++i) {
    EXPECT_GE(highQpFrames[i].avgQp, kHighMinQp)
        << "High-QP run fell below minQp at frame " << i;
    EXPECT_LE(highQpFrames[i].avgQp, kHighMaxQp)
        << "High-QP run exceeded maxQp at frame " << i;
    EXPECT_GE(lowQpFrames[i].avgQp, kLowMinQp)
        << "Low-QP run fell below minQp at frame " << i;
    EXPECT_LE(lowQpFrames[i].avgQp, kLowMaxQp)
        << "Low-QP run exceeded maxQp at frame " << i;
    highQpBytes += highQpFrames[i].outputBytes;
    lowQpBytes += lowQpFrames[i].outputBytes;
  }

  EXPECT_GT(lowQpBytes, highQpBytes * 2)
      << "Expected low-QP run (" << lowQpBytes
      << " bytes) to produce significantly more bits than high-QP run ("
      << highQpBytes << " bytes)";
}

// Validates u4_avg_qp reporting in CONST_QP mode (exact I/P QPs per
// ihevce_get_cur_frame_qp), verifies u4_avg_qp == 0 on header encode and flush
// when outputPresent == false, and verifies CU-level RC (P5) avgQp reporting.
TEST_F(EncRcQpTest, ConstQpAndAvgQpReporting) {
  constexpr size_t kNumFrames = 20;
  constexpr uint32_t kLowQp = 26;
  constexpr uint32_t kHighQp = 36;

  auto runConstQp = [&](const std::string& tag, uint32_t frameQp,
                        size_t& totalBytesOut) {
    ScopedTempFile outBitstream(tag, ".hevc");
    ScopedTempFile reconMd5(tag + "_md5", ".txt");

    auto encBuilder = EncHelper::Builder()
                          .setYuvSource(YuvSource::createSynthetic(
                              kWidth, kHeight, kNumFrames))
                          .setOutFilePath(outBitstream.path())
                          .setOutputReconMd5Path(reconMd5.path())
                          .setFormat(Format::yuv420p)
                          .setResolution(kWidth, kHeight)
                          .setFrameRate(kFps * 1000, 1000)
                          .setRcMode(RcMode::constQp)
                          .setFrameQp(frameQp)
                          .setQpRange(1, 51)
                          .setQualityPreset(kFastPreset)
                          .setGopParameters(kGopInterval, kGopInterval, 0)
                          .setCores(1);

    std::unique_ptr<EncHelper> helper = encBuilder.build();
    ASSERT_NE(helper, nullptr);

    // Header encode is not a coded picture: u4_avg_qp must be 0.
    EncHelper::FrameInfo headerInfo;
    ASSERT_TRUE(helper->encodeHeader(headerInfo));
    EXPECT_TRUE(headerInfo.outputPresent);
    EXPECT_EQ(headerInfo.avgQp, 0u);

    ASSERT_NO_FATAL_FAILURE(encodeFrameRange(*helper, 0, kNumFrames));

    // Flush call with no output must report outputPresent == false and
    // avgQp == 0.
    EncHelper::FrameInfo flushInfo;
    ASSERT_TRUE(helper->encodeFrame(flushInfo, /*noInput=*/true));
    EXPECT_FALSE(flushInfo.outputPresent);
    EXPECT_EQ(flushInfo.avgQp, 0u);

    ASSERT_TRUE(helper->finishEncoding());

    const auto& frames = helper->encodedFrames();
    ASSERT_EQ(frames.size(), kNumFrames);

    // ihevce_get_cur_frame_qp() uses frameQp for I slices and frameQp + 1 for
    // P slices.
    EXPECT_EQ(frames[0].avgQp, frameQp);
    totalBytesOut = frames[0].outputBytes;
    for (size_t i = 1; i < kNumFrames; ++i) {
      EXPECT_EQ(frames[i].avgQp, frameQp + 1u)
          << "Expected CONST_QP P-frame QP " << (frameQp + 1u) << " at frame "
          << i;
      totalBytesOut += frames[i].outputBytes;
    }

    verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(),
                                        1);
  };

  size_t lowQpBytes = 0;
  size_t highQpBytes = 0;
  ASSERT_NO_FATAL_FAILURE(
      runConstQp("hevc_rc_constqp_26", kLowQp, lowQpBytes));
  ASSERT_NO_FATAL_FAILURE(
      runConstQp("hevc_rc_constqp_36", kHighQp, highQpBytes));
  EXPECT_GT(lowQpBytes, highQpBytes * 2)
      << "Expected QP " << kLowQp << " (" << lowQpBytes
      << " bytes) to produce significantly more bits than QP " << kHighQp
      << " (" << highQpBytes << " bytes)";

  // Also exercise CU-level QP modulation (IHEVCE_QUALITY_P5 with cu_level_rc=1)
  // to verify the area-weighted CU average QP path.
  ScopedTempFile cuRcBs("hevc_rc_cu_qp_avg", ".hevc");
  ScopedTempFile cuRcMd5("hevc_rc_cu_qp_avg_md5", ".txt");
  auto cuRcBuilder = EncHelper::Builder()
                         .setYuvSource(YuvSource::createSynthetic(
                             kWidth, kHeight, kNumFrames))
                         .setOutFilePath(cuRcBs.path())
                         .setOutputReconMd5Path(cuRcMd5.path())
                         .setFormat(Format::yuv420p)
                         .setResolution(kWidth, kHeight)
                         .setFrameRate(kFps * 1000, 1000)
                         .setBitrate(kBitrateBps)
                         .setRcMode(RcMode::cbrNonLowDelay)
                         .setCuLevelRc(true)
                         .setQualityPreset(kCuRcPreset)
                         .setGopParameters(kGopInterval, kGopInterval, 0)
                         .setCores(1);

  std::unique_ptr<EncHelper> cuRcHelper = cuRcBuilder.build();
  ASSERT_NE(cuRcHelper, nullptr);
  ASSERT_TRUE(cuRcHelper->encodeFile());
  const auto& cuRcFrames = cuRcHelper->encodedFrames();
  ASSERT_EQ(cuRcFrames.size(), kNumFrames);
  for (size_t i = 0; i < kNumFrames; ++i) {
    EXPECT_GE(cuRcFrames[i].avgQp, 1u)
        << "Invalid CU-RC avgQp at frame " << i;
    EXPECT_LE(cuRcFrames[i].avgQp, 51u)
        << "Invalid CU-RC avgQp at frame " << i;
  }
  verifyBitstreamDecodesMatchingRecon(cuRcBs.path(), cuRcMd5.path(), 1);
}

struct InitVbvTestCase {
  size_t width;
  size_t height;
  size_t fps;
  size_t bitrateBps;
};

std::string initVbvParamName(
    const ::testing::TestParamInfo<InitVbvTestCase>& info) {
  return std::to_string(info.param.width) + "x" +
         std::to_string(info.param.height) + "_" +
         std::to_string(info.param.fps) + "Fps";
}

class EncRcCbrInitVbvTest
    : public EncRcCbrTest,
      public ::testing::WithParamInterface<InitVbvTestCase> {};

// Validates CBR (i4_rate_control_mode = 5) with 0 lookahead
// (i4_rc_look_ahead_pics = 0) on complex 640x360 and 1280x720 clips (150
// frames) at 15 fps and 30 fps across (B, D) = (300, 150), (500, 100), and
// (500, 500) ms, setting ai4_max_vbv_buffer_size = B * R / 1000 and
// i4_init_vbv_fullness = (B - D) * R / 1000.
// Verifies with the B0-seeded leaky bucket:
//   (a) frame_bits[0] <= D * R / 1000 and max(b[n]) * 1000 / R <= B across all
//       frames
//   (b) Frame-0 bits for (500, 100) are strictly smaller than for (500, 500)
//       with strictly higher Frame-0 QP
//   (c) steady-state (n >= fps) max(b[n]) * 1000 / R <= max(300, 2000 / fps) ms
//   (d) steady-state (n >= fps) mean(b[n]) * 1000 / R <= max(150, 1500 / fps) ms
TEST_P(EncRcCbrInitVbvTest, CbrInitVbvFullnessAndSteadyState) {
  constexpr size_t kNumFrames = 150;
  struct BdConfig {
    size_t bMs;
    size_t dMs;
  };
  constexpr BdConfig kConfigs[] = {
      {300, 150},
      {500, 100},
      {500, 500},
  };

  const InitVbvTestCase tc = GetParam();
  const size_t steadyStart = tc.fps;
  const double maxSteadyCeilingMs =
      std::max(300.0, 2000.0 / static_cast<double>(tc.fps));
  const double meanSteadyCeilingMs =
      std::max(150.0, 1500.0 / static_cast<double>(tc.fps));

  struct RunSummary {
    size_t frame0Bits = 0;
    uint32_t frame0Qp = 0;
  };
  RunSummary summary500_100;
  RunSummary summary500_500;

  for (const BdConfig& cfg : kConfigs) {
    const size_t vbvSizeBits = vbvBitsForMs(tc.bitrateBps, cfg.bMs);
    const size_t initFullnessBits =
        vbvBitsForMs(tc.bitrateBps, cfg.bMs - cfg.dMs);
    const size_t frame0BudgetBits = vbvBitsForMs(tc.bitrateBps, cfg.dMs);

    const std::string tag = "hevc_rc_cbr_initvbv_" + std::to_string(tc.width) +
                            "x" + std::to_string(tc.height) + "_" +
                            std::to_string(tc.fps) + "fps_B" +
                            std::to_string(cfg.bMs) + "_D" +
                            std::to_string(cfg.dMs);
    ScopedTempFile outBitstream(tag, ".hevc");
    ScopedTempFile reconMd5(tag + "_md5", ".txt");

    auto encBuilder = EncHelper::Builder()
                          .setYuvSource(YuvSource::createSynthetic(
                              tc.width, tc.height, kNumFrames))
                          .setOutFilePath(outBitstream.path())
                          .setOutputReconMd5Path(reconMd5.path())
                          .setFormat(Format::yuv420p)
                          .setResolution(tc.width, tc.height)
                          .setFrameRate(tc.fps * 1000, 1000)
                          .setBitrate(tc.bitrateBps)
                          .setRcMode(RcMode::cbrNonLowDelay)
                          .setRcLookAheadPics(0)
                          .setVbvParams(vbvSizeBits, initFullnessBits)
                          .setQualityPreset(kFastPreset)
                          .setGopParameters(kGopInterval, kGopInterval, 0)
                          .setCores(1);

    std::unique_ptr<EncHelper> helper = encBuilder.build();
    ASSERT_NE(helper, nullptr) << "Failed to build EncHelper for " << tag;
    ASSERT_TRUE(helper->encodeFile()) << "Encoding failed for " << tag;

    const auto& frames = helper->encodedFrames();
    ASSERT_EQ(frames.size(), kNumFrames) << "Unexpected frame count for " << tag;
    EXPECT_TRUE(frames[0].isKeyFrame) << "Frame 0 must be key frame for " << tag;
    for (size_t i = 0; i < kNumFrames; ++i) {
      EXPECT_GT(frames[i].outputBytes, 0u)
          << "Empty output at frame " << i << " for " << tag;
      EXPECT_GE(frames[i].avgQp, 1u)
          << "Invalid avgQp at frame " << i << " for " << tag;
      EXPECT_LE(frames[i].avgQp, 51u)
          << "Invalid avgQp at frame " << i << " for " << tag;
      if (i > 0) {
        EXPECT_FALSE(frames[i].isKeyFrame)
            << "Unexpected key frame at index " << i << " for " << tag;
      }
    }

    const size_t frame0Bits = frames[0].outputBytes * 8;
    const uint32_t frame0Qp = frames[0].avgQp;

    if (cfg.bMs == 500 && cfg.dMs == 100) {
      summary500_100 = {frame0Bits, frame0Qp};
    } else if (cfg.bMs == 500 && cfg.dMs == 500) {
      summary500_500 = {frame0Bits, frame0Qp};
    }

    LeakyBucketTrace lb = simulateLeakyBucket(
        frames, static_cast<double>(tc.bitrateBps), static_cast<double>(tc.fps),
        static_cast<double>(initFullnessBits));

    double maxAllBits = 0.0;
    size_t maxAllIdx = 0;
    for (size_t i = 0; i < kNumFrames; ++i) {
      if (lb.peakFullnessBits[i] > maxAllBits) {
        maxAllBits = lb.peakFullnessBits[i];
        maxAllIdx = i;
      }
    }
    double maxSteadyBits = 0.0;
    size_t maxSteadyIdx = steadyStart;
    double sumSteadyBits = 0.0;
    for (size_t i = steadyStart; i < kNumFrames; ++i) {
      if (lb.peakFullnessBits[i] > maxSteadyBits) {
        maxSteadyBits = lb.peakFullnessBits[i];
        maxSteadyIdx = i;
      }
      sumSteadyBits += lb.peakFullnessBits[i];
    }
    const double meanSteadyBits =
        sumSteadyBits / static_cast<double>(kNumFrames - steadyStart);

    const double maxAllMs =
        (maxAllBits * 1000.0) / static_cast<double>(tc.bitrateBps);
    const double maxSteadyMs =
        (maxSteadyBits * 1000.0) / static_cast<double>(tc.bitrateBps);
    const double meanSteadyMs =
        (meanSteadyBits * 1000.0) / static_cast<double>(tc.bitrateBps);

    // (a) Frame-0 bits must fit within D * R / 1000, and seeded bucket must
    // never overflow B across the full clip.
    EXPECT_LE(frame0Bits, frame0BudgetBits)
        << tag << ": frame_bits[0]=" << frame0Bits
        << " exceeded D*R/1000=" << frame0BudgetBits
        << " (frame0Qp=" << frame0Qp << ")";
    EXPECT_LE(maxAllMs, static_cast<double>(cfg.bMs))
        << tag << ": max(b[n])=" << maxAllMs << " ms at frame " << maxAllIdx
        << " (qp=" << frames[maxAllIdx].avgQp << ") exceeded B=" << cfg.bMs
        << " ms";

    // (c) Steady-state max fullness bound.
    EXPECT_LE(maxSteadyMs, maxSteadyCeilingMs)
        << tag << ": steady-state max(b[n])=" << maxSteadyMs << " ms at frame "
        << maxSteadyIdx << " (qp=" << frames[maxSteadyIdx].avgQp
        << ", f0Bits=" << frame0Bits << ", f0Qp=" << frame0Qp
        << ", f1Bits=" << (frames[1].outputBytes * 8)
        << ", f1Qp=" << frames[1].avgQp << ") exceeded " << maxSteadyCeilingMs
        << " ms";

    // (d) Steady-state mean fullness bound.
    EXPECT_LE(meanSteadyMs, meanSteadyCeilingMs)
        << tag << ": steady-state mean(b[n])=" << meanSteadyMs
        << " ms (maxSteady=" << maxSteadyMs << " ms at frame " << maxSteadyIdx
        << ", b[steadyStart]="
        << ((lb.peakFullnessBits[steadyStart] * 1000.0) /
            static_cast<double>(tc.bitrateBps))
        << " ms, b[last]="
        << ((lb.peakFullnessBits[kNumFrames - 1] * 1000.0) /
            static_cast<double>(tc.bitrateBps))
        << " ms, f0Bits=" << frame0Bits << ", f0Qp=" << frame0Qp
        << ", qp[last]=" << frames[kNumFrames - 1].avgQp << ") exceeded "
        << meanSteadyCeilingMs << " ms";

    verifyBitstreamDecodesMatchingRecon(outBitstream.path(), reconMd5.path(),
                                        1);
  }

  // (b) Frame-0 bits for (500, 100) must be strictly smaller than for
  // (500, 500), with strictly higher Frame-0 QP.
  EXPECT_LT(summary500_100.frame0Bits, summary500_500.frame0Bits)
      << tc.width << "x" << tc.height << "@" << tc.fps
      << "fps: expected Frame-0 bits for (500,100) ("
      << summary500_100.frame0Bits << ") < (500,500) ("
      << summary500_500.frame0Bits << ")";
  EXPECT_GT(summary500_100.frame0Qp, summary500_500.frame0Qp)
      << tc.width << "x" << tc.height << "@" << tc.fps
      << "fps: expected Frame-0 QP for (500,100) (" << summary500_100.frame0Qp
      << ") > (500,500) (" << summary500_500.frame0Qp << ")";
}

INSTANTIATE_TEST_SUITE_P(
    RateControlCbrInitVbv, EncRcCbrInitVbvTest,
    ::testing::Values(InitVbvTestCase{640, 360, 15, 1000000},
                      InitVbvTestCase{640, 360, 30, 1000000},
                      InitVbvTestCase{1280, 720, 15, 2500000},
                      InitVbvTestCase{1280, 720, 30, 2500000}),
    initVbvParamName);

}  // namespace
}  // namespace test
}  // namespace libhevc
