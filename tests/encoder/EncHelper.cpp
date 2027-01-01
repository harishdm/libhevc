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

#include "EncHelper.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>

#include "BitsFile.h"
#include "Md5Wrapper.h"

// Include internal libhevc encoder headers here inside the .cpp file to prevent
// public header pollution
// clang-format off
extern "C" {
#include "ihevc_typedefs.h"
#include "itt_video_api.h"  // Defines IV_ARCH_T and its ARCH_* values
#include "ihevce_api.h"
#include "ihevce_error_codes.h"
#include "ihevce_error_checks.h"
#include "ihevce_plugin.h"
}
// clang-format on

static IV_ARCH_T getDefaultArch() { return ARCH_NA; }

// Map architecture to native enum using local mapper helper
static IV_ARCH_T getNativeArch(libhevc::test::Arch arch) {
  switch (arch) {
    case libhevc::test::Arch::defaultArch:
      return getDefaultArch();
    case libhevc::test::Arch::generic:
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
      return ARCH_NA;
#else  // defined(__arm__) || defined(_M_ARM) || defined(__aarch64__) ||
       // defined(_M_ARM64)
      return ARCH_ARM_NONEON;
#endif
    case libhevc::test::Arch::armv7:
      return ARCH_ARM_A9Q;
    case libhevc::test::Arch::armv8:
      return ARCH_ARM_V8_NEON;
    case libhevc::test::Arch::x86_sse42:
      return ARCH_X86_SSE4;
    case libhevc::test::Arch::x86_avx2:
      return ARCH_X86_AVX2;
  }
  return ARCH_NA;
}

#ifndef DISABLE_MD5
// Re-declare the internal C-struct layout of iv_enc_recon_data_buffs_t
// to avoid including private, fragile internal encoder headers.
typedef struct {
  int32_t i4_size;
  int32_t i4_poc;
  int32_t i4_end_flag;
  int32_t i4_is_last_buf;
  void* pv_y_buf;
  void* pv_cb_buf;
  void* pv_cr_buf;
  int32_t i4_y_pixels;
  int32_t i4_uv_pixels;
} iv_enc_recon_data_buffs_t;

// Reconstructed frame callback function called by the encoder
extern "C" IV_API_CALL_STATUS_T reconCallback(void* pv_recon_cb_handle,
                                              void* pv_curr_out,
                                              WORD32 i4_bitrate_instance,
                                              WORD32 i4_res_instance) {
  (void)i4_bitrate_instance;
  (void)i4_res_instance;
  if (pv_recon_cb_handle && pv_curr_out) {
    EncHelper* helper = static_cast<EncHelper*>(pv_recon_cb_handle);
    std::string md5 = helper->computeReconFrameMd5(pv_curr_out);
    helper->addReconMd5(md5);
  }
  return IV_SUCCESS;
}
#endif

void EncHelper::copyConfigFromBuilder(const Builder& builder) {
  mFormat = builder.mFormat;
  mCores = builder.mCores;
  mArch = builder.mArch;
  mWidth = builder.mWidth;
  mHeight = builder.mHeight;
  mBitrate = builder.mBitrate;
  mPeakBitrate = builder.mPeakBitrate;
  mFrameRateNum = builder.mFrameRateNum;
  mFrameRateDenom = builder.mFrameRateDenom;
  mRcMode = builder.mRcMode;
  mVbvBufSize = builder.mVbvBufSize;
  mInitVbvFullness = builder.mInitVbvFullness;
  mRcLookAheadPics = builder.mRcLookAheadPics;
  mFrameQp = builder.mFrameQp;
  mMinQp = builder.mMinQp;
  mMaxQp = builder.mMaxQp;
  mCuLevelRc = builder.mCuLevelRc;
  mQualityPreset = builder.mQualityPreset;
  mMaxClosedGop = builder.mMaxClosedGop;
  mMinClosedGop = builder.mMinClosedGop;
  mMaxCraOpenGop = builder.mMaxCraOpenGop;
  mProfile = builder.mProfile;
  mTier = builder.mTier;
  mLevel = builder.mLevel;
  mInputFilePath = builder.mInputFilePath;
  mOutFilePath = builder.mOutFilePath;
  mReconMd5FilePath = builder.mReconMd5FilePath;
}

EncHelper::ValidatedParams EncHelper::Builder::validateStaticParams() const {
  ValidatedParams result;
  EncHelper tmp;
  tmp.copyConfigFromBuilder(*this);
  if (mYuvSource && mYuvSource->isSynthetic() && tmp.mWidth == 0 &&
      tmp.mHeight == 0) {
    tmp.mWidth = mYuvSource->width();
    tmp.mHeight = mYuvSource->height();
    tmp.mFormat = mYuvSource->format();
  }

  ihevce_static_cfg_params_t params = {};
  if (!tmp.populateStaticParams(&params)) {
    return result;
  }

  // Mirror ihevce_init()'s pre-validation parameter setup before calling
  // ihevce_hle_validate_static_params().
  constexpr WORD32 kMinEncDim = 64;
  constexpr WORD32 kMaxNumFrmInGop = 600;
  ihevce_init_sys_api(nullptr, &params.s_sys_api);
  params.s_src_prms.i4_orig_width = params.s_src_prms.i4_width;
  if (params.s_src_prms.i4_width < kMinEncDim) {
    params.s_src_prms.i4_width = kMinEncDim;
  }
  params.s_src_prms.i4_orig_height = params.s_src_prms.i4_height;
  if (params.s_src_prms.i4_height < kMinEncDim) {
    params.s_src_prms.i4_height = kMinEncDim;
  }
  params.s_tgt_lyr_prms.as_tgt_params[0].i4_width = params.s_src_prms.i4_width;
  params.s_tgt_lyr_prms.as_tgt_params[0].i4_height =
      params.s_src_prms.i4_height;
  params.s_coding_tools_prms.i4_max_closed_gop_period = std::min<WORD32>(
      kMaxNumFrmInGop, params.s_coding_tools_prms.i4_max_closed_gop_period);
  params.s_coding_tools_prms.i4_max_cra_open_gop_period = std::min<WORD32>(
      kMaxNumFrmInGop, params.s_coding_tools_prms.i4_max_cra_open_gop_period);
  params.s_coding_tools_prms.i4_max_i_open_gop_period = std::min<WORD32>(
      kMaxNumFrmInGop, params.s_coding_tools_prms.i4_max_i_open_gop_period);
  if (params.s_src_prms.i4_height <=
      (1 << params.s_config_prms.i4_max_log2_cu_size)) {
    params.s_coding_tools_prms.i4_enable_entropy_sync = 0;
  }

  WORD32 status = ihevce_hle_validate_static_params(&params);
  result.valid = (status == IHEVCE_SUCCESS);
  result.errorCode = status;
  result.tgtBitrate = params.s_tgt_lyr_prms.as_tgt_params[0].ai4_tgt_bitrate[0];
  result.peakBitrate =
      params.s_tgt_lyr_prms.as_tgt_params[0].ai4_peak_bitrate[0];
  result.maxVbvBufferSize =
      params.s_tgt_lyr_prms.as_tgt_params[0].ai4_max_vbv_buffer_size[0];
  return result;
}

std::unique_ptr<EncHelper> EncHelper::Builder::build() {
  std::unique_ptr<EncHelper> helper(new EncHelper());
  helper->copyConfigFromBuilder(*this);

  // Open input YUV source (either explicitly supplied or file-backed)
  if (mYuvSource) {
    helper->mYuvSource = mYuvSource;
    if (mYuvSource->isSynthetic()) {
      if (helper->mWidth == 0 && helper->mHeight == 0) {
        helper->mWidth = mYuvSource->width();
        helper->mHeight = mYuvSource->height();
        helper->mFormat = mYuvSource->format();
      } else if (helper->mWidth != mYuvSource->width() ||
                 helper->mHeight != mYuvSource->height() ||
                 helper->mFormat != mYuvSource->format()) {
        return nullptr;
      }
    }
  } else if (mInputFilePath.has_value()) {
    helper->mYuvSource = libhevc::test::YuvSource::fromFile(*mInputFilePath);
  }
  if (!helper->mYuvSource || !helper->mYuvSource->isValid()) {
    return nullptr;
  }

  // Open output bitstream file
  if (!mOutFilePath.has_value() ||
      !helper->mBitsFile.open(*mOutFilePath, false)) {
    return nullptr;
  }

  // Initialize native encoder
  if (!helper->initEncoder()) {
    return nullptr;
  }
  return helper;
}

bool EncHelper::populateStaticParams(void* pvParams) const {
  auto& params = *static_cast<ihevce_static_cfg_params_t*>(pvParams);

  // Get default configuration parameters from encoder library
  if (IHEVCE_EFAIL == ihevce_set_def_params(&params)) {
    return false;
  }

  // Overwrite default configuration with builder properties
  params.s_src_prms.i4_width = mWidth;
  params.s_src_prms.i4_height = mHeight;
  params.s_multi_thrd_prms.i4_max_num_cores = mCores;

  // Map architecture to native enum using local mapper helper
  params.e_arch_type = getNativeArch(mArch);

  // Map chroma format to native enum
  IV_COLOR_FORMAT_T colorFmt = IV_YUV_420P;
  switch (mFormat) {
    case libhevc::test::Format::yuv400p:
      colorFmt = IV_GRAY;
      break;
    case libhevc::test::Format::yuv420p:
      colorFmt = IV_YUV_420P;
      break;
    case libhevc::test::Format::yuv420sp_uv:
      colorFmt = IV_YUV_420SP_UV;
      break;
    case libhevc::test::Format::yuv420sp_vu:
      colorFmt = IV_YUV_420SP_VU;
      break;
    case libhevc::test::Format::yuv422p:
      colorFmt = IV_YUV_422P;
      break;
    case libhevc::test::Format::yuv444p:
      colorFmt = IV_YUV_444P;
      break;
  }
  params.s_src_prms.inp_chr_format = colorFmt;

  // Set bitrates (Target & Peak)
  size_t peakBitrate = (mPeakBitrate > 0) ? mPeakBitrate : mBitrate;
  params.s_tgt_lyr_prms.as_tgt_params[0].ai4_tgt_bitrate[0] = mBitrate;
  params.s_tgt_lyr_prms.as_tgt_params[0].ai4_peak_bitrate[0] = peakBitrate;
  if (mVbvBufSize.has_value()) {
    params.s_tgt_lyr_prms.as_tgt_params[0].ai4_max_vbv_buffer_size[0] =
        *mVbvBufSize;
  }
  if (mInitVbvFullness.has_value()) {
    params.s_config_prms.i4_init_vbv_fullness = *mInitVbvFullness;
  }
  params.s_lap_prms.i4_rc_look_ahead_pics =
      static_cast<WORD32>(mRcLookAheadPics);

  // Set frame rate
  params.s_src_prms.i4_frm_rate_num = mFrameRateNum;
  params.s_src_prms.i4_frm_rate_denom = mFrameRateDenom;

  // Set rate control mode, QP, and quality preset
  params.s_config_prms.i4_rate_control_mode = mRcMode;
  params.s_tgt_lyr_prms.as_tgt_params[0].ai4_frame_qp[0] = mFrameQp;
  params.s_config_prms.i4_min_frame_qp = mMinQp;
  params.s_config_prms.i4_max_frame_qp = mMaxQp;
  if (mCuLevelRc.has_value()) {
    params.s_config_prms.i4_cu_level_rc = *mCuLevelRc ? 1 : 0;
  }
  params.s_tgt_lyr_prms.as_tgt_params[0].i4_quality_preset =
      static_cast<IHEVCE_QUALITY_CONFIG_T>(mQualityPreset);

  // Set GOP parameters
  params.s_coding_tools_prms.i4_max_closed_gop_period = mMaxClosedGop;
  params.s_coding_tools_prms.i4_min_closed_gop_period = mMinClosedGop;
  params.s_coding_tools_prms.i4_max_cra_open_gop_period = mMaxCraOpenGop;

  // Set Profile, Tier, and Level
  params.s_out_strm_prms.i4_codec_profile = mProfile;
  params.s_out_strm_prms.i4_codec_tier = mTier;
  if (mLevel.has_value()) {
    params.s_tgt_lyr_prms.as_tgt_params[0].i4_codec_level =
        static_cast<WORD32>(*mLevel);
  }

  // Configure reconstruction frame dumping if requested
  if (mReconMd5FilePath.has_value()) {
    params.i4_save_recon = 1;
  } else {
    params.i4_save_recon = 0;
  }
  // TODO: Remove the following once recon save is verified
  params.i4_save_recon = 0;
  return true;
}

bool EncHelper::initEncoder() {
  ihevce_static_cfg_params_t params = {};
  if (!populateStaticParams(&params)) {
    return false;
  }

  // Call native init
  if (ihevce_init(&params, &mCodec) != IHEVCE_EOK) {
    mCodec = nullptr;
    return false;
  }

  if (!mInputBuf.allocBuffer(mWidth, mHeight, /* bitDepth */ 8, mFormat)) {
    deinitEncoder();
    return false;
  }

  size_t outBufSize = std::max<size_t>((mWidth * mHeight * 3) >> 1, 2048);
  if (!mOutputBuf.allocBuffer(outBufSize)) {
    deinitEncoder();
    return false;
  }

  mIsLast = false;
  mPts = 0;
  mForceIdr = false;
  mReconMd5s.clear();
  mEncodedFrames.clear();
  return true;
}

void EncHelper::deinitEncoder() {
  if (mCodec) {
    ihevce_close(mCodec);
    mCodec = nullptr;
  }
}

void EncHelper::addReconMd5(const std::string& md5) {
  std::lock_guard<std::mutex> lock(mReconMutex);
  mReconMd5s.push_back(md5);
}

std::string EncHelper::computeReconFrameMd5(void* pv_curr_out) {
  iv_enc_recon_data_buffs_t* reconBuf =
      static_cast<iv_enc_recon_data_buffs_t*>(pv_curr_out);
  Md5Wrapper md5;
  md5.init();

  // Y plane (contiguous, size = mWidth * mHeight)
  if (reconBuf->pv_y_buf) {
    md5.update(static_cast<const uint8_t*>(reconBuf->pv_y_buf),
               mWidth * mHeight);
  }

  // Chroma planes (U and V packed contiguously in pv_cb_buf)
  if (mFormat != libhevc::test::Format::yuv400p && reconBuf->pv_cb_buf) {
    size_t uvWidth =
        (mFormat == libhevc::test::Format::yuv444p) ? mWidth : mWidth / 2;
    size_t uvHeight = (mFormat == libhevc::test::Format::yuv444p ||
                       mFormat == libhevc::test::Format::yuv422p)
                          ? mHeight
                          : mHeight / 2;
    size_t chromaSize = uvWidth * uvHeight;
    md5.update(static_cast<const uint8_t*>(reconBuf->pv_cb_buf),
               chromaSize * 2);
  }

  return md5.finalize();
}

void EncHelper::setBitrate(size_t bitrate, size_t peakBitrate) {
  mBitrate = bitrate;
  mPeakBitrate = peakBitrate;
}

void EncHelper::requestKeyFrame() { mForceIdr = true; }

bool EncHelper::readInputFrame() {
  return mYuvSource && mYuvSource->read(mInputBuf);
}

bool EncHelper::encodeHeader() {
  FrameInfo headerInfo;
  return encodeHeader(headerInfo);
}

bool EncHelper::encodeHeader(FrameInfo& headerInfo) {
  headerInfo = {};
  if (!mCodec) {
    return false;
  }

  ihevce_out_buf_t outHdr = {};
  if (ihevce_encode_header(mCodec, &outHdr) != IHEVCE_EOK) {
    return false;
  }

  headerInfo.outputPresent = (outHdr.i4_bytes_generated > 0);
  headerInfo.outputBytes = headerInfo.outputPresent
                               ? static_cast<size_t>(outHdr.i4_bytes_generated)
                               : 0;
  headerInfo.isKeyFrame = (outHdr.i4_is_key_frame != 0);
  headerInfo.avgQp = outHdr.u4_avg_qp;
  headerInfo.pts = outHdr.u8_pts;
  headerInfo.dts = outHdr.i8_dts;

  if (headerInfo.outputPresent) {
    if (headerInfo.outputBytes > mOutputBuf.capacity() &&
        !mOutputBuf.allocBuffer(headerInfo.outputBytes)) {
      return false;
    }
    std::memcpy(mOutputBuf.data(), outHdr.pu1_output_buf,
                headerInfo.outputBytes);
    mOutputBuf.setSize(headerInfo.outputBytes);
    mOutputBuf.setOffset(0);
    mBitsFile.write(mOutputBuf, headerInfo.outputBytes);
  }

  return true;
}

bool EncHelper::encodeFrame(bool& bytesProduced, bool noInput) {
  FrameInfo frameInfo;
  bool ok = encodeFrame(frameInfo, noInput);
  bytesProduced = ok && frameInfo.outputPresent && frameInfo.outputBytes > 0;
  return ok;
}

bool EncHelper::encodeFrame(FrameInfo& frameInfo, bool noInput) {
  frameInfo = {};
  if (!mCodec) {
    return false;
  }

  ihevce_inp_buf_t inpPic = {};
  ihevce_out_buf_t outPic = {};

  ihevce_inp_buf_t* pInpPic = nullptr;
  if (!noInput) {
    // Map RawBuf planes, strides, and sizes directly into inpPic
    size_t planesCount = mInputBuf.numPlanes();
    for (size_t i = 0; i < planesCount; ++i) {
      inpPic.apv_inp_planes[i] = mInputBuf.planeData(i);
      inpPic.ai4_inp_strd[i] = mInputBuf.stride(i);
      inpPic.ai4_inp_size[i] = mInputBuf.stride(i) * mInputBuf.planeHeight(i);
    }

    size_t peakBitrate = (mPeakBitrate > 0) ? mPeakBitrate : mBitrate;
    inpPic.i4_curr_bitrate = static_cast<WORD32>(mBitrate);
    inpPic.i4_curr_peak_bitrate = static_cast<WORD32>(peakBitrate);
    inpPic.u8_pts = mPts++;
    inpPic.i4_force_idr_flag = mForceIdr ? 1 : 0;
    mForceIdr = false;
    pInpPic = &inpPic;
  }

  IHEVCE_PLUGIN_STATUS_T status = ihevce_encode(mCodec, pInpPic, &outPic);
  if (status != IHEVCE_EOK) {
    return false;
  }

  frameInfo.outputPresent = (outPic.i4_bytes_generated > 0);
  frameInfo.outputBytes = frameInfo.outputPresent
                              ? static_cast<size_t>(outPic.i4_bytes_generated)
                              : 0;
  frameInfo.isKeyFrame = (outPic.i4_is_key_frame != 0);
  frameInfo.avgQp = outPic.u4_avg_qp;
  frameInfo.pts = outPic.u8_pts;
  frameInfo.dts = outPic.i8_dts;

  if (frameInfo.outputPresent) {
    if (frameInfo.outputBytes > mOutputBuf.capacity() &&
        !mOutputBuf.allocBuffer(frameInfo.outputBytes)) {
      return false;
    }
    std::memcpy(mOutputBuf.data(), outPic.pu1_output_buf,
                frameInfo.outputBytes);
    mOutputBuf.setSize(frameInfo.outputBytes);
    mOutputBuf.setOffset(0);
    mBitsFile.write(mOutputBuf, frameInfo.outputBytes);
    mEncodedFrames.push_back(frameInfo);
  }

  mIsLast = (outPic.i4_end_flag != 0);
  return true;
}

bool EncHelper::flushEncoder() {
  if (!mCodec) {
    return false;
  }

  // Loop internally and delegate to encodeFrame with noInput = true
  while (!mIsLast) {
    bool bytesProduced = false;
    if (!encodeFrame(bytesProduced, true)) {
      return false;
    }
    if (!bytesProduced) {
      break;
    }
  }

  return true;
}

bool EncHelper::finishEncoding() {
  if (!flushEncoder()) {
    return false;
  }

  mBitsFile.close();

  // Write all computed reconstruction MD5s to the output path if provided
  if (mReconMd5FilePath.has_value()) {
    std::ofstream md5File(*mReconMd5FilePath);
    if (!md5File.is_open()) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mReconMutex);
    for (const auto& md5 : mReconMd5s) {
      md5File << md5 << " 0\n";
    }
    mReconMd5s.clear();
  }

  return true;
}

bool EncHelper::encodeFile() {
  mReconMd5s.clear();
  mEncodedFrames.clear();
  mIsLast = false;
  mPts = 0;
  mForceIdr = false;

  if (!encodeHeader()) {
    return false;
  }

  while (readInputFrame()) {
    bool bytesProduced = false;
    if (!encodeFrame(bytesProduced)) {
      return false;
    }
  }

  return finishEncoding();
}
