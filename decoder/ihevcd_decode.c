/******************************************************************************
*
* Copyright (C) 2012 Ittiam Systems Pvt Ltd, Bangalore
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
/**
 *******************************************************************************
 * @file
 *  ihevcd_decode.c
 *
 * @brief
 *  Contains codecs main decode function
 *
 * @author
 *  Harish
 *
 * @par List of Functions:
 * - fill_outargs()
 * - ihevcd_decode
 * @remarks
 *  None
 *
 *******************************************************************************
 */
/*****************************************************************************/
/* File Includes                                                             */
/*****************************************************************************/
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "ihevc_typedefs.h"
#include "iv.h"
#include "ivd.h"
#include "ihevcd_cxa.h"
#include "ithread.h"

#include "ihevc_defs.h"
#include "ihevc_debug.h"
#include "ihevc_structs.h"
#include "ihevc_macros.h"
#include "ihevc_platform_macros.h"
#include "ihevc_cabac_tables.h"
#include "ihevc_disp_mgr.h"
#include "ihevc_buf_mgr.h"
#include "ihevc_dpb_mgr.h"
#include "ihevc_error.h"

#include "ihevcd_defs.h"
#include "ihevcd_function_selector.h"
#include "ihevcd_structs.h"
#include "ihevcd_error.h"
#include "ihevcd_nal.h"
#include "ihevcd_bitstream.h"
#include "ihevcd_fmt_conv.h"
#include "ihevcd_job_queue.h"
#include "ihevcd_debug.h"
#include "ihevcd_parse_slice.h"
#include "ihevcd_process_slice.h"
#include "ihevcd_ittiam_logo.h"
#include "ihevcd_profile.h"

#define NUM_FRAMES_LIMIT_ENABLED 0

#if NUM_FRAMES_LIMIT_ENABLED
#define NUM_FRAMES_LIMIT 10000
#else
#define NUM_FRAMES_LIMIT 0x7FFFFFFF
#endif

IHEVCD_ERROR_T ihevcd_check_out_buf_size(codec_t *ps_codec);
IHEVCD_ERROR_T ihevcd_fmt_conv(codec_t *ps_codec,
                               process_ctxt_t *ps_proc,
                               UWORD8 *pu1_y_dst,
                               UWORD8 *pu1_u_dst,
                               UWORD8 *pu1_v_dst,
                               WORD32 cur_row,
                               WORD32 num_rows);
WORD32 ihevcd_init(codec_t *ps_codec);

WORD32 ihevcd_allocate_dynamic_bufs(codec_t *ps_codec);
WORD32 ihevcd_free_dynamic_bufs(codec_t *ps_codec);
WORD32 ihevcd_join_threads(codec_t *ps_codec);
/*****************************************************************************/
/* Function Prototypes                                                       */
/*****************************************************************************/


/**
 *******************************************************************************
 *
 * @brief Fills output arguments for decode process
 *
 * @par   Description
 * Fills elements in the output structure based on the current state
 *
 * @param[in] ps_codec
 * Codec context
 *
 * @param[in] ps_dec_ip
 * Pointer to input structure
 *
 * @param[in] ps_dec_op
 * Pointer to output structure
 *
 * @returns none
 *
 * @remarks
 *
 *******************************************************************************
 */
static UWORD32 ihevcd_map_error(IHEVCD_ERROR_T e_error)
{
    UWORD32 error_code = 0;
    error_code = e_error;
    switch(error_code)
    {
        case IHEVCD_SUCCESS :
            break;
        case IHEVCD_INIT_NOT_DONE:
        case IHEVCD_LEVEL_UNSUPPORTED:
        case IHEVCD_NUM_REF_UNSUPPORTED:
        case IHEVCD_NUM_REORDER_UNSUPPORTED:
        case IHEVCD_NUM_EXTRA_DISP_UNSUPPORTED:
        case IHEVCD_INSUFFICIENT_MEM_MVBANK:
        case IHEVCD_INSUFFICIENT_MEM_PICBUF:
        case IHEVCD_UNSUPPORTED_CHROMA_FMT_IDC:
        case IHEVCD_UNSUPPORTED_BIT_DEPTH:
        case IVD_MEM_ALLOC_FAILED:
        case IVD_STREAM_WIDTH_HEIGHT_NOT_SUPPORTED:
            error_code |= 1 << IVD_FATALERROR;
            break;
        case IHEVCD_INVALID_DISP_STRD:
        case IHEVCD_CXA_VERS_BUF_INSUFFICIENT:
        case IHEVCD_UNSUPPORTED_VPS_ID:
        case IHEVCD_UNSUPPORTED_SPS_ID:
        case IHEVCD_UNSUPPORTED_PPS_ID:
        case IHEVCD_BUF_MGR_ERROR:
        case IHEVCD_NO_FREE_MVBANK:
        case IHEVCD_NO_FREE_PICBUF:
        case IHEVCD_SLICE_IN_HEADER_MODE:
        case IHEVCD_END_OF_SEQUENCE:
        case IVD_DEC_FRM_SKIPPED:
            break;
        default:
            break;
    }
    return error_code;
}
/**
 *******************************************************************************
 *
 * @brief Fills output arguments for decode process
 *
 * @par   Description
 * Fills elements in the output structure based on the current state
 *
 * @param[in] ps_codec
 * Codec context
 *
 * @param[in] ps_dec_ip
 * Pointer to input structure
 *
 * @param[in] ps_dec_op
 * Pointer to output structure
 *
 * @returns none
 *
 * @remarks
 *
 *******************************************************************************
 */
static void ihevcd_fill_outargs(codec_t *ps_codec,
                                void *pv_api_ip,
                                void *pv_api_op)
{

    ihevcd_cxa_video_decode_ip_t *ps_hevcd_dec_ip;
    ihevcd_cxa_video_decode_op_t *ps_hevcd_dec_op;
    ivd_video_decode_ip_t *ps_dec_ip;
    ivd_video_decode_op_t *ps_dec_op;

    ps_hevcd_dec_ip = (ihevcd_cxa_video_decode_ip_t *)pv_api_ip;
    ps_hevcd_dec_op = (ihevcd_cxa_video_decode_op_t *)pv_api_op;
    ps_dec_ip = &ps_hevcd_dec_ip->s_ivd_video_decode_ip_t;
    ps_dec_op = &ps_hevcd_dec_op->s_ivd_video_decode_op_t;

    ps_dec_op->u4_error_code = ihevcd_map_error((IHEVCD_ERROR_T)ps_codec->i4_error_code);
    ps_dec_op->u4_num_bytes_consumed = ps_dec_ip->u4_num_Bytes
                    - ps_codec->i4_bytes_remaining;
    if(ps_codec->i4_sps_done)
    {
        ps_dec_op->u4_pic_wd = ps_codec->i4_disp_wd;
        ps_dec_op->u4_pic_ht = ps_codec->i4_disp_ht;
        ps_dec_op->u4_bit_depth = ps_codec->i4_bit_depth_luma;
    }
    else
    {
        ps_dec_op->u4_pic_wd = 0;
        ps_dec_op->u4_pic_ht = 0;
        ps_dec_op->u4_bit_depth = 0;
    }

    ps_dec_op->e_pic_type = ps_codec->e_dec_pic_type;
    ps_dec_op->u4_frame_decoded_flag = ps_codec->i4_pic_present;
    ps_dec_op->u4_new_seq = 0;

    ps_dec_op->u4_output_present = 0;
    ps_dec_op->u4_progressive_frame_flag = 1;
    ps_dec_op->i4_display_index = -1;
    ps_dec_op->i4_reorder_depth = -1;
    if(ps_codec->i4_sps_done)
    {
        sps_t *ps_sps = (ps_codec->s_parse.ps_sps_base + ps_codec->i4_sps_id);
        profile_tier_lvl_info_t *ps_ptl;
        ps_ptl = &ps_sps->s_ptl;
        if((0 == ps_ptl->s_ptl_gen.i1_general_progressive_source_flag) &&
           (1 == ps_ptl->s_ptl_gen.i1_general_interlaced_source_flag))
        {
            ps_dec_op->u4_progressive_frame_flag = 0;
        }
        ps_dec_op->i4_reorder_depth = ps_codec->u4_disable_ref_retention ? 0 :
                        ps_sps->ai1_sps_max_num_reorder_pics[ps_sps->i1_sps_max_sub_layers - 1];
    }

    ps_dec_op->u4_is_ref_flag = 1;
    ps_dec_op->e_output_format = ps_codec->e_chroma_fmt;
    ps_dec_op->u4_is_ref_flag = 1;

    ps_dec_op->e4_fld_type = IV_FLD_TYPE_DEFAULT;
    ps_dec_op->u4_ts = (UWORD32)(-1);
    ps_dec_op->u4_disp_buf_id = ps_codec->i4_disp_buf_id;
    if(ps_codec->i4_flush_mode)
    {
        ps_dec_op->u4_num_bytes_consumed = 0;
        /*In the case of flush ,since no frame is decoded set pic type as invalid*/
        ps_dec_op->u4_is_ref_flag = 0;
        ps_dec_op->e_pic_type = IV_NA_FRAME;
        ps_dec_op->u4_frame_decoded_flag = 0;

    }
    ps_dec_op->s_disp_frm_buf.u4_bit_depth      = ps_dec_op->u4_bit_depth;

    /* If there is a display buffer */
    if(ps_codec->ps_disp_buf)
    {
        pic_buf_t *ps_disp_buf = ps_codec->ps_disp_buf;
#ifndef DISABLE_SEI
        sei_params_t *ps_sei = &ps_disp_buf->s_sei_params;

        if(ps_sei->i1_sei_parameters_present_flag &&
           ps_sei->i1_pic_timing_params_present_flag)
        {
            UWORD32 u4_pic_struct;
            u4_pic_struct = ps_sei->s_pic_timing_sei_params.u4_pic_struct;
            switch(u4_pic_struct)
            {
                case 1:
                    ps_dec_op->e4_fld_type = IV_TOP_FLD;
                    ps_dec_op->u4_progressive_frame_flag = 0;
                    break;
                case 2:
                    ps_dec_op->e4_fld_type = IV_BOT_FLD;
                    ps_dec_op->u4_progressive_frame_flag = 0;
                    break;
                case 0:
                default:
                    ps_dec_op->e4_fld_type = IV_FLD_TYPE_DEFAULT;
                    ps_dec_op->u4_progressive_frame_flag = 1;
                    break;
            }
        }
#endif
        ps_dec_op->i4_display_index = ps_disp_buf->i4_abs_poc;
        ps_dec_op->u4_output_present = 1;
        ps_dec_op->u4_ts = ps_disp_buf->u4_ts;
        if((ps_codec->i4_flush_mode == 0) && (ps_codec->s_parse.i4_end_of_frame == 0))
            ps_dec_op->u4_output_present = 0;
        ps_dec_op->s_disp_frm_buf.u4_y_wd = ps_codec->i4_disp_wd;
        ps_dec_op->s_disp_frm_buf.u4_y_ht = ps_codec->i4_disp_ht;

        if(ps_codec->i4_share_disp_buf)
        {
            ps_dec_op->s_disp_frm_buf.pv_y_buf = ps_disp_buf->pu1_luma;
            if(ps_codec->e_chroma_fmt != IV_YUV_420P)
            {
                ps_dec_op->s_disp_frm_buf.pv_u_buf = ps_disp_buf->pu1_chroma;
                ps_dec_op->s_disp_frm_buf.pv_v_buf = NULL;
            }
            else
            {
                WORD32 i;
                UWORD8 *pu1_u_dst = NULL, *pu1_v_dst = NULL;
                for(i = 0; i < ps_codec->i4_share_disp_buf_cnt; i++)
                {
                    WORD32 diff = ps_disp_buf->pu1_luma - ps_codec->s_disp_buffer[i].pu1_bufs[0];
                    if(diff == (ps_codec->i4_strd * PAD_TOP + PAD_LEFT))
                    {
                        pu1_u_dst = ps_codec->s_disp_buffer[i].pu1_bufs[1];
                        pu1_u_dst += (ps_codec->i4_strd * PAD_TOP) / 4 + (PAD_LEFT / 2);

                        pu1_v_dst = ps_codec->s_disp_buffer[i].pu1_bufs[2];
                        pu1_v_dst += (ps_codec->i4_strd * PAD_TOP) / 4 + (PAD_LEFT / 2);
                        break;
                    }
                }
                ps_dec_op->s_disp_frm_buf.pv_u_buf = pu1_u_dst;
                ps_dec_op->s_disp_frm_buf.pv_v_buf = pu1_v_dst;
            }
            ps_dec_op->s_disp_frm_buf.u4_y_strd = ps_codec->i4_strd;
        }
        else
        {
            ps_dec_op->s_disp_frm_buf.pv_y_buf =
                            ps_dec_ip->s_out_buffer.pu1_bufs[0];
            ps_dec_op->s_disp_frm_buf.pv_u_buf =
                            ps_dec_ip->s_out_buffer.pu1_bufs[1];
            ps_dec_op->s_disp_frm_buf.pv_v_buf =
                            ps_dec_ip->s_out_buffer.pu1_bufs[2];
            ps_dec_op->s_disp_frm_buf.u4_y_strd = ps_codec->i4_disp_strd;
        }

        if((IV_YUV_420SP_VU == ps_codec->e_chroma_fmt)
                        || (IV_YUV_420SP_UV == ps_codec->e_chroma_fmt))
        {
            ps_dec_op->s_disp_frm_buf.u4_u_strd = ALIGN2(ps_dec_op->s_disp_frm_buf.u4_y_strd);
            ps_dec_op->s_disp_frm_buf.u4_v_strd = 0;
            ps_dec_op->s_disp_frm_buf.u4_u_wd = ALIGN2(ps_dec_op->s_disp_frm_buf.u4_y_wd);
            ps_dec_op->s_disp_frm_buf.u4_v_wd = 0;
            ps_dec_op->s_disp_frm_buf.u4_u_ht = (ps_dec_op->s_disp_frm_buf.u4_y_ht + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_ht = 0;
        }
        else if(IV_YUV_420P == ps_codec->e_chroma_fmt)
        {
            ps_dec_op->s_disp_frm_buf.u4_u_strd = (ps_dec_op->s_disp_frm_buf.u4_y_strd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_strd = (ps_dec_op->s_disp_frm_buf.u4_y_strd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_u_wd = (ps_dec_op->s_disp_frm_buf.u4_y_wd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_wd = (ps_dec_op->s_disp_frm_buf.u4_y_wd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_u_ht = (ps_dec_op->s_disp_frm_buf.u4_y_ht + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_ht = (ps_dec_op->s_disp_frm_buf.u4_y_ht + 1) / 2;
        }
        else if(IV_YUV_444P == ps_codec->e_chroma_fmt)
        {
            ps_dec_op->s_disp_frm_buf.u4_u_strd = ps_dec_op->s_disp_frm_buf.u4_y_strd;
            ps_dec_op->s_disp_frm_buf.u4_v_strd = ps_dec_op->s_disp_frm_buf.u4_y_strd;
            ps_dec_op->s_disp_frm_buf.u4_u_wd = ps_dec_op->s_disp_frm_buf.u4_y_wd;
            ps_dec_op->s_disp_frm_buf.u4_v_wd = ps_dec_op->s_disp_frm_buf.u4_y_wd;
            ps_dec_op->s_disp_frm_buf.u4_u_ht = ps_dec_op->s_disp_frm_buf.u4_y_ht;
            ps_dec_op->s_disp_frm_buf.u4_v_ht = ps_dec_op->s_disp_frm_buf.u4_y_ht;
        }
        else if(IV_GRAY == ps_codec->e_chroma_fmt)
        {
            ps_dec_op->s_disp_frm_buf.u4_u_strd = 0;
            ps_dec_op->s_disp_frm_buf.u4_v_strd = 0;
            ps_dec_op->s_disp_frm_buf.u4_u_wd = 0;
            ps_dec_op->s_disp_frm_buf.u4_v_wd = 0;
            ps_dec_op->s_disp_frm_buf.u4_u_ht = 0;
            ps_dec_op->s_disp_frm_buf.u4_v_ht = 0;
        }
        else if(IV_YUV_422P == ps_codec->e_chroma_fmt)
        {
            ps_dec_op->s_disp_frm_buf.u4_u_strd = (ps_dec_op->s_disp_frm_buf.u4_y_strd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_strd = (ps_dec_op->s_disp_frm_buf.u4_y_strd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_u_wd = (ps_dec_op->s_disp_frm_buf.u4_y_wd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_v_wd = (ps_dec_op->s_disp_frm_buf.u4_y_wd + 1) / 2;
            ps_dec_op->s_disp_frm_buf.u4_u_ht = ps_dec_op->s_disp_frm_buf.u4_y_ht;
            ps_dec_op->s_disp_frm_buf.u4_v_ht = ps_dec_op->s_disp_frm_buf.u4_y_ht;
        }

    }
    else if(ps_codec->i4_flush_mode)
    {
        ps_dec_op->u4_error_code = IHEVCD_END_OF_SEQUENCE;
        /* Come out of flush mode and reset parser POC state so a post-flush
         * IDR/CRA frame is not ignored as a duplicate slice. */
        ps_codec->i4_flush_mode = 0;
        ps_codec->i4_prev_poc_msb = 0;
        ps_codec->i4_prev_poc_lsb = -1;
        ps_codec->i4_max_prev_poc_lsb = -1;
        ps_codec->s_parse.i4_abs_pic_order_cnt = -1;
        ps_codec->i4_slice_error = 0;
    }

    if(ps_codec->u1_enable_cu_info && ps_dec_op->u4_output_present)
    {
        WORD32 info_map_dst_strd = ALIGN8(ps_codec->i4_wd) >> 3;
        WORD32 info_map_src_strd = ALIGN64(ps_codec->i4_wd) >> 3;
        WORD32 info_map_ht = ALIGN8(ps_codec->i4_ht);
        UWORD32 info_map_size = (ALIGN8(ps_codec->i4_wd) * info_map_ht) >> 6;
        WORD32 vert_8x8;
        UWORD8 *pu1_out_qp_map, *pu1_qp_map;
        UWORD8 *pu1_out_blk_type_map, *pu1_type_map;

        if(ps_hevcd_dec_ip->pu1_8x8_blk_qp_map)
        {
            ps_hevcd_dec_op->pu1_8x8_blk_qp_map = ps_hevcd_dec_ip->pu1_8x8_blk_qp_map;
            ps_hevcd_dec_op->u4_8x8_blk_qp_map_size = info_map_size;

            pu1_out_qp_map = ps_hevcd_dec_op->pu1_8x8_blk_qp_map;
            pu1_qp_map = ps_codec->as_buf_id_info_map[ps_codec->i4_disp_buf_id].pu1_qp_map;
            for(vert_8x8 = 0; vert_8x8 < info_map_ht; vert_8x8++)
            {
                memcpy(pu1_out_qp_map, pu1_qp_map, info_map_dst_strd);
                pu1_out_qp_map += info_map_dst_strd;
                pu1_qp_map += info_map_src_strd;
            }
        }

        if(ps_hevcd_dec_ip->pu1_8x8_blk_type_map)
        {
            ps_hevcd_dec_op->pu1_8x8_blk_type_map = ps_hevcd_dec_ip->pu1_8x8_blk_type_map;
            ps_hevcd_dec_op->u4_8x8_blk_type_map_size = info_map_size;

            pu1_out_blk_type_map = ps_hevcd_dec_op->pu1_8x8_blk_type_map;
            pu1_type_map =
                ps_codec->as_buf_id_info_map[ps_codec->i4_disp_buf_id].pu1_cu_type_map;
            for(vert_8x8 = 0; vert_8x8 < info_map_ht; vert_8x8++)
            {
                memcpy(pu1_out_blk_type_map, pu1_type_map, info_map_dst_strd);
                pu1_out_blk_type_map += info_map_dst_strd;
                pu1_type_map += info_map_src_strd;
            }
        }
    }
}

/**
 *******************************************************************************
 *
 * @brief
 *  Safely parse an unsigned Exp-Golomb code during NAL pre-scan
 *
 * @par Description:
 *  Guards against all-zero words (which would produce CLZ(0) == 32 in
 *  ihevcd_uev) and enforces a maximum leading-zero count so malformed headers
 *  cannot over-read the local stack buffer.
 *
 * @param[in] ps_bitstrm
 *  Pointer to local bitstream structure
 *
 * @param[in] u4_max_clz
 *  Maximum allowed leading-zero count
 *
 * @param[out] pu4_val
 *  Decoded unsigned Exp-Golomb value on success
 *
 * @returns  1 on success, 0 on invalid/truncated code
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_uev(bitstrm_t *ps_bitstrm,
                                 UWORD32 u4_max_clz,
                                 UWORD32 *pu4_val)
{
    UWORD32 u4_bits_read;
    UWORD32 u4_clz;

    BITS_NXT32(u4_bits_read,
               ps_bitstrm->pu4_buf,
               ps_bitstrm->u4_bit_ofst,
               ps_bitstrm->u4_cur_word,
               ps_bitstrm->u4_nxt_word);

    if(0 == u4_bits_read)
    {
        return 0;
    }

    u4_clz = CLZ(u4_bits_read);
    if(u4_clz > u4_max_clz)
    {
        return 0;
    }

    *pu4_val = ihevcd_uev(ps_bitstrm);
    return 1;
}

/**
 *******************************************************************************
 *
 * @brief
 *  Extract a short emulation-prevention-removed header prefix from a NAL
 *
 * @par Description:
 *  Copies up to i4_max_dst RBSP bytes from pu1_src into pu1_dst while stripping
 *  emulation prevention bytes and stopping if a start code prefix is reached.
 *
 * @param[in] pu1_src
 *  Pointer to the first byte of the NAL unit (after its start code)
 *
 * @param[in] i4_rem
 *  Number of bytes remaining in the input buffer from pu1_src
 *
 * @param[out] pu1_dst
 *  Destination buffer (caller-zeroed with tail padding for bitstream reads)
 *
 * @param[in] i4_max_dst
 *  Maximum number of RBSP bytes to write into pu1_dst
 *
 * @returns  Number of RBSP bytes written to pu1_dst
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_extract_hdr_rbsp(UWORD8 *pu1_src,
                                              WORD32 i4_rem,
                                              UWORD8 *pu1_dst,
                                              WORD32 i4_max_dst)
{
    WORD32 src_cnt = 0;
    WORD32 dst_cnt = 0;
    WORD32 zero_cnt = 0;
    WORD32 max_src = MIN(i4_rem, i4_max_dst + (i4_max_dst >> 1));

    while((src_cnt < max_src) && (dst_cnt < i4_max_dst))
    {
        UWORD8 u1_byte = pu1_src[src_cnt++];
        if(zero_cnt >= NUM_ZEROS_BEFORE_START_CODE)
        {
            if(START_CODE_PREFIX_BYTE == u1_byte)
            {
                dst_cnt -= zero_cnt;
                if(dst_cnt < 0)
                {
                    dst_cnt = 0;
                }
                break;
            }
            else if(EMULATION_PREVENT_BYTE == u1_byte)
            {
                zero_cnt = 0;
                continue;
            }
        }
        pu1_dst[dst_cnt++] = u1_byte;
        if(0 == u1_byte)
        {
            zero_cnt++;
        }
        else
        {
            zero_cnt = 0;
        }
    }

    return dst_cnt;
}

/**
 *******************************************************************************
 *
 * @brief
 *  Parse first CTB address and slice type from a pre-scanned slice header
 *
 * @par Description:
 *  Read-only parse of slice_pic_parameter_set_id, dependent_slice_flag,
 *  slice_segment_address, and slice_type using already-valid SPS/PPS in
 *  ps_codec without mutating decoder state.
 *
 * @param[in] ps_codec
 *  Pointer to codec context (read-only)
 *
 * @param[in,out] ps_bitstrm
 *  Local bitstream positioned immediately after first_slice_in_pic_flag
 *
 * @param[in] i1_nal_unit_type
 *  NAL unit type of the slice
 *
 * @param[in] i4_first_slice_in_pic_flag
 *  Parsed first_slice_segment_in_pic_flag
 *
 * @param[in,out] pi1_prev_indep_slice_type
 *  Tracks previous independent slice type for dependent slices
 *
 * @param[out] pi4_first_ctb_in_slice
 *  First CTB address in slice (unchanged if unavailable/invalid)
 *
 * @param[out] pi1_slice_type
 *  Slice type (unchanged if unavailable/invalid)
 *
 *******************************************************************************
 */
static void ihevcd_prescan_slice_fields(codec_t *ps_codec,
                                        bitstrm_t *ps_bitstrm,
                                        WORD8 i1_nal_unit_type,
                                        WORD32 i4_first_slice_in_pic_flag,
                                        WORD8 *pi1_prev_indep_slice_type,
                                        WORD32 *pi4_first_ctb_in_slice,
                                        WORD8 *pi1_slice_type)
{
    UWORD32 u4_pps_id;
    UWORD32 u4_slice_type;
    WORD32 i4_dep_slice_flag = 0;
    pps_t *ps_pps;
    sps_t *ps_sps;

    if((NAL_BLA_W_LP <= i1_nal_unit_type) &&
       (NAL_RSV_RAP_VCL23 >= i1_nal_unit_type))
    {
        ihevcd_bits_flush(ps_bitstrm, 1);
    }

    if(!ihevcd_prescan_uev(ps_bitstrm, 6, &u4_pps_id) ||
       (u4_pps_id > (UWORD32)(MAX_PPS_CNT - 2)))
    {
        return;
    }

    ps_pps = ps_codec->s_parse.ps_pps_base + u4_pps_id;
    if(!ps_pps->i1_pps_valid)
    {
        return;
    }

    ps_sps = ps_codec->s_parse.ps_sps_base + ps_pps->i1_sps_id;
    if(!ps_sps->i1_sps_valid || (ps_sps->i4_pic_size_in_ctb <= 0))
    {
        return;
    }

    if(!i4_first_slice_in_pic_flag)
    {
        if(ps_pps->i1_dependent_slice_enabled_flag)
        {
            i4_dep_slice_flag = (WORD32)ihevcd_bits_get(ps_bitstrm, 1);
        }

        if(ps_sps->i4_pic_size_in_ctb > 1)
        {
            WORD32 num_bits = 32 - CLZ((UWORD32)(ps_sps->i4_pic_size_in_ctb - 1));
            UWORD32 u4_addr = ihevcd_bits_get(ps_bitstrm, (UWORD32)num_bits);
            if((WORD32)u4_addr >= ps_sps->i4_pic_size_in_ctb)
            {
                return;
            }
            *pi4_first_ctb_in_slice = (WORD32)u4_addr;
        }
        else
        {
            *pi4_first_ctb_in_slice = 0;
        }
    }

    if(i4_dep_slice_flag)
    {
        *pi1_slice_type = *pi1_prev_indep_slice_type;
        return;
    }

    if((ps_pps->i1_num_extra_slice_header_bits > 0) &&
       (ps_pps->i1_num_extra_slice_header_bits <= 7))
    {
        ihevcd_bits_flush(ps_bitstrm,
                          (UWORD32)ps_pps->i1_num_extra_slice_header_bits);
    }

    if(ihevcd_prescan_uev(ps_bitstrm, 2, &u4_slice_type) && (u4_slice_type <= 2))
    {
        *pi1_slice_type = (WORD8)u4_slice_type;
        if((i1_nal_unit_type >= NAL_BLA_W_LP) &&
           (i1_nal_unit_type <= NAL_RSV_RAP_VCL23))
        {
            *pi1_slice_type = ISLICE;
        }
        *pi1_prev_indep_slice_type = *pi1_slice_type;
    }
}

/**
 *******************************************************************************
 *
 * @brief
 *  Check if a NAL unit type is a decoded VCL slice type
 *
 * @param[in] i1_nal_unit_type
 *  NAL unit type
 *
 * @returns  1 if VCL slice type handled by decoder, 0 otherwise
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_is_vcl_slice_nal(WORD8 i1_nal_unit_type)
{
    return (((i1_nal_unit_type >= NAL_TRAIL_N) && (i1_nal_unit_type <= NAL_RASL_R)) ||
            ((i1_nal_unit_type >= NAL_BLA_W_LP) && (i1_nal_unit_type <= NAL_CRA)));
}

/**
 *******************************************************************************
 *
 * @brief
 *  Parse a pre-extracted slice RBSP header prefix
 *
 * @par Description:
 *  Checks first_slice_segment_in_pic_flag for picture boundaries and parses
 *  first CTB address and slice type using active SPS/PPS without modifying
 *  decoder state.
 *
 * @param[in] ps_codec
 *  Pointer to codec context (read-only)
 *
 * @param[in] pu1_rbsp
 *  Zero-padded, 4-byte-aligned RBSP buffer starting at the 2-byte NAL header
 *
 * @param[in] i4_rbsp_len
 *  Number of valid RBSP bytes in pu1_rbsp
 *
 * @param[in] i1_nal_unit_type
 *  NAL unit type of the slice
 *
 * @param[in] i4_slice_cnt
 *  Number of slices already seen in the current picture
 *
 * @param[in,out] pi1_prev_indep_slice_type
 *  Previous independent slice type for dependent slices
 *
 * @param[out] pi4_first_ctb_in_slice
 *  First CTB address in slice (-1 if unavailable)
 *
 * @param[out] pi1_slice_type
 *  Slice type (-1 if unavailable)
 *
 * @returns  1 if this slice belongs to the current picture,
 *           0 if the NAL header is truncated (< 3 RBSP bytes),
 *          -1 if this slice begins the next picture
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_slice_rbsp(codec_t *ps_codec,
                                        UWORD8 *pu1_rbsp,
                                        WORD32 i4_rbsp_len,
                                        WORD8 i1_nal_unit_type,
                                        WORD32 i4_slice_cnt,
                                        WORD8 *pi1_prev_indep_slice_type,
                                        WORD32 *pi4_first_ctb_in_slice,
                                        WORD8 *pi1_slice_type)
{
    bitstrm_t s_bitstrm;
    WORD32 first_slice_in_pic_flag;

    if(i4_rbsp_len < 3)
    {
        return 0;
    }

    ihevcd_bits_init(&s_bitstrm, pu1_rbsp, (UWORD32)i4_rbsp_len);
    ihevcd_bits_flush(&s_bitstrm, 16);

    first_slice_in_pic_flag = (WORD32)ihevcd_bits_get(&s_bitstrm, 1);
    if((i4_slice_cnt > 0) && (1 == first_slice_in_pic_flag))
    {
        return -1;
    }

    if(first_slice_in_pic_flag)
    {
        *pi4_first_ctb_in_slice = 0;
    }

    ihevcd_prescan_slice_fields(ps_codec, &s_bitstrm, i1_nal_unit_type,
                                first_slice_in_pic_flag,
                                pi1_prev_indep_slice_type,
                                pi4_first_ctb_in_slice,
                                pi1_slice_type);

    return 1;
}

/**
 *******************************************************************************
 *
 * @brief
 *  Inspect a single base-layer VCL slice NAL during picture pre-scan
 *
 * @par Description:
 *  Extracts a short header prefix into a local stack buffer and delegates to
 *  ihevcd_prescan_slice_rbsp().
 *
 * @param[in] ps_codec
 *  Pointer to codec context (read-only)
 *
 * @param[in] pu1_nal
 *  Pointer to the first byte of the slice NAL (after its start code)
 *
 * @param[in] i4_rem
 *  Bytes remaining in the input buffer from pu1_nal
 *
 * @param[in] i1_nal_unit_type
 *  NAL unit type of the slice
 *
 * @param[in] i4_slice_cnt
 *  Number of slices already seen in the current picture
 *
 * @param[in,out] pi1_prev_indep_slice_type
 *  Previous independent slice type for dependent slices
 *
 * @param[out] pi4_first_ctb_in_slice
 *  First CTB address in slice (-1 if unavailable)
 *
 * @param[out] pi1_slice_type
 *  Slice type (-1 if unavailable)
 *
 * @returns  1 if this slice belongs to the current picture,
 *           0 if the NAL header is truncated (< 3 RBSP bytes),
 *          -1 if this slice begins the next picture
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_slice_nal(codec_t *ps_codec,
                                       UWORD8 *pu1_nal,
                                       WORD32 i4_rem,
                                       WORD8 i1_nal_unit_type,
                                       WORD32 i4_slice_cnt,
                                       WORD8 *pi1_prev_indep_slice_type,
                                       WORD32 *pi4_first_ctb_in_slice,
                                       WORD8 *pi1_slice_type)
{
    UWORD32 au4_hdr_buf[8];
    UWORD8 *pu1_hdr_buf = (UWORD8 *)au4_hdr_buf;
    WORD32 dst_cnt;

    memset(au4_hdr_buf, 0, sizeof(au4_hdr_buf));
    dst_cnt = ihevcd_prescan_extract_hdr_rbsp(pu1_nal, i4_rem, pu1_hdr_buf, 16);

    return ihevcd_prescan_slice_rbsp(ps_codec, pu1_hdr_buf, dst_cnt,
                                     i1_nal_unit_type, i4_slice_cnt,
                                     pi1_prev_indep_slice_type,
                                     pi4_first_ctb_in_slice,
                                     pi1_slice_type);
}

/**
 *******************************************************************************
 *
 * @brief
 *  Check if a non-VCL NAL unit type marks an access unit boundary
 *
 * @param[in] i1_nal_unit_type
 *  NAL unit type
 *
 * @returns  1 if the NAL unit type starts/ends an access unit, 0 otherwise
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_is_au_delim_nal(WORD8 i1_nal_unit_type)
{
    switch(i1_nal_unit_type)
    {
        case NAL_VPS:
        case NAL_SPS:
        case NAL_PPS:
        case NAL_AUD:
        case NAL_EOS:
        case NAL_EOB:
        case NAL_PREFIX_SEI:
            return 1;
        default:
            return 0;
    }
}

/**
 *******************************************************************************
 *
 * @brief
 *  Pre-scan NAL units belonging to the current picture from the first VCL slice
 *
 * @par Description:
 *  Invoked once the decode loop reaches the first base-layer VCL slice of a
 *  picture (after any preceding VPS/SPS/PPS in the buffer have been parsed,
 *  and before ihevcd_parse_pic_init() starts worker threads). Populates
 *  ps_codec->as_nal_info[0] from the already-de-emulated first slice and scans
 *  remaining start codes in the picture up to MAX_SLICE_HDR_CNT entries.
 *
 * @param[in,out] ps_codec
 *  Pointer to codec context (only as_nal_info and i4_num_nal_info are written)
 *
 * @param[in] pu1_inp_buf_base
 *  Base pointer of the input bitstream buffer for this decode call
 *
 * @param[in] i4_first_nal_ofst
 *  Absolute offset of the first slice NAL (after start code) from pu1_inp_buf_base
 *
 * @param[in] pu1_first_nal_rbsp
 *  Emulation-prevention-removed RBSP of the first slice NAL
 *
 * @param[in] i4_first_nal_rbsp_len
 *  Length of pu1_first_nal_rbsp in bytes
 *
 * @param[in] pu1_next_buf
 *  Pointer to the remaining input bytes immediately following the first slice
 *
 * @param[in] i4_rem
 *  Number of bytes remaining from pu1_next_buf
 *
 * @returns  Number of base-layer VCL slices found in the current picture
 *           (capped at MAX_SLICE_HDR_CNT + 1)
 *
 *******************************************************************************
 */
static WORD32 ihevcd_prescan_pic_nals(codec_t *ps_codec,
                                      UWORD8 *pu1_inp_buf_base,
                                      WORD32 i4_first_nal_ofst,
                                      UWORD8 *pu1_first_nal_rbsp,
                                      WORD32 i4_first_nal_rbsp_len,
                                      UWORD8 *pu1_next_buf,
                                      WORD32 i4_rem)
{
    UWORD8 *pu1_buf = pu1_next_buf;
    WORD32 rem = i4_rem;
    WORD32 slice_cnt = 0;
    WORD8 i1_prev_indep_slice_type = -1;

    ps_codec->i4_num_nal_info = 0;

    /* Populate entry 0 from the already-de-emulated first base-layer VCL slice */
    {
        UWORD32 au4_hdr_buf[8];
        UWORD8 *pu1_hdr_buf = (UWORD8 *)au4_hdr_buf;
        WORD32 copy_len = MIN(i4_first_nal_rbsp_len, 16);
        WORD8 i1_nal_unit_type = (WORD8)((pu1_first_nal_rbsp[0] >> 1) & 0x3F);
        WORD32 i4_first_ctb_in_slice = -1;
        WORD8 i1_slice_type = -1;
        nal_info_t *ps_nal_info;

        memset(au4_hdr_buf, 0, sizeof(au4_hdr_buf));
        memcpy(pu1_hdr_buf, pu1_first_nal_rbsp, (size_t)copy_len);

        slice_cnt = ihevcd_prescan_slice_rbsp(ps_codec, pu1_hdr_buf, copy_len,
                                              i1_nal_unit_type, 0,
                                              &i1_prev_indep_slice_type,
                                              &i4_first_ctb_in_slice,
                                              &i1_slice_type);

        ps_nal_info = &ps_codec->as_nal_info[ps_codec->i4_num_nal_info++];
        ps_nal_info->i4_nal_ofst = i4_first_nal_ofst;
        ps_nal_info->i4_first_ctb_in_slice = i4_first_ctb_in_slice;
        ps_nal_info->i1_slice_type = i1_slice_type;
    }

    while(MIN_START_CODE_LEN < rem)
    {
        WORD32 ofst;
        WORD32 nal_start_ofst;
        WORD32 i4_first_ctb_in_slice = -1;
        WORD8 i1_slice_type = -1;

        ofst = ihevcd_nal_search_start_code(pu1_buf, rem);
        if(ofst >= rem)
        {
            break;
        }

        pu1_buf += ofst;
        rem -= ofst;
        nal_start_ofst = (WORD32)(pu1_buf - pu1_inp_buf_base);

        if(rem >= 2)
        {
            WORD8 i1_nal_unit_type = (WORD8)((pu1_buf[0] >> 1) & 0x3F);
            WORD8 i1_nuh_layer_id = (WORD8)(((pu1_buf[0] & 0x01) << 5) |
                                            ((pu1_buf[1] >> 3) & 0x1F));

            if(0 == i1_nuh_layer_id)
            {
                if(ihevcd_prescan_is_vcl_slice_nal(i1_nal_unit_type))
                {
                    WORD32 status = ihevcd_prescan_slice_nal(ps_codec, pu1_buf, rem,
                                                             i1_nal_unit_type, slice_cnt,
                                                             &i1_prev_indep_slice_type,
                                                             &i4_first_ctb_in_slice,
                                                             &i1_slice_type);
                    if(status < 0)
                    {
                        break;
                    }
                    slice_cnt += status;
                }
                else if(ihevcd_prescan_is_au_delim_nal(i1_nal_unit_type))
                {
                    break;
                }
            }
        }

        if(ps_codec->i4_num_nal_info < MAX_SLICE_HDR_CNT)
        {
            nal_info_t *ps_nal_info = &ps_codec->as_nal_info[ps_codec->i4_num_nal_info++];
            ps_nal_info->i4_nal_ofst = nal_start_ofst;
            ps_nal_info->i4_first_ctb_in_slice = i4_first_ctb_in_slice;
            ps_nal_info->i1_slice_type = i1_slice_type;
        }

        if(slice_cnt > MAX_SLICE_HDR_CNT)
        {
            break;
        }
    }

    return slice_cnt;
}

/**
 *******************************************************************************
 *
 * @brief
 *  Codec process call
 *
 * @par Description:
 *  Codec process call  Tests for few error checks  Handle flush and decode
 * header related code  Parse bitstream for start codes  For each NAL unit
 * call decode NAL function  Once a complete frame is decoded (in frame
 * decode mode)  Fill output arguments and return
 *
 * @param[in] ps_codec_obj
 *  Pointer to codec object at API level
 *
 * @param[in] pv_api_ip
 *  Pointer to input argument structure
 *
 * @param[in] pv_api_op
 *  Pointer to output argument structure
 *
 * @returns  Status
 *
 * @remarks
 *
 *
 *******************************************************************************
 */
WORD32 ihevcd_decode(iv_obj_t *ps_codec_obj, void *pv_api_ip, void *pv_api_op)
{
    WORD32 ret = IV_SUCCESS;
    codec_t *ps_codec = (codec_t *)(ps_codec_obj->pv_codec_handle);
    ihevcd_cxa_video_decode_ip_t s_hevcd_dec_ip = {};
    ihevcd_cxa_video_decode_ip_t *ps_hevcd_dec_ip;
    ihevcd_cxa_video_decode_op_t *ps_hevcd_dec_op;
    ivd_video_decode_ip_t *ps_dec_ip;
    ivd_video_decode_op_t *ps_dec_op;

    WORD32 proc_idx = 0;
    WORD32 prev_proc_idx = 0;
    WORD32 frm_skipped = 0;
    WORD32 prescan_done = 0;
    UWORD8 *pu1_inp_buf_base = NULL;

    /* Initialize error code */
    ps_codec->i4_error_code = 0;
    /* Initialize bytes remaining */
    ps_codec->i4_bytes_remaining = 0;

    ps_dec_ip = (ivd_video_decode_ip_t *)pv_api_ip;
    memcpy(&s_hevcd_dec_ip, ps_dec_ip, ps_dec_ip->u4_size);
    s_hevcd_dec_ip.s_ivd_video_decode_ip_t.u4_size = sizeof(ihevcd_cxa_video_decode_ip_t);

    ps_hevcd_dec_ip = &s_hevcd_dec_ip;
    ps_dec_ip = &ps_hevcd_dec_ip->s_ivd_video_decode_ip_t;

    ps_hevcd_dec_op = (ihevcd_cxa_video_decode_op_t *)pv_api_op;
    ps_dec_op = &ps_hevcd_dec_op->s_ivd_video_decode_op_t;

    {
        UWORD32 u4_size = ps_dec_op->u4_size;
        memset(ps_hevcd_dec_op, 0, u4_size);
        ps_dec_op->u4_size = u4_size; //Restore size field
    }
    if(ps_codec->i4_init_done != 1)
    {
        ps_dec_op->u4_error_code |= 1 << IVD_FATALERROR;
        ps_dec_op->u4_error_code |= IHEVCD_INIT_NOT_DONE;
        return IV_FAIL;
    }

    if(ps_codec->u4_pic_cnt >= NUM_FRAMES_LIMIT)
    {
        ps_dec_op->u4_error_code |= 1 << IVD_FATALERROR;
        ps_dec_op->u4_error_code |= IHEVCD_NUM_FRAMES_LIMIT_REACHED;
        return IV_FAIL;
    }

    if(ps_codec->u1_enable_cu_info && ps_codec->i4_sps_done)
    {
        UWORD32 blk_qp_map_size = ps_hevcd_dec_ip->u4_8x8_blk_qp_map_size;
        UWORD32 blk_type_map_size = ps_hevcd_dec_ip->u4_8x8_blk_type_map_size;
        UWORD32 blk_8x8_map_size = (ALIGN8(ps_codec->i4_wd) * ALIGN8(ps_codec->i4_ht)) >> 6;

        if ((ps_hevcd_dec_ip->pu1_8x8_blk_qp_map && blk_qp_map_size < blk_8x8_map_size) ||
            (ps_hevcd_dec_ip->pu1_8x8_blk_type_map && blk_type_map_size < blk_8x8_map_size))
        {
            ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
            ps_dec_op->u4_error_code |= IHEVCD_INSUFFICIENT_METADATA_BUFFER;
            return IV_FAIL;
        }
     }

    /* If reset flag is set, flush the existing buffers */
    if(ps_codec->i4_reset_flag)
    {
        ps_codec->i4_flush_mode = 1;
    }

    /*Data memory barries instruction,so that bitstream write by the application is complete*/
    //arm_dsb();
    /* In case the decoder is not in flush mode check for input buffer validity */
    if(0 == ps_codec->i4_flush_mode)
    {
        if(ps_dec_ip->pv_stream_buffer == NULL)
        {
            ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
            ps_dec_op->u4_error_code |= IVD_DEC_FRM_BS_BUF_NULL;
            return IV_FAIL;
        }
        if(ps_dec_ip->u4_num_Bytes <= MIN_START_CODE_LEN)
        {
            if((WORD32)ps_dec_ip->u4_num_Bytes > 0)
                ps_dec_op->u4_num_bytes_consumed = ps_dec_ip->u4_num_Bytes;
            else
                ps_dec_op->u4_num_bytes_consumed = 0;

            ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
            ps_dec_op->u4_error_code |= IVD_DEC_NUMBYTES_INV;
            return IV_FAIL;

        }
    }

#ifdef APPLY_CONCEALMENT
    {
        WORD32 num_mbs;

        num_mbs = (ps_codec->i4_wd * ps_codec->i4_ht + 255) >> 8;
        /* Reset MB Count at the beginning of every process call */
        ps_codec->mb_count = 0;
        memset(ps_codec->mb_map, 0, ((num_mbs + 7) >> 3));
    }
#endif

    if(0 == ps_codec->i4_share_disp_buf && ps_codec->i4_header_mode == 0)
    {
        UWORD32 i;
        if((ps_dec_ip->s_out_buffer.u4_num_bufs <= 0) ||
           (ps_dec_ip->s_out_buffer.u4_num_bufs > IVD_VIDDEC_MAX_IO_BUFFERS))
        {
            ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
            ps_dec_op->u4_error_code |= IVD_DISP_FRM_ZERO_OP_BUFS;
            return IV_FAIL;
        }

        for(i = 0; i < ps_dec_ip->s_out_buffer.u4_num_bufs; i++)
        {
            if(ps_dec_ip->s_out_buffer.pu1_bufs[i] == NULL)
            {
                ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
                ps_dec_op->u4_error_code |= IVD_DISP_FRM_OP_BUF_NULL;
                return IV_FAIL;
            }

            if(ps_dec_ip->s_out_buffer.u4_min_out_buf_size[i] == 0)
            {
                ps_dec_op->u4_error_code |= 1 << IVD_UNSUPPORTEDPARAM;
                ps_dec_op->u4_error_code |= IVD_DISP_FRM_ZERO_OP_BUF_SIZE;
                return IV_FAIL;
            }
        }
    }

    ps_codec->ps_out_buffer = &ps_dec_ip->s_out_buffer;
    ps_codec->u4_ts = ps_dec_ip->u4_ts;
    if(ps_codec->i4_flush_mode)
    {

        ps_dec_op->u4_pic_wd = ps_codec->i4_disp_wd;
        ps_dec_op->u4_pic_ht = ps_codec->i4_disp_ht;

        ps_dec_op->u4_new_seq = 0;

        ps_codec->ps_disp_buf = (pic_buf_t *)ihevc_disp_mgr_get(
                        (disp_mgr_t *)ps_codec->pv_disp_buf_mgr, &ps_codec->i4_disp_buf_id);
        /* In case of non-shared mode, then convert/copy the frame to output buffer */
        /* Only if the codec is in non-shared mode or in shared mode but needs 420P output */
        if((ps_codec->ps_disp_buf)
                        && ((0 == ps_codec->i4_share_disp_buf)
                                        || (IV_YUV_420P
                                                        == ps_codec->e_chroma_fmt)))
        {

            process_ctxt_t *ps_proc = &ps_codec->as_process[prev_proc_idx];
            if(0 == ps_proc->i4_init_done)
            {
                ihevcd_init_proc_ctxt(ps_proc, 0);
            }

            /* Output buffer check */
            ret = ihevcd_check_out_buf_size(ps_codec);
            RETURN_IF((ret != (IHEVCD_ERROR_T)IHEVCD_SUCCESS), ret);

            /* Set remaining number of rows to be processed */
            ret = ihevcd_fmt_conv(ps_codec, &ps_codec->as_process[prev_proc_idx],
                                  ps_dec_ip->s_out_buffer.pu1_bufs[0],
                                  ps_dec_ip->s_out_buffer.pu1_bufs[1],
                                  ps_dec_ip->s_out_buffer.pu1_bufs[2], 0,
                                  ps_codec->i4_disp_ht);

            ihevc_buf_mgr_release((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                  ps_codec->i4_disp_buf_id, BUF_MGR_DISP);
        }

        ihevcd_fill_outargs(ps_codec, ps_hevcd_dec_ip, ps_hevcd_dec_op);

        if(1 == ps_dec_op->u4_output_present)
        {
            WORD32 xpos = ps_codec->i4_disp_wd - 32 - LOGO_WD;
            WORD32 ypos = ps_codec->i4_disp_ht - 32 - LOGO_HT;

            if(ypos < 0)
                ypos = 0;

            if(xpos < 0)
                xpos = 0;

            INSERT_LOGO(ps_dec_ip->s_out_buffer.pu1_bufs[0],
                        ps_dec_ip->s_out_buffer.pu1_bufs[1],
                        ps_dec_ip->s_out_buffer.pu1_bufs[2], ps_codec->i4_disp_strd,
                        xpos,
                        ypos,
                        ps_codec->e_chroma_fmt,
                        ps_codec->i4_disp_wd,
                        ps_codec->i4_disp_ht);
        }


        if(NULL == ps_codec->ps_disp_buf)
        {
            /* If in flush mode and there are no more buffers to flush,
             * check for the reset flag and reset the decoder */
            if(ps_codec->i4_reset_flag)
            {
                ihevcd_init(ps_codec);
            }
            return (IV_FAIL);
        }

        return (IV_SUCCESS);

    }
    /* In case of shared mode, check if there is a free buffer for reconstruction */
    if((0 == ps_codec->i4_header_mode) && (1 == ps_codec->i4_share_disp_buf))
    {
        WORD32 buf_status;
        buf_status = 1;
        if(ps_codec->pv_pic_buf_mgr)
            buf_status = ihevc_buf_mgr_check_free((buf_mgr_t *)ps_codec->pv_pic_buf_mgr);

        /* If there is no free buffer, then return with an error code */
        if(0 == buf_status)
        {
            ps_dec_op->u4_error_code = IVD_DEC_REF_BUF_NULL;
            ps_dec_op->u4_error_code |= (1 << IVD_UNSUPPORTEDPARAM);
            return IV_FAIL;
        }
    }
    ps_codec->i4_bytes_remaining = ps_dec_ip->u4_num_Bytes;
    ps_codec->pu1_inp_bitsbuf = (UWORD8 *)ps_dec_ip->pv_stream_buffer;
    pu1_inp_buf_base = ps_codec->pu1_inp_bitsbuf;
    ps_codec->i4_num_nal_info = 0;
    ps_codec->s_parse.i4_cur_nal_info_idx = 0;
    ps_codec->s_parse.i4_end_of_frame = 0;

    ps_codec->i4_pic_present = 0;
    ps_codec->i4_slice_error = 0;
    ps_codec->ps_disp_buf = NULL;
    ps_codec->e_dec_pic_type = IV_NA_FRAME;

    while(MIN_START_CODE_LEN < ps_codec->i4_bytes_remaining)
    {
        WORD32 nal_len;
        WORD32 nal_ofst;
        WORD32 bits_len;
        WORD32 cur_ofst;

        if(ps_codec->i4_slice_error)
        {
            /* Use masked index to support wrap-around in the 256-entry ring buffer */
            slice_header_t *ps_slice_hdr_next = ps_codec->s_parse.ps_slice_hdr_base +
                            ((ps_codec->s_parse.i4_cur_slice_idx + 1) & (MAX_SLICE_HDR_CNT - 1));
            /* Ensure next slice header belongs to current picture (prevents using stale data) */
            if(ps_slice_hdr_next->i4_abs_pic_order_cnt == ps_codec->s_parse.i4_abs_pic_order_cnt)
            {
                slice_header_t *ps_slice_hdr = ps_codec->s_parse.ps_slice_hdr_base +
                                (ps_codec->s_parse.i4_cur_slice_idx & (MAX_SLICE_HDR_CNT - 1));
                WORD32 next_slice_addr = ps_slice_hdr_next->i2_ctb_x +
                            ps_slice_hdr_next->i2_ctb_y * ps_codec->s_parse.ps_sps->i2_pic_wd_in_ctb;
                WORD32 cur_slice_addr = ps_slice_hdr->i2_ctb_x +
                            ps_slice_hdr->i2_ctb_y * ps_codec->s_parse.ps_sps->i2_pic_wd_in_ctb;
                /* Ensure next slice start address is ahead of current slice (prevents matching
                 * old slice 0 on wrap-around) */
                if(next_slice_addr > cur_slice_addr)
                {
                    if(ps_codec->s_parse.i4_next_ctb_indx == next_slice_addr)
                        ps_codec->i4_slice_error = 0;
                }
            }
        }

        if(ps_codec->pu1_bitsbuf_dynamic)
        {
            ps_codec->pu1_bitsbuf = ps_codec->pu1_bitsbuf_dynamic;
            ps_codec->u4_bitsbuf_size = ps_codec->u4_bitsbuf_size_dynamic;
        }
        else
        {
            ps_codec->pu1_bitsbuf = ps_codec->pu1_bitsbuf_static;
            ps_codec->u4_bitsbuf_size = ps_codec->u4_bitsbuf_size_static;
        }

        cur_ofst = (WORD32)(ps_codec->pu1_inp_bitsbuf - pu1_inp_buf_base);
        if(prescan_done && (0 == ps_codec->i4_pic_present) &&
           (ps_codec->s_parse.i4_cur_nal_info_idx >= ps_codec->i4_num_nal_info))
        {
            prescan_done = 0;
            ps_codec->i4_num_nal_info = 0;
            ps_codec->s_parse.i4_cur_nal_info_idx = 0;
        }
        if(ps_codec->s_parse.i4_cur_nal_info_idx < ps_codec->i4_num_nal_info)
        {
            nal_ofst = ps_codec->as_nal_info[ps_codec->s_parse.i4_cur_nal_info_idx].i4_nal_ofst -
                       cur_ofst;
        }
        else
        {
            nal_ofst = ihevcd_nal_search_start_code(ps_codec->pu1_inp_bitsbuf,
                                                    ps_codec->i4_bytes_remaining);
        }
        /* If there is no start code found, consume the data and break */
        if(nal_ofst == ps_codec->i4_bytes_remaining)
        {
            ps_codec->pu1_inp_bitsbuf += nal_ofst;
            ps_codec->i4_bytes_remaining -= nal_ofst;
            break;
        }

        ps_codec->i4_nal_ofst = nal_ofst;
        {
            WORD32 bytes_remaining = ps_codec->i4_bytes_remaining - nal_ofst;

            bytes_remaining = MIN((UWORD32)bytes_remaining, ps_codec->u4_bitsbuf_size);
            ihevcd_nal_remv_emuln_bytes(ps_codec->pu1_inp_bitsbuf + nal_ofst,
                                        ps_codec->pu1_bitsbuf,
                                        bytes_remaining,
                                        &nal_len, &bits_len);

            /* Decoder may read upto 8 extra bytes at the end of frame */
            /* These are not used, but still set them to zero to avoid uninitialized reads */
            if(bits_len < (WORD32)(ps_codec->u4_bitsbuf_size - 8))
            {
                memset(ps_codec->pu1_bitsbuf + bits_len, 0, 2 * sizeof(UWORD32));
            }
        }
        /* This may be used to update the offsets for tiles and entropy sync row offsets */
        ps_codec->i4_num_emln_bytes = nal_len - bits_len;
        ps_codec->i4_nal_len = nal_len;

        if((0 == prescan_done) && (0 == ps_codec->i4_header_mode) &&
           ps_codec->i4_sps_done && ps_codec->i4_pps_done && (bits_len >= 3))
        {
            WORD8 i1_nal_unit_type = (WORD8)((ps_codec->pu1_bitsbuf[0] >> 1) & 0x3F);
            WORD8 i1_nuh_layer_id = (WORD8)(((ps_codec->pu1_bitsbuf[0] & 0x01) << 5) |
                                            ((ps_codec->pu1_bitsbuf[1] >> 3) & 0x1F));

            if((0 == i1_nuh_layer_id) && ihevcd_prescan_is_vcl_slice_nal(i1_nal_unit_type))
            {
                WORD32 next_ofst = nal_ofst + nal_len;
                WORD32 slice_cnt = ihevcd_prescan_pic_nals(
                                ps_codec, pu1_inp_buf_base, cur_ofst + nal_ofst,
                                ps_codec->pu1_bitsbuf, bits_len,
                                ps_codec->pu1_inp_bitsbuf + next_ofst,
                                ps_codec->i4_bytes_remaining - next_ofst);
                prescan_done = 1;
                ps_codec->s_parse.i4_cur_nal_info_idx = 0;
                if((ps_codec->i4_num_cores > 1) && (slice_cnt > MAX_SLICE_HDR_CNT))
                {
                    ihevcd_join_threads(ps_codec);
                    ps_codec->i4_num_cores = 1;
                }
                if(ps_codec->i4_num_cores > 1)
                {
                    ithread_set_affinity(0);
                }
            }
        }

        ihevcd_bits_init(&ps_codec->s_parse.s_bitstrm, ps_codec->pu1_bitsbuf,
                         bits_len);

        ret = ihevcd_nal_unit(ps_codec);

        /* If the frame is incomplete and
         * the bytes remaining is zero or a header is received,
         * complete the frame treating it to be in error */
        if(ps_codec->i4_pic_present &&
                        (ps_codec->s_parse.i4_next_ctb_indx != ps_codec->s_parse.ps_sps->i4_pic_size_in_ctb))
        {
            if((ps_codec->i4_bytes_remaining - (nal_len + nal_ofst) <= MIN_START_CODE_LEN) ||
                            (ps_codec->i4_header_in_slice_mode))
            {
                slice_header_t *ps_slice_hdr_next;

                ps_codec->s_parse.i4_cur_slice_idx--;
                if(ps_codec->s_parse.i4_cur_slice_idx < 0)
                    ps_codec->s_parse.i4_cur_slice_idx = 0;

                ps_slice_hdr_next = ps_codec->s_parse.ps_slice_hdr_base + ((ps_codec->s_parse.i4_cur_slice_idx + 1) & (MAX_SLICE_HDR_CNT - 1));
                ps_slice_hdr_next->i2_ctb_x = 0;
                ps_slice_hdr_next->i2_ctb_y = ps_codec->s_parse.ps_sps->i2_pic_ht_in_ctb;
                ps_codec->i4_slice_error = 1;
                continue;
            }
        }

        if((IHEVCD_IGNORE_SLICE == ret) || ((WORD32)IVD_DEC_FRM_SKIPPED == ret))
        {
            if((WORD32)IVD_DEC_FRM_SKIPPED == ret)
                frm_skipped = 1;
            ps_codec->pu1_inp_bitsbuf += (nal_ofst + nal_len);
            ps_codec->i4_bytes_remaining -= (nal_ofst + nal_len);
            if(prescan_done &&
               (ps_codec->s_parse.i4_cur_nal_info_idx < ps_codec->i4_num_nal_info))
            {
                ps_codec->s_parse.i4_cur_nal_info_idx++;
            }

            ret = IHEVCD_SUCCESS;
            continue;
        }

        if(IVD_RES_CHANGED == ret)
        {
            break;
        }

        /* Update bytes remaining and bytes consumed and input bitstream pointer */
        /* Do not consume the NAL in the following cases */
        /* Slice header reached during header decode mode */
        /* TODO: Next picture's slice reached */
        if(ret != IHEVCD_SLICE_IN_HEADER_MODE)
        {
            if((0 == ps_codec->i4_slice_error) ||
                            (ps_codec->i4_bytes_remaining - (nal_len + nal_ofst) <= MIN_START_CODE_LEN))
            {
                ps_codec->pu1_inp_bitsbuf += (nal_ofst + nal_len);
                ps_codec->i4_bytes_remaining -= (nal_ofst + nal_len);
                if(prescan_done &&
                   (ps_codec->s_parse.i4_cur_nal_info_idx < ps_codec->i4_num_nal_info))
                {
                    ps_codec->s_parse.i4_cur_nal_info_idx++;
                }
            }
            if(ret != IHEVCD_SUCCESS)
                break;

            if(ps_codec->s_parse.i4_end_of_frame)
                break;
        }
        else
        {
            ret = IHEVCD_SUCCESS;
            break;
        }

        /* Allocate dynamic bitstream buffer once SPS is decoded */
        if((ps_codec->u4_allocate_dynamic_done == 0) && ps_codec->i4_sps_done)
        {
            WORD32 ret;
            ret = ihevcd_allocate_dynamic_bufs(ps_codec);
            if(ret != IV_SUCCESS)
            {
                /* Free any dynamic buffers that are allocated */
                ihevcd_free_dynamic_bufs(ps_codec);
                ps_codec->i4_error_code = IVD_MEM_ALLOC_FAILED;
                ps_dec_op->u4_error_code = 1 << IVD_FATALERROR;
                ps_dec_op->u4_error_code |= IVD_MEM_ALLOC_FAILED;

                return IV_FAIL;
            }
        }

        BREAK_AFTER_SLICE_NAL();
    }

    if(1 == ps_codec->i4_pic_present && 0 == ps_codec->s_parse.i4_end_of_frame)
    {
        slice_header_t *ps_slice_hdr_next;
        ps_codec->i4_slice_error = 1;
        ps_codec->s_parse.i4_cur_slice_idx--;
        if(ps_codec->s_parse.i4_cur_slice_idx < 0)
            ps_codec->s_parse.i4_cur_slice_idx = 0;

        ps_slice_hdr_next = ps_codec->s_parse.ps_slice_hdr_base + ((ps_codec->s_parse.i4_cur_slice_idx + 1) & (MAX_SLICE_HDR_CNT - 1));
        ps_slice_hdr_next->i2_ctb_x = -1;
        ps_slice_hdr_next->i2_ctb_y = -1;

        ihevcd_parse_slice_data(ps_codec);
        ASSERT(ps_codec->s_parse.i4_end_of_frame != 0);
    }

    if(1 == ps_codec->i4_pic_present)
    {
        WORD32 i;
        sps_t *ps_sps = ps_codec->s_parse.ps_sps;
        ps_codec->i4_first_pic_done = 1;

        /*TODO temporary fix: end_of_frame is checked before adding format conversion to job queue         */
        if(ps_codec->i4_num_cores > 1 && ps_codec->s_parse.i4_end_of_frame)
        {

            /* Add job queue for format conversion / frame copy for each ctb row */
            /* Only if the codec is in non-shared mode or in shared mode but needs 420P output */
            process_ctxt_t *ps_proc;

            /* i4_num_cores - 1 contexts are currently being used by other threads */
            ps_proc = &ps_codec->as_process[ps_codec->i4_num_cores - 1];

            if((ps_codec->ps_disp_buf) &&
               ((0 == ps_codec->i4_share_disp_buf) || (IV_YUV_420P == ps_codec->e_chroma_fmt)))
            {
                /* If format conversion jobs were not issued in pic_init() add them here */
                if((0 == ps_codec->u4_enable_fmt_conv_ahead) ||
                                (ps_codec->i4_disp_buf_id == ps_proc->i4_cur_pic_buf_id))
                    for(i = 0; i < ps_sps->i2_pic_ht_in_ctb; i++)
                    {
                        proc_job_t s_job;
                        IHEVCD_ERROR_T ret;
                        s_job.i4_cmd = CMD_FMTCONV;
                        s_job.i2_ctb_cnt = 0;
                        s_job.i2_ctb_x = 0;
                        s_job.i2_ctb_y = i;
                        s_job.i2_slice_idx = 0;
                        s_job.i4_tu_coeff_data_ofst = 0;
                        ret = ihevcd_jobq_queue((jobq_t *)ps_codec->s_parse.pv_proc_jobq,
                                                &s_job, sizeof(proc_job_t), 1);
                        if(ret != (IHEVCD_ERROR_T)IHEVCD_SUCCESS)
                            return (WORD32)ret;
                    }
            }
            /* Reached end of frame : Signal terminate */
            /* The terminate flag is checked only after all the jobs are dequeued */
            ret = ihevcd_jobq_terminate((jobq_t *)ps_codec->s_parse.pv_proc_jobq);

            while(1)
            {
                IHEVCD_ERROR_T ret;
                proc_job_t s_job;
                process_ctxt_t *ps_proc;

                /* i4_num_cores - 1 contexts are currently being used by other threads */
                ps_proc = &ps_codec->as_process[ps_codec->i4_num_cores - 1];

                ret = ihevcd_jobq_dequeue((jobq_t *)ps_proc->pv_proc_jobq, &s_job,
                                          sizeof(proc_job_t), 1);
                if((IHEVCD_ERROR_T)IHEVCD_SUCCESS != ret)
                    break;

                ps_proc->i4_ctb_cnt = s_job.i2_ctb_cnt;
                ps_proc->i4_ctb_x = s_job.i2_ctb_x;
                ps_proc->i4_ctb_y = s_job.i2_ctb_y;
                ps_proc->i4_cur_slice_idx = s_job.i2_slice_idx;

                if(CMD_PROCESS == s_job.i4_cmd)
                {
                    ihevcd_init_proc_ctxt(ps_proc, s_job.i4_tu_coeff_data_ofst);

                    ihevcd_process(ps_proc);
                }
                else if(CMD_FMTCONV == s_job.i4_cmd)
                {
                    sps_t *ps_sps = ps_codec->s_parse.ps_sps;
                    WORD32 num_rows = 1 << ps_sps->i1_log2_ctb_size;
                    if(0 == ps_proc->i4_init_done)
                    {
                        ihevcd_init_proc_ctxt(ps_proc, 0);
                    }

                    num_rows = MIN(num_rows, (ps_codec->i4_disp_ht - (s_job.i2_ctb_y << ps_sps->i1_log2_ctb_size)));
                    if(num_rows < 0)
                        num_rows = 0;

                    ihevcd_fmt_conv(ps_codec, ps_proc,
                                    ps_dec_ip->s_out_buffer.pu1_bufs[0],
                                    ps_dec_ip->s_out_buffer.pu1_bufs[1],
                                    ps_dec_ip->s_out_buffer.pu1_bufs[2],
                                    s_job.i2_ctb_y << ps_sps->i1_log2_ctb_size,
                                    num_rows);
                }
            }
        }
        /* In case of non-shared mode and while running in single core mode, then convert/copy the frame to output buffer */
        /* Only if the codec is in non-shared mode or in shared mode but needs 420P output */
        else if((ps_codec->ps_disp_buf) && ((0 == ps_codec->i4_share_disp_buf) ||
                                            (IV_YUV_420P == ps_codec->e_chroma_fmt)) &&
                        (ps_codec->s_parse.i4_end_of_frame))
        {
            process_ctxt_t *ps_proc = &ps_codec->as_process[proc_idx];
            /* Set remaining number of rows to be processed */
            ps_codec->s_fmt_conv.i4_num_rows = ps_codec->i4_disp_ht
                            - ps_codec->s_fmt_conv.i4_cur_row;
            if(0 == ps_proc->i4_init_done)
            {
                ihevcd_init_proc_ctxt(ps_proc, 0);
            }

            if(ps_codec->s_fmt_conv.i4_num_rows < 0)
                ps_codec->s_fmt_conv.i4_num_rows = 0;

            ret = ihevcd_fmt_conv(ps_codec, ps_proc,
                                  ps_dec_ip->s_out_buffer.pu1_bufs[0],
                                  ps_dec_ip->s_out_buffer.pu1_bufs[1],
                                  ps_dec_ip->s_out_buffer.pu1_bufs[2],
                                  ps_codec->s_fmt_conv.i4_cur_row,
                                  ps_codec->s_fmt_conv.i4_num_rows);
            ps_codec->s_fmt_conv.i4_cur_row += ps_codec->s_fmt_conv.i4_num_rows;

        }


        DEBUG_DUMP_MV_MAP(ps_codec);

        if(ps_codec->u4_disable_ref_retention)
        {
            /* Do not retain current picture or MV bank as reference */
            ihevc_buf_mgr_release((buf_mgr_t *)ps_codec->pv_mv_buf_mgr,
                                  ps_codec->as_process[proc_idx].i4_cur_mv_bank_buf_id,
                                  BUF_MGR_REF);

            /* Mark pic buf as needed for display */
            ihevc_buf_mgr_set_status((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                     ps_codec->as_process[proc_idx].i4_cur_pic_buf_id,
                                     BUF_MGR_DISP);
        }
        else
        {
            /* Mark MV Buf as needed for reference */
            ihevc_buf_mgr_set_status((buf_mgr_t *)ps_codec->pv_mv_buf_mgr,
                                     ps_codec->as_process[proc_idx].i4_cur_mv_bank_buf_id,
                                     BUF_MGR_REF);

            /* Mark pic buf as needed for reference */
            ihevc_buf_mgr_set_status((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                     ps_codec->as_process[proc_idx].i4_cur_pic_buf_id,
                                     BUF_MGR_REF);

            /* Mark pic buf as needed for display */
            ihevc_buf_mgr_set_status((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                     ps_codec->as_process[proc_idx].i4_cur_pic_buf_id,
                                     BUF_MGR_DISP);

            /* Insert the current picture as short term reference */
            ihevc_dpb_mgr_insert_ref((dpb_mgr_t *)ps_codec->pv_dpb_mgr,
                                     ps_codec->as_process[proc_idx].ps_cur_pic,
                                     ps_codec->as_process[proc_idx].i4_cur_pic_buf_id);
        }

        /* If a frame was displayed (in non-shared mode), then release it from display manager */
        if((0 == ps_codec->i4_share_disp_buf) && (ps_codec->ps_disp_buf))
            ihevc_buf_mgr_release((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                  ps_codec->i4_disp_buf_id, BUF_MGR_DISP);
        else if((0 == ps_codec->i4_share_disp_buf) && ps_codec->u4_disable_ref_retention)
        {
            /* In disable_ref_retention mode, ihevc_disp_mgr_get() normally pops the
             * current picture immediately (IVD_DECODE_FRAME_OUT). If it was not popped
             * (e.g. abs_poc == DEFAULT_POC), clear the display manager slot as well as
             * BUF_MGR_DISP so future ihevc_disp_mgr_add() calls do not stall. */
            WORD32 cur_buf_id = ps_codec->as_process[proc_idx].i4_cur_pic_buf_id;
            disp_mgr_t *ps_disp_mgr = (disp_mgr_t *)ps_codec->pv_disp_buf_mgr;
            if(cur_buf_id >= 0 && cur_buf_id < DISP_MGR_MAX_CNT)
            {
                ps_disp_mgr->apv_ptr[cur_buf_id] = NULL;
                ps_disp_mgr->ai4_abs_poc[cur_buf_id] = DEFAULT_POC;
            }
            ihevc_buf_mgr_release((buf_mgr_t *)ps_codec->pv_pic_buf_mgr,
                                  cur_buf_id, BUF_MGR_DISP);
        }

        /* Wait for threads */
        for(i = 0; i < (ps_codec->i4_num_cores - 1); i++)
        {
            if(ps_codec->ai4_process_thread_created[i])
            {
                if(ps_codec->i4_threads_active)
                {
                    ret = ithread_mutex_lock(ps_codec->apv_proc_done_mutex[i]);
                    RETURN_IF((ret != (IHEVCD_ERROR_T)IHEVCD_SUCCESS), ret);

                    while(!ps_codec->ai4_process_done[i])
                    {
                        ithread_cond_wait(ps_codec->apv_proc_done_condition[i],
                                          ps_codec->apv_proc_done_mutex[i]);
                    }
                    ps_codec->ai4_process_done[i] = 0;
                    ret = ithread_mutex_unlock(ps_codec->apv_proc_done_mutex[i]);
                    RETURN_IF((ret != (IHEVCD_ERROR_T)IHEVCD_SUCCESS), ret);
                }
                else
                {
                    ithread_join(ps_codec->apv_process_thread_handle[i], NULL);
                    ps_codec->ai4_process_thread_created[i] = 0;
                }
            }
        }

        DEBUG_VALIDATE_PADDED_REGION(&ps_codec->as_process[proc_idx]);
        if(ps_codec->u4_pic_cnt > 0)
        {
            DEBUG_DUMP_PIC_PU(ps_codec);
        }
        DEBUG_DUMP_PIC_BUFFERS(ps_codec);

        /* Increment the number of pictures decoded */
        ps_codec->u4_pic_cnt++;
        if(ps_codec->u4_disable_ref_retention)
        {
            /* Reset parser POC state after each decoded picture so consecutive
             * POC=0 intra frames/tiles are not ignored as duplicate slices; use
             * DEFAULT_POC rather than -1 to avoid colliding with valid POC == -1
             * open-GOP leading pictures. */
            ps_codec->s_parse.i4_abs_pic_order_cnt = DEFAULT_POC;
        }
    }

    /* Report IVD_DEC_FRM_SKIPPED only when disable_ref_retention skipped
     * slice(s) without producing a picture or encountering another error,
     * so preceding skipped slices do not fail a decoded I-frame or mask
     * header/slice errors (e.g., IVD_RES_CHANGED). Mapped without
     * IVD_FATALERROR in ihevcd_map_error(). */
    if((0 == ps_codec->i4_pic_present) && (0 == ps_codec->i4_error_code) &&
       (IHEVCD_SUCCESS == ret) && frm_skipped)
    {
        ps_codec->i4_error_code = IVD_DEC_FRM_SKIPPED;
        ret = IV_FAIL;
    }
    ihevcd_fill_outargs(ps_codec, ps_hevcd_dec_ip, ps_hevcd_dec_op);

    if(1 == ps_dec_op->u4_output_present)
    {
        WORD32 xpos = ps_codec->i4_disp_wd - 32 - LOGO_WD;
        WORD32 ypos = ps_codec->i4_disp_ht - 32 - LOGO_HT;

        if(ypos < 0)
            ypos = 0;

        if(xpos < 0)
            xpos = 0;

        INSERT_LOGO(ps_dec_ip->s_out_buffer.pu1_bufs[0],
                    ps_dec_ip->s_out_buffer.pu1_bufs[1],
                    ps_dec_ip->s_out_buffer.pu1_bufs[2], ps_codec->i4_disp_strd,
                    xpos,
                    ypos,
                    ps_codec->e_chroma_fmt,
                    ps_codec->i4_disp_wd,
                    ps_codec->i4_disp_ht);
    }


    return ret;
}

