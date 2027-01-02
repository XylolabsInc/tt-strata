# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Require an overlapping L1 read-back before every exposed NoC publication."""

from collections import Counter
from pathlib import Path
import os
import re

CPP = Path(__file__).resolve().parents[1] / "tt_strata" / "kernels" / "cpp"
CALL = re.compile(
    r"\b(strata::store_done|noc_async_write\w*|noc_semaphore_(?:inc|set)\w*|broadcast_row)"
    r"\s*(?:<[^;(){}]+>)?\s*\("
)
COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)

# These sends have address setup, control flow or adjacent publications between
# the read-back and the command. Match the sequence so a stray load cannot
# satisfy a send in a different branch.
ORDERED_SENDS = {
    "bh_compressed.cpp": (
        """
        strata::store_done(p + 143);
        }
        noc_async_write(src + (off & 32), dst, 32);
        noc_async_write(src + (off & 32) + 512, dst + 512, 32);
        """,
    ),
    "bh_gdp_rows.cpp": (
        """
        strata::store_done(x);
        }
        noc_async_write_page(out, dst, buf);
        """,
    ),
    "bh_gdn_gates.cpp": (
        """
        if constexpr (NV > 0u) {
            strata::store_done(NV <= 16u ? bp0 + (NV - 1u) : bp1 + (NV - 17u));
        }
        noc_async_write_page(0, gdec_acc, gdec_l1);
        noc_async_write_page(0, beta_acc, beta_l1);
        """,
    ),
    "bh_glm53_mhc_collapse.cpp": (
        """
        strata::store_done(tx + 24u);
        cb_pop_front(cb_proj, 1);
        const uint64_t dst_slot = get_noc_addr(c0_x, c0_y, red_base + cid * 128u);
        noc_async_write(tx_l1, dst_slot, 128u);
        """,
        """
        strata::store_done(pb + 3u);
        noc_async_write(tx_l1, pack_acc.get_noc_addr(0), 128u);
        for (uint32_t c = 1u; c < NCORES; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(a + c);
            const uint32_t cx = xy >> 16;
            const uint32_t cy = xy & 0xFFFFu;
            noc_async_write(pre_l1, get_noc_addr(cx, cy, pre_l1), 64u);
        """,
        """
        strata::store_done(out_l1 + (T_PER_CORE - 1u) * BF_TILE + 540u);
        for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
            noc_async_write_page(cid * T_PER_CORE + lt, col_acc, out_l1 + lt * BF_TILE);
        """,
    ),
    "bh_glm53_mhc_inject.cpp": (
        """
        strata::store_done(o_l1 + (T_PER_CORE - 1u) * BF_TILE + 512u + 3u * 32u + 28u);
        for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
            noc_async_write_page(cid * T_PER_CORE + lt, o_acc, o_l1 + lt * BF_TILE);
        """,
    ),
    "bh_kda_step_reader.cpp": (
        """
        strata::store_done(l_cs + 8u * 256u + 128u + 23u * sizeof(uint32_t));
        auto write_rows03_slim = [&](uint32_t tid, uint32_t src256) {
            uint64_t na = cstate_acc.get_noc_addr(tid);
            noc_async_write(src256, na, 128u);
            noc_async_write(src256 + 128u, na + 512u, 128u);
        """,
    ),
    "bh_kda_1pass_reader.cpp": (
        """
        strata::store_done(l_cs + 11u * 256u + 128u + 23u * sizeof(uint32_t));
        auto write_rows03_slim = [&](uint32_t tid, uint32_t src256) {
            uint64_t na = cstate_acc.get_noc_addr(tid);
            noc_async_write(src256, na, 128u);
            noc_async_write(src256 + 128u, na + 512u, 128u);
        """,
    ),
    "bh_moe_bucket.cpp": (
        """
        strata::store_done(hp + 2u);
        noc_async_write(hdr_l1, hdr_acc.get_noc_addr(0), 128u);
        for (uint32_t b = 0; b < n_b; ++b) {
            noc_async_write(desc_l1 + b * 128u, desc_acc.get_noc_addr(b), 128u);
            noc_async_write(bw_l1 + b * 64u, bw_acc.get_noc_addr(b), 64u);
        """,
    ),
    "bh_pack_decode_row.cpp": (
        """
        strata::store_done(dst + 2044u);
        }
        noc_async_write(dst, out.get_noc_addr(tile), 2048u);
        """,
    ),
    "bh_rar_v2_writer.cpp": (
        """
        strata::store_done(dr + 7u);
        const uint64_t oa = next_l1_addr(out_addr, bank, boff);
        noc_async_write(dst, oa, BF_TILE);
        """,
    ),
    "bh_fabric_rar_v2_writer.cpp": (
        """
        strata::store_done(dr + 7u);
        const uint64_t oa = next_l1_addr(out_addr, bank, boff);
        noc_async_write(dst, oa, BF_TILE);
        """,
    ),
    "bh_sinkhorn_mhc_batch.cpp": (
        """
        strata::store_done(out_l1 + 23u * BF16_TILE + 1024u + 15u * 32u);
        for (uint32_t ch = 0; ch < 24u; ++ch) {
            noc_async_write_page(ch * rt_total + rt, out_acc, out_l1 + ch * BF16_TILE);
        """,
    ),
    "ple_gather_160.cpp": (
        """
        gather_and_unpack(out_l1_base);
        noc_async_write(out_l1_base, out_acc.get_noc_addr(0), OUT_ROW_BYTES);
        """,
        """
        gather_and_unpack(out_slot);
        noc_async_write(out_slot, out_acc.get_noc_addr(t), OUT_ROW_BYTES);
        """,
    ),
}

SEND_PRODUCERS = {
    "ple_gather_160.cpp": """
        if constexpr (H_COUNT > 0u) strata::store_done(out32 + H_COUNT * OUT_HEAD_WORDS - 1u);
    };
    """,
}

# Counter entries are consumed one time per source occurrence.
NOC_READ = "A completed NoC read supplies the payload."
PACKER = "The packer supplies the payload before cb_wait_front returns."
EXCEPTIONS = {
    "bh_ds_fused_attn.cpp": (
        (NOC_READ, ("noc_async_write_page(target*DT+lane*2+k,window,v+k*BF_TILE)",)),
        ("The window substitution has its own read-back. The other tiles came by NoC.",
         ("noc_async_write_page(b*DT+k,kvrot_acc,kv_ptr+k*BF_TILE)",)),
        (PACKER, ("noc_async_write_page(start+i*lanes,scores,get_read_ptr(cb_scores_w))",)),
    ),
    "bh_nemo_rows_writer.cpp": ((PACKER, ("noc_async_write_page(start+i,dst,ptr+i*bytes)",)),),
    "bh_nemo_row_up.cpp": ((NOC_READ, ("noc_async_write_page(t+i,out,buf+i*2048)",)),),
    "bh_nemo_row_pack.cpp": ((NOC_READ, (
        "noc_async_write(buf+i*128,dst+i*32,32)", "noc_async_write(buf+i*128+64,dst+i*32+512,32)",
    )),),
    "bh_nemo_qk_l2_writer.cpp": ((PACKER, ("noc_async_write_page(4*head+i,y,src+4096*i)",)),),
    "nemo_qkvg_writer.cpp": ((PACKER, ("noc_async_write_page(col+8*c,y,get_read_ptr(16)+2048*c)",)),),
    "bh_router_partial.cpp": ((PACKER, (
        "noc_async_write(src,dst,64u)", "noc_async_write(src+1024u,dst+1024u,64u)",
    )),),
    "bh_nemo_shortcut.cpp": (
        (NOC_READ, ("noc_async_write(buf,get_noc_addr(xy>>16,xy&65535,buf),2048)",)),
        ("Each stripe write completes before the semaphore increment.",
         ("noc_semaphore_inc(get_noc_addr(xy>>16,xy&65535,get_semaphore(0)),1)",)),
    ),
    "bh_nemo_router_down_writer.cpp": (
        ("Reset a consumed semaphore.", ("noc_semaphore_set(ready,0)",)),
        (PACKER, ("noc_async_write(src,addr,64)", "noc_async_write(src+1024,addr+1024,64)",
                  "noc_async_write_page(col,z,src)", "noc_async_write_page(col+8,z,src+2048)")),
        ("Each logit write completes before the semaphore increment.",
         ("noc_semaphore_inc(get_noc_addr(dest>>16,dest&65535,get_semaphore(1)),1)",)),
    ),
    "bh_nemo_pick_reader.cpp": (("Reset a consumed semaphore.", ("noc_semaphore_set(ready,0)",)),),
    "bh_head_rms_writer.cpp": ((NOC_READ, ("noc_async_write(dst+t*2048,y.get_noc_addr(h*n+t),2048)",)),),
    "bh_nemo_dsa_writer.cpp": ((NOC_READ, (
        "noc_async_write(stage+256,tile+256,256)",
        "noc_async_write(stage+768,tile+768,1280)",
    )),),
    "glimmer_norm.cpp": ((PACKER, ("noc_async_write(src,addr,half_bytes)",)),),
    "glimmer_reduce.cpp": ((PACKER, ("noc_async_write_page(i+t,y,get_read_ptr(result)+t*bytes)",)),),
    "glimmer_projection.cpp": ((PACKER, (
        "noc_async_write_page((expert*prompt_rows+first_row(bank)+r+t)*40+col,y,get_read_ptr(cb_out)+t*bf)",
        "noc_async_write_page(page,y,get_read_ptr(cb_out)+t*out_bytes)",
    )),),
    "bh_glimmer_norm_data.cpp": (
        (PACKER, (
            "noc_async_write_page(first/32u,x,get_read_ptr(cb_out_x))",
            "noc_async_write(ssq_ptr,get_noc_addr(xy>>16,xy&0xFFFFu,dst_addr),mail_slot_bytes)",
            "noc_async_write_page(my_p,x,get_read_ptr(cb_out_x))",
        )),
        (NOC_READ, (
            "noc_async_write_page(first+base+j,h,staging+j*tile_bytes)",
        )),
        ("A completed NoC write barrier has already ordered the transfer.", (
            "noc_semaphore_inc(get_noc_addr(xy>>16,xy&0xFFFFu,sem_addr),1u)",
        )),
        ("A local semaphore reset after the wait; the store_done after it orders the reset.", (
            "noc_semaphore_set(sem,0u)",
        )),
    ),
    "bh_fabric_glimmer_norm_data.cpp": (
        (PACKER, (
            "noc_async_write(ssq_ptr,get_noc_addr(xy>>16,xy&0xFFFFu,dst_addr),mail_slot_bytes)",
            "noc_async_write_page(my_p,x,get_read_ptr(cb_out_x))",
        )),
        (NOC_READ, (
            "noc_async_write_page(first+base+j,h,staging+j*tile_bytes)",
        )),
        ("A completed NoC write barrier or fabric arrival wait has already ordered the transfer.", (
            "noc_semaphore_inc(get_noc_addr(xy>>16,xy&0xFFFFu,sem_addr),1u)",
            "noc_semaphore_inc(get_noc_addr(xy>>16,xy&0xFFFFu,wake_sem),1u)",
        )),
        ("A local semaphore reset after the wait; the store_done after it orders the reset.", (
            "noc_semaphore_set(sem,0u)",
            "noc_semaphore_set(gsem,0u)",
            "noc_semaphore_set(lsem,0u)",
        )),
    ),
    "bh_fabric_mhc_inject_reader.cpp": (
        ("Remote fabric writes arrived before the semaphore wait returned.", (
            "noc_semaphore_inc(get_noc_addr(xy>>16,xy&0xFFFFu,wake_sem),1u)",
        )),
        ("A local semaphore reset after the wait; the store_done after it orders the reset.", (
            "noc_semaphore_set(gsem,0u)",
            "noc_semaphore_set(lsem,0u)",
        )),
    ),
    "bh_fabric_rar_v2_reader.cpp": (
        ("Remote fabric writes arrived before the semaphore wait returned.", (
            "noc_semaphore_inc(get_noc_addr(xy>>16,xy&0xFFFFu,wake_sem),1u)",
        )),
        ("A local semaphore reset after the wait; the store_done after it orders the reset.", (
            "noc_semaphore_set(gsem,0u)",
            "noc_semaphore_set(lsem,0u)",
        )),
    ),
    "bh_fabric_reduce4.cpp": (
        (NOC_READ, (
            "noc_async_write_page(my_rank*np_tiles+t0+t,y_acc,my_dst+t*BF_TILE)",
            "noc_async_write_page(r*np_tiles+t0+t,y_acc,src+t*BF_TILE)",
            "noc_async_write_page(k0+i,y_acc,wscr+i*BF_TILE)",
        )),
        (PACKER, (
            "noc_async_write_page(t0+t,y_acc,src+t*BF_TILE)",
        )),
        ("A local semaphore reset after the wait; the store_done after it orders the reset.", (
            "noc_semaphore_set(sem_ptr,0u)",
            "noc_semaphore_set(sem_ptr,0u)",
        )),
    ),
    "bh_nemo_wide_writer.cpp": ((PACKER, ("noc_async_write(src,dst,32)", "noc_async_write(src+512,dst+512,32)")),),
    "bh_dn_reduce_writer.cpp": ((PACKER, ("noc_async_write_page(col,y,get_read_ptr(16))",)),),
    "bh_dn_stage_writer.cpp": (
        (PACKER, ("noc_async_write_page(first+j*48,d,get_read_ptr(7))",)),
        ("Compact scales are published by the reader after store_done.", (
            "noc_async_write_page(first+j*48,s,get_read_ptr(6))",
        )),
    ),
    "bh_wide_read_norm_data.cpp": (
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(semaphore,0)",
        )),
        (PACKER, (
            "noc_async_write(src,worker_address(xy_rms,mail_base+dst_left),send_bytes)",
            "noc_async_write(src+512u,worker_address(xy_rms,mail_base+dst_right),send_bytes)",
            "noc_async_write(source,worker_address(get_arg_val<uint32_t>(1u+j),dest),row_bytes)",
        )),
        ("A completed NoC write barrier has already ordered the transfer.", (
            "noc_semaphore_inc(worker_address(xy_rms,get_semaphore(b==0u?mix0_ready:mix1_ready)),1)",
            "noc_semaphore_inc(worker_address(get_arg_val<uint32_t>(1u+j),sem_addr),1)",
        )),
    ),
    "bh_gated_add_pack_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(pt,out_acc,get_read_ptr(cb_out))",
        )),
    ),
    "bh_kv_rollback.cpp": (
        (PACKER, (
            "noc_async_write(tiles_l1+t*CBYTES,cache_acc.get_noc_addr(page+t),CBYTES)",
        )),
    ),
    "bh_gdn_ring_writer.cpp": (
        ("Local start flag: the reader needs no payload with it.", (
            "noc_semaphore_set(sem0,1)",
        )),
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(sem1,0)",
        )),
        ("The writing branch ends with its own read-back.", (
            "noc_async_write(rb+o_cs_out+c*sx,cs_out_acc.get_noc_addr(page,0),3u*32u)",
            "noc_async_write(rb+o_cs_out+c*sx+512u,cs_out_acc.get_noc_addr(page,512u),3u*32u)",
        )),
        (PACKER, (
            "noc_async_write_page(bh*kv+t,d_acc,rd+t*ts)",
        )),
        (NOC_READ, (
            "noc_async_write_page(b*HV*Vt+hv*Vt+t,o_acc,stage+t*to)",
            "noc_async_write_page(b*HV*Vt+hv*Vt+t,o_acc,stage+t*to)",
        )),
    ),
    "strata_moe_dn_mckp_split_batch.cpp": (
        (PACKER, (
            "noc_async_write_page(bkt*HT+gcol0+lc+c,y_acc,rd+c*BF_TILE)",
        )),
    ),
    "bh_clamped_swiglu_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(t,out_acc,get_read_ptr(cb_out))",
        )),
    ),
    "bh_gdn_gates_sfpu_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(0,gdec_acc,get_read_ptr(cb_gdec))",
            "noc_async_write_page(0,beta_acc,get_read_ptr(cb_beta))",
        )),
    ),
    "bh_gdp_conv_reader.cpp": ((NOC_READ, (
        "noc_async_write_page(base+j,r0,x+8192)", "noc_async_write_page(base+j,r1,x+12288)",
        "noc_async_write_page(base+j,r2,x)",
    )),),
    "bh_gdp_conv_writer.cpp": (
        (PACKER, ("noc_async_write_page(base+j,dst,get_read_ptr(16)+2048*j)",)),
        (NOC_READ, (
            "noc_async_write_page(worker,gate,get_read_ptr(5))",
            "noc_async_write_page(0,decay,get_read_ptr(6))",
            "noc_async_write_page(0,beta,get_read_ptr(6)+4096)",
        )),
    ),
    "bh_gdp_l1_writer.cpp": ((PACKER, (
        "noc_async_write_page(base+2*t,state,dst+t*4096)", "noc_async_write_page(i,out,get_read_ptr(16))",
    )),),
    "bh_gdp_step_reader.cpp": (
        (NOC_READ, (
            "noc_async_write(src128,na,64u)",
            "noc_async_write(src128+64u,na+512u,64u)",
        )),
    ),
    "bh_gdp_step_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(h*8u+t,s_acc,sn_ptr+t*FP32_TILE)",
            "noc_async_write_page(h*2u+vt,o_acc,out_ptr+vt*BF_TILE)",
        )),
    ),
    "bh_glm53_mhc_collapse.cpp": (
        ("The corresponding NoC write barrier has already completed the transfer.", (
            "noc_semaphore_inc(get_noc_addr(c0_x,c0_y,gather_sem_addr),1u)",
            "noc_semaphore_inc(get_noc_addr(cx,cy,bcast_sem_addr),1u)",
        )),
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(gather_sem,0u)",
            "noc_semaphore_set(bcast_sem,0u)",
        )),
    ),
    "bh_glm53_stream_prepare_data.cpp": (
        ("Definition of the publication wrapper. Its callers are checked.", (
            "broadcast_row(uint32_tsource,uint32_tdest,uint32_tsem_id,uint32_txy_arg)",
            "noc_async_write(source,worker_address(get_arg_val<uint32_t>(xy_arg+j),dest),row_bytes)",
        )),
        (PACKER, (
            "noc_async_write(tile,worker_address(rms_core,mail+control_bytes+left_row(global)),row_bytes)",
            "noc_async_write(tile+512,worker_address(rms_core,mail+control_bytes+right_row(global)),row_bytes)",
            "broadcast_row(source,mail+inv_offset,norm_ready,0)",
        )),
        ("The corresponding NoC write barrier has already completed the transfer.", (
            "noc_semaphore_inc(worker_address(get_arg_val<uint32_t>(xy_arg+j),offset),semaphore)",
            "noc_semaphore_inc(worker_address(rms_core,get_semaphore(norm_ready)),1)",
            "noc_semaphore_inc(worker_address(comb_core,get_semaphore(rows_ready)),1)",
        )),
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(semaphore,0)",
        )),
    ),
    "bh_kda_fscale_concat.cpp": (
        (NOC_READ, (
            "noc_async_write_page(t,out_acc,buf_l1)",
        )),
    ),
    "bh_kda_1pass_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(base+kt*4u,state_acc,src+kt*FP32_TILE)",
            "noc_async_write_page(h*4u+t,y_acc,yp+t*BF_TILE)",
        )),
    ),
    "bh_kda_gnorm_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(h*4u+t,y_acc,y_ptr+t*BF_TILE)",
        )),
    ),
    "bh_kda_step_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(h*16u+kt*4u+vc,s_acc,sn_ptr+kt*FP32_TILE)",
            "noc_async_write_page(h*4u+vc,o_acc,get_read_ptr(cb_o))",
        )),
    ),
    "bh_mhc_mix_writer.cpp": (
        (PACKER, (
            "noc_async_write_page(t0+i,out_acc,get_read_ptr(cb_out))",
        )),
    ),
    "bh_mla_prep_pack.cpp": (
        (NOC_READ, (
            "noc_async_write_page(tile_col,out_acc,dst)",
        )),
        (PACKER, (
            "noc_async_write_page(ROPE_OFF,out_acc,rd)",
            "noc_async_write_page(ROPE_OFF+1u,out_acc,rd+BF_TILE)",
        )),
    ),
    "bh_moe_scatter_mm.cpp": (
        (PACKER, (
            "noc_async_write_page((rt0+lrt)*HT+ct,yo_acc,get_read_ptr(cb_out))",
        )),
    ),
    "bh_wide_io.cpp": (
        (PACKER, (
            "noc_async_write_tile(t,out,ptr+s*bytes)",
        )),
    ),
    "strata_moe_dn.cpp": (
        (PACKER, (
            "noc_async_write_page(col0+c,y_acc,rd+c*BF_TILE)",
            "noc_async_write(src+c*FP32_TILE,get_noc_addr(recv_x,recv_y,part_dst+c*FP32_TILE),FP32_TILE)",
        )),
        ("The corresponding NoC write barrier has already completed the transfer.", (
            "noc_semaphore_inc(get_noc_addr(recv_x,recv_y,sem_addr),1u)",
        )),
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(sem_ptr,0u)",
        )),
    ),
    "strata_moe_dn_bfp4_batch.cpp": (
        (PACKER, (
            "noc_async_write_page(b*HT+gcol0+c,y_acc,rd+c*BF_TILE)",
        )),
    ),
    "strata_moe_dn_mckp_batch.cpp": (
        (PACKER, (
            "noc_async_write_page(b*HT+gcol0+c,y_acc,rd+c*BF_TILE)",
        )),
    ),
    "strata_moe_gu.cpp": (
        ("Private reset after the semaphore wait.", (
            "noc_semaphore_set(sem,0u)",
        )),
        (PACKER, (
            "noc_async_write(tile,get_noc_addr(ox,oy,dst),64u)",
            "noc_async_write(tile+1024u,get_noc_addr(ox,oy,dst+64u),64u)",
            "noc_async_write_page(tk.slot*PAIRS+tk.out_p0+p,h_acc,rd+p*BF_TILE)",
            "noc_async_write_page(tk.slot*(PAIRS*2u)+tk.out_p0*2u+j,h_acc,rd+j*BF_TILE)",
        )),
        ("A completed NoC write barrier has already ordered the transfer.", (
            "noc_semaphore_inc(get_noc_addr(ox,oy,sem_addr),1u)",
        )),
        (PACKER, (
            "noc_async_write_page(u_slot[u]*PAIRS+u_p0[u]+p,h_acc,rd+p*BF_TILE)",
            "noc_async_write_page(u_slot[u]*(PAIRS*2u)+u_p0[u]*2u+j,h_acc,rd+j*BF_TILE)",
        )),
    ),
    "strata_moe_gu_bfp4_batch.cpp": (
        (PACKER, (
            "noc_async_write_page(b*PAIRS+bp0+p0+p,h_acc,rd+p*BF_TILE)",
            "noc_async_write_page(b*PAIRS+bp0+lp0+p,h_acc,rd+p*BF_TILE)",
        )),
    ),
    "strata_moe_gu_mckp_batch.cpp": (
        (PACKER, (
            "noc_async_write_page(b*PAIRS+bp0_bank+ps_p0+lp+p,h_acc,rd+p*BF_TILE)",
            "noc_async_write_page(col_base+c,h_acc,rd+c*BF_TILE)",
        )),
    ),
}


# These released kernels have the same send exceptions as their live copies.
for name in ("bh_glm53_stream_prepare_data.cpp", "strata_moe_dn.cpp", "strata_moe_gu.cpp"):
    EXCEPTIONS[f"release017/{name}"] = EXCEPTIONS[name]


def compact(source):
    return re.sub(r"\s+", "", source)


def calls(source):
    for match in CALL.finditer(source):
        name = match[1]
        if name.endswith(("_barrier", "_flushed")):
            continue
        depth = 1
        end = match.end()
        while depth:
            depth += (source[end] == "(") - (source[end] == ")")
            end += 1
        yield name, match.start(), end, compact(source[match.start():end])


def ordered_calls(kernel, source, failures):
    positions = [i for i, char in enumerate(source) if not char.isspace()]
    compact_source = compact(source)
    ordered = set()
    producer = SEND_PRODUCERS.get(kernel)
    if producer and compact_source.count(compact(producer)) != 1:
        failures.append(f"{kernel} lacks the gather_and_unpack read-back")
        return ordered
    for fragment in ORDERED_SENDS.get(kernel, ()):
        pattern = compact(fragment)
        hits = list(re.finditer(re.escape(pattern), compact_source))
        if len(hits) != 1:
            failures.append(f"{kernel} lacks an ordered send sequence: {pattern}")
            continue
        ordered.update(
            positions[hits[0].start() + start]
            for name, start, _, _ in calls(pattern) if name != "strata::store_done"
        )
    return ordered


def kernel_paths(cpp=CPP):
    for directory, dirs, files in os.walk(cpp):
        dirs[:] = sorted(dirs)
        for file in sorted(files):
            path = Path(directory, file)
            if path.suffix in {".cpp", ".cc", ".h", ".hpp"}:
                yield path


def noc_publication_failures(cpp):
    assert cpp.is_dir()
    failures = []
    for path in kernel_paths(cpp):
        kernel = path.relative_to(cpp).as_posix()
        source = COMMENTS.sub(lambda match: "\n" * match[0].count("\n"), path.read_text())
        ordered = ordered_calls(kernel, source, failures)
        exceptions = Counter(call for _, group in EXCEPTIONS.get(kernel, ()) for call in group)
        ordered_end = None
        for name, start, end, call in calls(source):
            trailer = source[end:].lstrip()
            statement_end = len(source) - len(trailer) + 1 if trailer.startswith(";") else None
            if name == "strata::store_done":
                preceding = source[:start].rstrip()
                ordered_end = statement_end if not preceding or preceding[-1] in ";{}" else None
            elif start in ordered or (ordered_end is not None and not source[ordered_end:start].strip()):
                ordered_end = statement_end
            elif exceptions[call]:
                exceptions[call] -= 1
            else:
                line = source.count("\n", 0, start) + 1
                failures.append(f"{path.name}:{line} lacks a read-back for {call}")
        for call, count in exceptions.items():
            if count:
                failures.append(f"{kernel} has {count} unused exceptions for {call}")
    return failures


def test_noc_publications_are_ordered():
    failures = noc_publication_failures(CPP)
    assert not failures, "\n".join(failures)


def test_checks_candidate_sources(tmp_path):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    kernel = candidate / "sample.cpp"
    kernel.write_text("void kernel_main() { *last = 1; noc_async_write(src, dst, 4); }")
    assert noc_publication_failures(tmp_path) == [
        "sample.cpp:1 lacks a read-back for noc_async_write(src,dst,4)"
    ]
    kernel.write_text("void kernel_main() { *last = 1; strata::store_done(last); noc_async_write(src, dst, 4); }")
    assert not noc_publication_failures(tmp_path)
