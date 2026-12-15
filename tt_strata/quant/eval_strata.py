#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""
Teacher-forced KL(P_bf16 || P_strata) and Top-1 evaluator for `.strata` v1.2 models.
Invokes an external `--runner-bin` on top-K teacher-forcing jobs, scores exact forward KL against
a BF16 reference tensor (`--eval-ref`), and optionally runs an `--mtp` speculative smoke test.
"""
import argparse, json, math, os, shutil, struct, subprocess, sys, tempfile, time
import numpy as np
import torch



def read_tf_bin(path: str):
    with open(path, "rb") as f:
        rows, K = struct.unpack("<ii", f.read(8))
        top_ids = np.fromfile(f, dtype=np.int32, count=rows * K).reshape(rows, K)
        top_lg  = np.fromfile(f, dtype=np.float32, count=rows * K).reshape(rows, K)
        lse     = np.fromfile(f, dtype=np.float32, count=rows)
    return rows, K, top_ids, top_lg, lse


def score_tf_against_ref(top_ids: np.ndarray, top_lg: np.ndarray, lse: np.ndarray,
                         ref_idx: np.ndarray, ref_lp: np.ndarray, vocab_size: int = 248320):
    """Exact forward KL(P_bf16 || P_strata) + Top-1 match from strata top-K logits + exact lse."""
    rows, K = top_ids.shape
    assert ref_idx.shape[0] == rows
    kl_sum = 0.0
    top1_hit = 0
    missing_mass_sum = 0.0
    for r in range(rows):
        if int(top_ids[r, 0]) == int(ref_idx[r, 0]):
            top1_hit += 1
        lp_row = top_lg[r].astype(np.float64) - float(lse[r])
        p_row  = np.exp(lp_row)
        p_top_sum = float(p_row.sum())
        q_rem = max(1e-12, 1.0 - p_top_sum)
        # Map token id -> log_p
        mp = {int(top_ids[r, k]): float(lp_row[k]) for k in range(K)}
        # Conservative fallback log_p for any ref token outside top-K (capped by min top-K prob & residual)
        min_lp = float(lp_row[-1])
        fallback_lp = min(min_lp, math.log(max(1e-12, q_rem / max(1, vocab_size - K))))

        r_idx = ref_idx[r]
        r_lp  = ref_lp[r].astype(np.float64)
        r_p   = np.exp(r_lp)
        q_lp_k = np.empty_like(r_lp)
        for j in range(len(r_idx)):
            tid = int(r_idx[j])
            if tid in mp:
                q_lp_k[j] = mp[tid]
            else:
                q_lp_k[j] = fallback_lp
                missing_mass_sum += float(r_p[j])
        q_p_k = np.exp(q_lp_k)
        p_tail = max(1e-12, 1.0 - float(r_p.sum()))
        q_tail = max(1e-12, 1.0 - float(q_p_k.sum()))
        kl_r = float(np.sum(r_p * (r_lp - q_lp_k))) + p_tail * (math.log(p_tail) - math.log(q_tail))
        if kl_r > 0.0:
            kl_sum += kl_r
    return kl_sum, top1_hit, rows, missing_mass_sum / max(1, rows)


def main():
    ap = argparse.ArgumentParser(description="Score a .strata v1.2 model against BF16 teacher-forced logprobs.")
    ap.add_argument("--runner-bin", required=True, help="Path to compiled .strata runner binary")
    ap.add_argument("--model", required=True, help="Path to .strata file")
    ap.add_argument("--ple-gguf", required=True, help="Path to PLE GGUF (Q8_0 or Q4)")
    ap.add_argument("--eval-ref", required=True, help="Path to eval_bf16_ref.pt reference logprobs")
    ap.add_argument("--teacher-ref", default="", help="Optional teacher_align_bf16.pt for std4 suite")
    ap.add_argument("--mtp", default="", help="Optional path to MTP.strata for speculative parity smoke test")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--top", type=int, default=512)
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    eval_ref = torch.load(args.eval_ref, map_location="cpu", weights_only=True)
    std4_ref = torch.load(args.teacher_ref, map_location="cpu", weights_only=True).get("std4_ref") if (args.teacher_ref and os.path.exists(args.teacher_ref)) else None

    work = tempfile.mkdtemp(prefix="strata_eval_")
    try:
        jobs_path = os.path.join(work, "jobs.jsonl")
        out_dir   = os.path.join(work, "out")
        os.makedirs(out_dir, exist_ok=True)

        job_meta = []
        max_len = 0
        with open(jobs_path, "w") as jf:
            for suite in ["wiki", "chat", "held"]:
                ids_all = eval_ref[suite]["ids"]  # [EN, ET]
                for i in range(ids_all.shape[0]):
                    ids = [int(x) for x in ids_all[i].tolist()]
                    jid = f"{suite}_{i:02d}"
                    rows = len(ids) - 1
                    max_len = max(max_len, len(ids))
                    jf.write(json.dumps({"id": jid, "full_ids": ids, "cont_offset": 0, "rows": rows}) + "\n")
                    job_meta.append((suite, i, jid))
            if std4_ref:
                for sid, sr in std4_ref.items():
                    ids = [int(x) for x in sr["ids"][0].tolist()]
                    jid = f"std4_{sid}"
                    rows = len(ids) - 1
                    max_len = max(max_len, len(ids))
                    jf.write(json.dumps({"id": jid, "full_ids": ids, "cont_offset": 0, "rows": rows}) + "\n")
                    job_meta.append(("std4", sid, jid))

        max_tokens = min(4096, max(1024, max_len))
        cmd = [
            args.runner_bin,
            "--model", args.model,
            "--ple-gguf", args.ple_gguf,
            "--device", str(args.device),
            "--kv", args.kv,
            "--max-tokens", str(max_tokens),
            "--max-ctx", str(max(4096, max_len + 128)),
            "--top", str(args.top),
            "--jobs", jobs_path,
            "--out", out_dir,
        ]
        t0 = time.time()
        print(f"[strata-eval] Running: {' '.join(cmd)}", flush=True)
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            print(cp.stdout)
            print(cp.stderr, file=sys.stderr)
            raise RuntimeError(f"runner binary exited with rc={cp.returncode}")
        for line in cp.stdout.splitlines():
            if any(k in line for k in ("model ", "experts:", "jobs done", "NAN", "packed")):
                print("  " + line, flush=True)

        # Score all jobs against exact BF16 reference!
        agg = {}
        any_nan = False
        for suite, key, jid in job_meta:
            g = json.load(open(os.path.join(out_dir, f"{jid}.gen.json")))
            if g.get("nan"):
                any_nan = True
            rows, K, top_ids, top_lg, lse = read_tf_bin(os.path.join(out_dir, f"{jid}.tf.bin"))
            if suite == "std4":
                ref_idx = std4_ref[key]["top_idx"][0].numpy()
                ref_lp  = std4_ref[key]["top_lp"][0].numpy()
            else:
                ref_idx = eval_ref[suite]["top_idx"][key].numpy()
                ref_lp  = eval_ref[suite]["top_lp"][key].numpy()
            kl_s, t1_s, cnt, miss = score_tf_against_ref(top_ids, top_lg, lse, ref_idx, ref_lp)
            d = agg.setdefault(suite, {"kl_sum": 0.0, "t1_sum": 0, "cnt": 0, "miss_sum": 0.0})
            d["kl_sum"] += kl_s
            d["t1_sum"] += t1_s
            d["cnt"]    += cnt
            d["miss_sum"] += miss * cnt

        results = {"model": args.model, "bytes": os.path.getsize(args.model), "ple": args.ple_gguf, "nan": any_nan, "elapsed_s": time.time() - t0}
        for suite in ["wiki", "chat", "held", "std4"]:
            if suite not in agg:
                continue
            d = agg[suite]
            kl = d["kl_sum"] / max(1, d["cnt"])
            t1 = d["t1_sum"] / max(1, d["cnt"])
            ms = d["miss_sum"] / max(1, d["cnt"])
            results[suite] = {"kl": kl, "top1": t1, "tokens": d["cnt"], "miss_prob": ms}
            print(f"  [strata-eval] {suite:6s}: KL={kl:.6f} | top1={t1*100:.2f}% | miss_p={ms:.5f} | n={d['cnt']}", flush=True)
        results["mean_kl"] = float(np.mean([results[k]["kl"] for k in ["wiki", "chat", "held"]]))
        results["mean_top1"] = float(np.mean([results[k]["top1"] for k in ["wiki", "chat", "held"]]))
        print(f"  [strata-eval] MEAN(wiki,chat,held) KL={results['mean_kl']:.6f} | top1={results['mean_top1']*100:.2f}% | nan={any_nan} ({results['elapsed_s']:.1f}s)", flush=True)

        # Optional MTP speculative smoke test (greedy lossless parity + acceptance + tok/s)!
        if args.mtp and os.path.exists(args.mtp):
            pf = os.path.join(work, "prompts.txt")
            with open(pf, "w") as f:
                for i in range(2):
                    ids = eval_ref["chat"]["ids"][i, :128].tolist()
                    f.write(",".join(str(int(x)) for x in ids) + "\n")
            mcmd = [
                args.runner_bin, "--model", args.model, "--ple-gguf", args.ple_gguf,
                "--mtp", args.mtp, "--spec", "2", "--device", str(args.device),
                "--prompts", pf, "--gen", "48",
            ]
            mcp = subprocess.run(mcmd, capture_output=True, text=True)
            print(f"[strata-mtp-smoke rc={mcp.returncode}]", flush=True)
            for line in mcp.stdout.splitlines():
                if any(k in line for k in ("SUMMARY:", "prompt ", "spec K=", "acceptance")):
                    print("  " + line, flush=True)
            results["mtp_smoke_rc"] = mcp.returncode
            results["mtp_smoke_summary"] = [l for l in mcp.stdout.splitlines() if "SUMMARY:" in l]

        if args.out_json:
            json.dump(results, open(args.out_json, "w"), indent=2)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
