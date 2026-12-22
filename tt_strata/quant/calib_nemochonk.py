# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Calibrate Strata experts for NemoChonk (Nano and Flash) and write the stores `pack_nemochonk_flash --calib-codes` reads.

One pass over the decoder blocks. The native model runs over the calibration text; for every MoE block the latent inputs,
expert ids and routing weights of each token are kept. Per expert the Hessian of the FWHT-rotated inputs is accumulated
(gate/up from the latent input, down from the activation output, one block per device slice) and
`calibrate_strata_codes` picks codes and scales for the unchanged S2_K / S3_K tile format. Every fourth calibration
sequence is held out: the log shows each block's routed-output error on it, round to nearest against calibrated.

With `--score-text`, native, round-to-nearest and calibrated experts also run over that text, and the exact KL against the
native model is printed at the end. See docs/calibration.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from tt_strata.format.strata_calib import (
    CALIB_STORE_FORMAT,
    calibrate_strata_codes,
    dequant,
    pack_codes,
    rtn_packer_codes,
    unpack_codes,
)
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, FWHT_BLOCK, GROUP_G, fwht128
from tt_strata.verify import nemochonk_ref as ref

DAMP = 0.01
# Virtual tokens with the block's mean diagonal added to every expert's Hessian, and polish sweeps, per projection.
PRIOR, SWEEPS = {"w1": 256.0, "w2": 1024.0}, {"w1": 2, "w2": 1}
SCORE_LEN = 512
BATCH = 8


def log(*a) -> None:
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Routed:
    """Tokens routed to each expert: latent inputs, squared-loss weights, split into fitted and held-out sequences."""

    def __init__(self, z, ids, w, fitted, experts: int):
        k = ids.shape[1]
        e, tok = ids.flatten(), torch.arange(len(z), device=z.device).repeat_interleave(k)
        order = torch.argsort(e * 2 + (~fitted[tok]).long(), stable=True)
        self.z, self.tok, self.w = z, tok[order], w.flatten()[order]
        self.end = torch.bincount(e, minlength=experts).cumsum(0).tolist()
        self.fit = torch.bincount(e[fitted[tok]], minlength=experts).tolist()
        self.tokens = float(fitted.sum())

    def __call__(self, e: int, held_out: bool = False):
        a = self.end[e - 1] if e else 0
        s = slice(a + self.fit[e], self.end[e]) if held_out else slice(a, a + self.fit[e])
        return self.z[self.tok[s]], self.w[s]


def unrotate(q, s, codec: int) -> torch.Tensor:
    return fwht128(dequant(q.float(), s.float(), codec)).to(torch.bfloat16)


def stored_weights(entry: dict, codec: int, rows: list[int], shape, dev) -> torch.Tensor:
    q = unpack_codes(entry["q"][rows].to(dev), codec, (len(rows), *shape))
    return unrotate(q, entry["s"][rows].to(dev), codec)


def calibrate_block(
    routed: Routed, w1, w2, plan: dict[str, list[int]], c: ref.Config, w2_slice: int, chunk: int
) -> dict:
    """Codes and scales for every expert of one block, each projection in the codec of `plan`."""
    dev, store = w1.device, {}

    def features(proj: str, e: int):
        x, w = routed(e)
        if proj == "w2":
            x = ref.activation(F.linear(x, w1[e]), c.clamp)
        return fwht128(x.float()) * w[:, None]

    for proj, weight, width in (("w1", w1, w1.shape[2]), ("w2", w2, w2_slice)):
        n, k = weight.shape[1:]
        slices = k // width
        diag = torch.zeros(k, dtype=torch.float64, device=dev)
        for e in range(c.experts):
            if routed.fit[e]:
                diag += features(proj, e).square().sum(0).double()
        slots = max(sum(routed.fit), 1)
        prior = (diag * (PRIOR[proj] / slots / routed.tokens)).float().view(slices, width)
        entry: dict = {"shape": (n, k)}
        for codec in (CODEC_S2K, CODEC_S3K):
            ids = [e for e in range(c.experts) if plan[proj][e] == codec]
            if not ids and codec == CODEC_S3K:
                continue
            q_all, s_all = [], []
            for i in range(0, len(ids), chunk):
                part = ids[i : i + chunk]
                hess = torch.zeros((len(part), slices, width, width), device=dev)
                for j, e in enumerate(part):
                    if routed.fit[e]:
                        x = features(proj, e).view(-1, slices, width).transpose(0, 1)
                        hess[j] = x.transpose(1, 2) @ x / routed.tokens
                    hess[j].diagonal(dim1=1, dim2=2).add_(prior)
                rot = fwht128(weight[part].float()).view(len(part), n, slices, width).transpose(1, 2)
                q, s, _ = calibrate_strata_codes(
                    rot.reshape(-1, n, width),
                    hess.view(-1, width, width),
                    codec,
                    damp=DAMP,
                    passes=1,
                    cd_sweeps=SWEEPS[proj],
                    inplace_hessian=True,
                )
                q = q.view(len(part), slices, n, width).transpose(1, 2).reshape(len(part), n, k)
                s = s.view(len(part), slices, n, -1).transpose(1, 2).reshape(len(part), n, k // GROUP_G)
                q_all.append(pack_codes(q, codec).view(len(part), -1).cpu())
                s_all.append(s.to(torch.bfloat16).cpu())
            per_byte = 4 if codec == CODEC_S2K else 2
            entry[codec] = {
                "q": torch.cat(q_all) if ids else torch.empty((0, n * k // per_byte), dtype=torch.uint8),
                "s": torch.cat(s_all) if ids else torch.empty((0, n, k // GROUP_G), dtype=torch.bfloat16),
                "experts": torch.tensor(ids, dtype=torch.int64),
            }
        store[proj] = entry
    return store


def expert_weights(kind: str, native, store: dict, plan: dict, proj: str, ids: list[int]) -> torch.Tensor:
    """BF16 weights of `ids` as the packer would store them: "rtn" or "calibrated"."""
    out = native(proj, ids).clone()
    for codec in (CODEC_S2K, CODEC_S3K):
        at = [i for i, e in enumerate(ids) if plan[proj][e] == codec]
        if not at:
            continue
        if kind == "rtn":
            out[at] = unrotate(*rtn_packer_codes(fwht128(out[at].float()), codec), codec)
        else:
            entry = store[proj][codec]
            rows = torch.searchsorted(entry["experts"], torch.tensor([ids[i] for i in at])).tolist()
            out[at] = stored_weights(entry, codec, rows, store[proj]["shape"], out.device)
    return out


def held_out_error(routed: Routed, w1, w2, native, store, plan, c: ref.Config) -> dict[str, float]:
    err, energy = {"rtn": 0.0, "calibrated": 0.0}, 0.0
    for i in range(0, c.experts, 16):
        ids = list(range(i, min(c.experts, i + 16)))
        new = {k: [expert_weights(k, native, store, plan, p, ids) for p in ("w1", "w2")] for k in err}
        for j, e in enumerate(ids):
            x, w = routed(e, held_out=True)
            if not len(x):
                continue
            w = w.square()[:, None]

            def run(a, b):
                return F.linear(ref.activation(F.linear(x, a), c.clamp), b).float()

            y = run(w1[e], w2[e])
            energy += float((w * y * y).sum())
            for k, (a, b) in new.items():
                err[k] += float((w * (run(a[j], b[j]) - y).square()).sum())
    return {k: v / max(energy, 1e-30) for k, v in err.items()}


def read_tokens(paths: list[Path], tokenizer: Path | None, count: int, length: int) -> torch.Tensor:
    """`count` sequences of `length` ids from text files, or from a JSON file holding a list of id lists."""
    if len(paths) == 1 and paths[0].suffix == ".json":
        rows = [r[:length] for r in json.loads(paths[0].read_text()) if len(r) >= length]
    else:
        from tt_strata.runners.nemochonk_runner import TekkenV15Tokenizer

        tok = TekkenV15Tokenizer(tokenizer)
        try:
            import regex

            regex.compile(tok.pattern_str)
        except Exception as err:  # without it the tokenizer falls back to a rough pattern, and the ids are wrong
            raise RuntimeError("tokenizing text needs the regex package: pip install regex") from err
        ids = [i for p in paths for i in tok.encode(p.read_text(encoding="utf-8"))]
        rows = [ids[i : i + length] for i in range(0, len(ids) - length + 1, length)]
        if len(rows) > count:  # spread over the whole text
            rows = [rows[i * len(rows) // count] for i in range(count)]
    if len(rows) < count:
        raise ValueError(f"{', '.join(map(str, paths))}: {len(rows)} sequences of {length} tokens, need {count}")
    return torch.tensor(rows[:count])


def shared_windows(a: torch.Tensor, b: torch.Tensor, size: int = 32) -> int:
    seen = {tuple(r[i : i + size]) for r in b.tolist() for i in range(b.shape[1] - size + 1)}
    return sum(tuple(r[i : i + size]) in seen for r in a.tolist() for i in range(a.shape[1] - size + 1))


def load_plan(path: Path | None, subs: list[int], experts: int) -> dict[int, dict[str, list[int]]]:
    """Codec per sublayer, projection and expert, in the packer's --codec-plan format. Without a plan: all S2_K."""
    raw = json.loads(path.read_text()) if path else {str(s): [CODEC_S2K] * experts for s in subs}
    plan = {}
    for s in subs:
        v = raw[str(s)]
        plan[s] = {p: [int(x) for x in (v[p] if isinstance(v, dict) else v)] for p in ("w1", "w2")}
        for codecs in plan[s].values():
            if len(codecs) != experts or not set(codecs) <= {CODEC_S2K, CODEC_S3K}:
                raise ValueError(
                    f"codec plan: sublayer {s} needs {experts} entries of {CODEC_S2K} (S2_K) or {CODEC_S3K} (S3_K)"
                )
    return plan


def save(obj, path: Path) -> None:
    part = path.with_suffix(path.suffix + ".part")
    torch.save(obj, part)
    os.replace(part, path)


def main(argv: list[str] | None = None) -> dict | None:
    ap = argparse.ArgumentParser(description="Calibrate Strata experts for NemoChonk-Nano or NemoChonk-Flash.")
    ap.add_argument("--repo", help="Hugging Face repo to stream the weights from (HF_TOKEN is used when set)")
    ap.add_argument("--revision", help="Full commit hash of --repo")
    ap.add_argument("--src-dir", type=Path, help="Local folder with the consolidated safetensors, instead of --repo")
    ap.add_argument(
        "--calib-text",
        type=Path,
        nargs="+",
        required=True,
        help="UTF-8 text files, or one JSON file with a list of token-id lists",
    )
    ap.add_argument(
        "--score-text",
        type=Path,
        nargs="+",
        help="Text for the KL score, in the same formats; must not overlap --calib-text",
    )
    ap.add_argument("--out", type=Path, required=True, help="Folder for codes_sNN.pt")
    ap.add_argument(
        "--codec-plan", type=Path, help="The JSON plan given to the packer's --codec-plan (default: all S2_K)"
    )
    ap.add_argument("--seqs", type=int, default=24, help="Calibration sequences; every fourth is held out")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument(
        "--score-chunks", type=int, default=12, help=f"Chunks of {SCORE_LEN} tokens; the second half of each is scored"
    )
    ap.add_argument(
        "--n-slices", type=int, default=4, help="The packer's --n-slices: down is calibrated per device slice"
    )
    ap.add_argument("--chunk", type=int, default=32, help="Experts calibrated together; lower it to save GPU memory")
    ap.add_argument("--device", default="cuda", help="cpu works too, but takes days for these models")
    args = ap.parse_args(argv)
    if (args.repo is None) == (args.src_dir is None):
        ap.error("give either --repo with --revision, or --src-dir")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("no CUDA device found; pass --device cpu to run on the CPU anyway")
    if args.seqs < 4:
        ap.error("--seqs must be at least 4: every fourth sequence is held out")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    w = ref.Weights(args.src_dir, args.repo, args.revision)
    c = ref.Config.from_params(w.params)
    width = c.hidden // args.n_slices
    if c.hidden % args.n_slices or width % FWHT_BLOCK or args.seq_len > c.max_len:
        ap.error(
            f"--n-slices must cut {c.hidden} into multiples of {FWHT_BLOCK}, and --seq-len may be at most {c.max_len}"
        )
    tokenizer = args.out / "tekken.json"
    if not tokenizer.is_file() and any(p.suffix != ".json" for p in [*args.calib_text, *(args.score_text or [])]):
        part = tokenizer.with_suffix(".part")
        part.write_bytes(w.read("tekken.json"))
        os.replace(part, tokenizer)
    calib = read_tokens(args.calib_text, tokenizer, args.seqs, args.seq_len)
    score = read_tokens(args.score_text, tokenizer, args.score_chunks, SCORE_LEN) if args.score_text else None
    if score is not None and (shared := shared_windows(calib, score)):
        raise ValueError(f"the calibration and score texts share {shared} windows of 32 tokens")
    fitted = (torch.arange(args.seqs) % 4 != 3).repeat_interleave(args.seq_len).to(dev)
    moe = [b["mixer_idx"] for b in c.blocks if b["ffn_type"] == "moe"]
    plan = load_plan(args.codec_plan, moe, c.experts)

    head = w.tensors(["tok_embeddings.weight", *ref.HEAD_KEYS])
    x = ref.embed(calib, head["tok_embeddings.weight"], c)
    streams = (
        {k: ref.embed(score, head["tok_embeddings.weight"], c) for k in ("native", "rtn", "calibrated")}
        if score is not None
        else {}
    )
    run = {
        "source": w.source
        or f"{args.src_dir} {hashlib.sha256(w.read('consolidated.safetensors.index.json')).hexdigest()}",
        "plan": plan,
        "calib": calib,
        "score": score,
        "slices": args.n_slices,
    }
    done, ckpt = -1, args.out / "progress.pt"
    if ckpt.is_file():
        old = torch.load(ckpt, weights_only=True)

        def equal(a, b) -> bool:
            return torch.equal(a, b) if torch.is_tensor(a) and torch.is_tensor(b) else type(a) is type(b) and a == b

        if not all(equal(old["run"][k], v) for k, v in run.items()):
            raise ValueError(f"{args.out} holds a run with other inputs; use another --out")
        done, x, streams = old["block"], old["x"], old["streams"]
        lost = [b["mixer_idx"] for b in c.blocks if b["ffn_type"] == "moe" and b["block_idx"] <= done]
        lost = [s for s in lost if not (args.out / f"codes_s{s:02d}.pt").is_file()]
        if lost:
            raise ValueError(f"{args.out}: the stores of sublayers {lost} are gone; start again in an empty --out")
        log(f"resuming after block {done}")
    elif any(args.out.glob("codes_s*.pt")):  # never mix the stores of two runs
        raise ValueError(f"{args.out} already holds stores but no progress.pt; use an empty --out")

    def advance(s: torch.Tensor, block: dict, t: dict, experts) -> None:
        for i in range(0, len(s), BATCH):
            s[i : i + BATCH] = ref.forward_block(s[i : i + BATCH].to(dev), block, t, c, experts).cpu()

    reader = ThreadPoolExecutor(1)
    todo = [b for b in c.blocks if b["block_idx"] > done]
    ahead = reader.submit(ref.load_block, w, todo[0], c) if todo else None
    for pos, block in enumerate(todo):
        start = time.time()
        host, packed = ahead.result()
        ahead = reader.submit(ref.load_block, w, todo[pos + 1], c) if pos + 1 < len(todo) else None
        t = {k: v.to(dev) for k, v in host.items()}
        note = ""
        if not packed:
            for s in (x, *streams.values()):
                advance(s, block, t, None)
        else:
            sub = block["mixer_idx"]
            packed = {k: v.to(dev) for k, v in packed.items()}

            def native(proj: str, ids) -> torch.Tensor:
                return ref.dequant_mxfp4(packed[proj, "raw"][ids], packed[proj, "scale"][ids])

            def fill(make) -> tuple[torch.Tensor, torch.Tensor]:
                for i in range(0, c.experts, 16):
                    ids = list(range(i, min(c.experts, i + 16)))
                    w1[ids], w2[ids] = make("w1", ids), make("w2", ids)
                return w1, w2

            w1 = torch.empty((c.experts, c.hidden, c.latent), dtype=torch.bfloat16, device=dev)
            w2 = torch.empty((c.experts, c.latent, c.hidden), dtype=torch.bfloat16, device=dev)
            fill(native)
            parts = [
                ref.route(ref.shortcut_input(x[i : i + BATCH].to(dev), t, c), t, c) for i in range(0, len(x), BATCH)
            ]
            routed = Routed(*(torch.cat(p) for p in zip(*parts)), fitted, c.experts)
            store = calibrate_block(routed, w1, w2, plan[sub], c, width, args.chunk)
            err = held_out_error(routed, w1, w2, native, store, plan[sub], c)
            note = f"held-out error rtn {err['rtn']:.4f}, calibrated {err['calibrated']:.4f}"
            info = {"seqs": args.seqs, "seq_len": args.seq_len, "n_slices": args.n_slices, "held_out_error": err}
            save(
                {
                    "format": CALIB_STORE_FORMAT,
                    "mixer_sub": sub,
                    **({"source": w.source} if w.source else {}),
                    **store,
                    "calib": info,
                },
                args.out / f"codes_s{sub:02d}.pt",
            )
            advance(x, block, t, (w1, w2))
            for kind, s in streams.items():
                if kind != "native":
                    fill(lambda proj, ids: expert_weights(kind, native, store, plan[sub], proj, ids))
                advance(s, block, t, (w1, w2))
            del w1, w2, routed, packed
        save({"run": run, "block": block["block_idx"], "x": x, "streams": streams}, ckpt)
        log(
            f"block {block['block_idx']:2d} {block['mixer_type']} {block['ffn_type']} {time.time() - start:.0f} s {note}"
        )

    log(f"{len(moe)} stores in {args.out}")
    if score is None:
        return None
    on_dev, result = {k: head[k].to(dev) for k in ref.HEAD_KEYS}, {}
    half = slice(SCORE_LEN // 2, SCORE_LEN - 1)

    def log_probs(kind: str, i: int) -> torch.Tensor:
        return ref.logits(streams[kind][i : i + 1, half].to(dev), on_dev, c)[0].log_softmax(-1)

    for kind in ("rtn", "calibrated"):
        kl = same = 0.0
        for i in range(len(score)):
            p, q = log_probs("native", i), log_probs(kind, i)
            kl += float((p.exp() * (p - q)).sum(-1).double().mean()) / len(score)
            same += float((p.argmax(-1) == q.argmax(-1)).double().mean()) / len(score)
        result[kind] = {"kl": kl, "top1": same}
        log(f"{kind}: KL {kl:.6f}, top-1 agreement {same:.2%}")
    (args.out / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main()
