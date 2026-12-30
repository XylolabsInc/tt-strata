# SPDX-License-Identifier: Apache-2.0
"""Run the gather schedule on physical FP32 tile faces, including invalid padding."""
import numpy as np
from tt_strata.kernels.bh_gdp_rows import WIDTHS, batches, plan


def test_recurrence_operands():
    rng = np.random.default_rng(11)
    inputs = [rng.integers(2**32, size=(n, 1024), dtype=np.uint32) for n in (160, 60, 1, 1)]
    dest = [np.zeros((10 * ((w+31)//32), 1024), dtype=np.uint32) for w in WIDTHS]
    seen = set()
    groups = list(batches())
    assert len(groups) == 100
    for group in groups:
        assert len(group) in (2, 3) and len({t[2] < 32 for t in group}) == 1
    for src, page, column, dst, out_page in (t for group in groups for t in group):
        assert (dst, out_page) not in seen
        seen.add((dst, out_page))
        x = inputs[src][page]
        y = dest[dst][out_page]
        if column == 32:
            y[:16] = x[:16]
            y[256:272] = x[256:272]
        else:
            y[0] = x[256*(column//16) + column%16]
    assert len(seen) == sum(len(t) for t in dest) == 260

    def logical(t):
        return t.reshape(-1, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)
    qk, v, decay, beta = [logical(t)[:, 0] for t in inputs]
    k = qk[40:].reshape(10, 3, 128)
    v = v.reshape(10, 3, 64)
    b = beta[0, :30].reshape(10, 3, 1)
    expected = [qk[:40].reshape(10, 128), *k.transpose(1,0,2), *v.transpose(1,0,2),
                decay[0,:10,None], *b.transpose(1,0,2)]
    for x, gold in zip(dest, expected, strict=True):
        rows = logical(x)
        assert not rows[:, 1:].any()
        values = rows[:, 0].reshape(10, -1)
        np.testing.assert_array_equal(values[:, :gold.shape[1]], gold)
        assert not values[:, gold.shape[1]:].any()


def test_recurrence_state_and_output(monkeypatch):
    """Run all three Python branches with the same reduction along K."""
    import importlib.util
    import sys
    from types import SimpleNamespace
    from tt_strata.kernels import bh_gdp_l1, bh_gdp_rows

    # Load a private module instance so the stand-ins do not leak to other tests.
    spec = importlib.util.find_spec("tt_strata.runners.bh_nemochonk")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    spec.loader.exec_module(module)

    class Array(np.ndarray):
        def is_sharded(self):
            return False

    def mm(a, b, transpose_a=False, **kwargs):
        # Make K order independent of BLAS and of the number of output columns.
        if transpose_a:
            a = a.swapaxes(-1, -2)
        return (a[..., :, :, None] * b[..., None, :, :]).sum(axis=-2, dtype=np.float32)

    def stripe(qk, values, decay, beta, state, scale):
        out = np.empty((1, 10, 1, 64), dtype=np.float32)
        for worker in range(20):
            head, half = divmod(worker, 2)
            cols = slice(half*32, (half+1)*32)
            st = state[0, head, :, cols] * decay.flat[head]
            for u in range(3):
                k = qk[0, 10 + 3*head + u]
                pred = mm(k, st)
                delta = (values[head, u, :, cols] - pred) * beta.flat[3*head+u]
                st = st + mm(k, delta, transpose_a=True)
            state[0, head, :, cols] = st
            out[0, head, :, cols] = mm(qk[0, head] * scale, st)
        return out

    def split(qk, v, decay, beta):
        src = [x.reshape(-1, 32) for x in (qk, v, decay, beta)]
        dst = [np.zeros((10*((w+31)//32), 32), dtype=np.float32) for w in WIDTHS]
        for i, page, col, j, out in plan():
            if col == 32:
                dst[j][out] = src[i][page]
            else:
                dst[j][out, 0] = src[i][page, col]
        rows = [x.reshape(1, 10, 1, -1)[..., :w] for x, w in zip(dst, WIDTHS)]
        return rows[0], rows[1:4], rows[4:7], rows[7], rows[8:]

    tt = SimpleNamespace(
        float32=np.float32, bfloat16=np.float32, ROW_MAJOR_LAYOUT=0, TILE_LAYOUT=1,
        slice=lambda x,a,b: x[tuple(slice(i,j) for i,j in zip(a,b))],
        typecast=lambda x,t: x.astype(t), to_layout=lambda x,t: x, deallocate=lambda x: None,
        experimental=SimpleNamespace(view=np.reshape), reshape=np.reshape, copy=lambda src,dst: np.copyto(dst,src),
        multiply=np.multiply, add=np.add, subtract=np.subtract, matmul=mm,
        clamp=lambda x,min: np.maximum(x,min), softplus=lambda x: np.logaddexp(0, x),
        exp=np.exp, sigmoid=lambda x: 1/(1+np.exp(-x)), silu=lambda x: x/(1+np.exp(-x)),
        sum=lambda x,dim,keepdim,**kw: np.sum(x,axis=dim,keepdims=keepdim),
        rsqrt=lambda x,**kw: 1/np.sqrt(x), fill_implicit_tile_padding=lambda x,v: x)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(bh_gdp_rows, "split", split)
    monkeypatch.setattr(bh_gdp_l1, "recurrence", stripe)
    monkeypatch.setenv("STRATA_TILE_GDP", "1")
    monkeypatch.setenv("STRATA_HEAD_RMS", "0")
    monkeypatch.setenv("STRATA_NEMO_GDP_PREP", "0")
    monkeypatch.setenv("STRATA_NEMO_QK_L2", "0")
    rng = np.random.default_rng(7)
    def sample(*shape):
        return rng.standard_normal(shape, dtype=np.float32).view(Array)
    obj = module.BlackholeGDP.__new__(module.BlackholeGDP)
    obj.__dict__.update(chips=4, H_loc=10, U=3, Dk=128, Dv=64, conv_k=4, q_loc=1280, k_loc=3840,
                        c_conv=7040, g_loc=640, q_scale=128**-.5, _ck_f32=None, decay_lb=-20.,
                        dt_bias=sample(1,1,1,32), neg_exp_a=-np.exp(sample(1,1,1,32)),
                        o_norm_w=sample(1,10,1,64), eps=1e-6)
    rows = [[sample(1,1,1,n) for n in (7040,640,32,32)] for _ in range(3)]
    initial = sample(1,10,128,64)
    def run(enabled, l1="0", *, flash_decode=True):
        obj.state = initial.copy()
        monkeypatch.setenv(bh_gdp_rows.SWITCH, enabled)
        monkeypatch.setenv("STRATA_NEMO_GDP_L1", l1)
        return [(obj._recurrence_one(*row, flash_decode=flash_decode), obj.state.copy()) for row in rows]
    reference = run("0")
    for variant in (run("1"), run("1", "1"), run("1", "1", flash_decode=False)):
        for old, new in zip(reference, variant, strict=True):
            for a, b in zip(old, new, strict=True):
                np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
