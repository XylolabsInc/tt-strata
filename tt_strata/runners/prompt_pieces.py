# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fixed shapes for prompts of any length.

TT-NN compiles its kernels for the shape of a tensor, one operation after the other, so a prompt with a new shape waits
for minutes. A prompt therefore runs in pieces of the longest length below, and its last piece is padded to one of them.
Layers must give the same result for the real rows whatever the padding, and carry their state over to the next piece.
"""

import os

import torch

TILE = 32
PROMPT_LENGTHS = (32, 128, 512)
PROMPT_PIECE_ENV = "STRATA_PROMPT_PIECE"
ALLOWED_PROMPT_PIECES = (512, 1024, 2048)


def configured_prompt_piece() -> int:
    """Return the configured longest prompt piece from STRATA_PROMPT_PIECE (default 512)."""
    raw = os.environ.get(PROMPT_PIECE_ENV)
    if raw is None or not raw.strip():
        return PROMPT_LENGTHS[-1]
    text = raw.strip()
    if text in ("512", "1024", "2048"):
        return int(text)
    allowed = ", ".join(str(v) for v in ALLOWED_PROMPT_PIECES)
    raise ValueError(f"Invalid {PROMPT_PIECE_ENV}={raw!r}; allowed values are {allowed}")


def prompt_lengths(max_piece: int | None = None) -> tuple[int, ...]:
    """Return the padded prompt piece lengths for the configured or requested longest piece."""
    if max_piece is None:
        piece = configured_prompt_piece()
    else:
        if isinstance(max_piece, bool) or not isinstance(max_piece, int) or max_piece not in ALLOWED_PROMPT_PIECES:
            allowed = ", ".join(str(v) for v in ALLOWED_PROMPT_PIECES)
            raise ValueError(f"Invalid prompt piece {max_piece!r}; allowed values are {allowed}")
        piece = max_piece
    extra = tuple(v for v in ALLOWED_PROMPT_PIECES if PROMPT_LENGTHS[-1] < v <= piece)
    return PROMPT_LENGTHS + extra


def prompt_pieces(
    length: int, max_seq: int, lengths: tuple[int, ...] | None = None, *, trim_to_limit: bool = True,
) -> list[tuple[int, int, int]]:
    """Split a prompt into (first position, tokens, padded rows). `lengths` are the padded rows a runner uses."""
    lengths = prompt_lengths() if lengths is None else lengths
    if not 0 < length <= max_seq:
        raise ValueError(f"A prompt of {length} tokens does not fit into {max_seq} positions")
    longest, pieces = lengths[-1], []
    for start in range(0, length, longest):
        tokens = min(longest, length - start)
        rows = next(rows for rows in lengths if rows >= tokens)
        if trim_to_limit:
            rows = min(rows, (max_seq + TILE - 1) // TILE * TILE - start)
        pieces.append((start, tokens, rows))
    return pieces


def _replicated(dev, chips: int) -> dict:
    import ttnn

    return {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}


def prefill_rope(rope, start: int, rows: int):
    import ttnn

    cos, sin = rope.prefill(start, rows)
    if start == 0 and rows == rope.max_seq:
        return ttnn.clone(cos), ttnn.clone(sin)
    return cos, sin


def later_piece_mask(dev, chips: int, pos_start: int, rows: int, max_seq: int, *, hidden_value: float = float("-inf")):
    """Causal mask of the prompt rows from pos_start on over the whole cache, so that its shape never depends on pos_start."""
    import ttnn

    hidden = torch.arange(max_seq)[None, :] > torch.arange(pos_start, pos_start + rows)[:, None]
    return ttnn.as_tensor(
        torch.zeros(rows, max_seq).masked_fill(hidden, hidden_value).to(torch.bfloat16).reshape(1, 1, rows, max_seq),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **_replicated(dev, chips),
    )


def set_padded_rows(tensors: list, real_n: int, value: float, dev, chips: int) -> list:
    """Replace the rows from real_n on in [1, 1, rows, *] tiles by value. Frees the inputs."""
    import ttnn

    rows = int(tensors[0].shape[-2])
    if real_n >= rows:
        return tensors
    keep = torch.zeros(1, 1, rows, 1, dtype=torch.bfloat16)
    keep[:, :, :real_n] = 1.0
    kw = dict(layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_replicated(dev, chips))
    out = []
    for t in tensors:
        keep_t = ttnn.as_tensor(keep, dtype=ttnn.bfloat16, **kw)
        kept = ttnn.multiply(t, keep_t)
        ttnn.deallocate(t); ttnn.deallocate(keep_t)
        if value:
            fill = ttnn.as_tensor((1.0 - keep) * value, dtype=ttnn.bfloat16, **kw)
            filled = ttnn.add(kept, fill)
            ttnn.deallocate(kept); ttnn.deallocate(fill)
            kept = filled
        out.append(kept)
    return out


def one_row(x, row: int, *, layout=None):
    """Read one row of a tiled [1, 1, rows, dim] tensor and free the input."""
    import ttnn

    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(x)
    dev = rm.device()
    index = ttnn.from_torch(
        torch.tensor([row], dtype=torch.int32), dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, **_replicated(dev, dev.get_num_devices()),
    )
    out = ttnn.embedding(index, rm, layout=ttnn.TILE_LAYOUT if layout is None else layout)
    ttnn.deallocate(index)
    ttnn.deallocate(rm)
    return ttnn.unsqueeze_to_4D(out)


def warm_up_steps(*, reset, prefill, decode, limit: int, far: int | None = None, starts=None, vocab: int = 1000, lengths=None):
    """Every shape a request can use, as (what, function) for server_warmup.warm_up.

    prefill(tokens) and decode(token, position) return the next token. `limit` is the longest prompt. `starts` are the
    positions from which on a later piece has shapes of its own. `far` is the first position at which decoding changes
    its shape without a longer prompt, if there is one.
    """
    def answer(length: int, positions=None):
        reset()
        token = prefill([1 + i % (vocab - 1) for i in range(length)])
        for pos in range(length, min(length + 4, limit)) if positions is None else positions:
            token = decode(token, pos)

    lengths = prompt_lengths() if lengths is None else lengths
    first, *others = lengths
    yield "a first answer", lambda: answer(max(1, min(first - 1, limit)))
    # Two tokens: whatever pools groups of tokens completes its first group while decoding.
    prompts = [2] + [rows - 1 for rows in others]
    starts = [start for start in sorted(starts or lengths[-1:]) if start < limit]
    for start in starts:
        # A prompt that goes on to the next start has a whole piece at this one.
        rows_here = lengths if start == starts[-1] else lengths[:-1]
        prompts += [min(start + rows - 1, limit) for rows in rows_here]
    if limit % lengths[-1] and (limit + 1) % lengths[-1] not in (0, *lengths):
        prompts.append(limit)  # the end of the cache cuts the last piece to a size of its own
    for length in dict.fromkeys(prompts):
        if length <= limit:
            yield f"a prompt of {length} tokens", lambda length=length: answer(length)
    if far is not None:
        yield f"decoding past {far} tokens", lambda: answer(8, range(far, far + 3))


def paged_prefill_tables(kv, pos_start: int):
    """Keep the page tables and offset for a later prompt piece on the device."""
    import ttnn

    block = int(kv.k.shape[2])
    pages = kv.__dict__.setdefault("piece_pages", {})
    if pos_start not in pages:
        # The page table seen from pos_start on. It keeps its length, so that its shape is the same for every piece.
        from_here = torch.arange(kv.blocks, dtype=torch.int32).roll(-(pos_start // block)).reshape(1, -1)
        rm = dict(dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=kv.device)
        dev_kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(kv.device)} if getattr(kv.device, "get_num_devices", lambda: 1)() > 1 else {}
        # SDPA wants a table of 8, 16, ... pages. The added ones lie behind every query, so the causal mask hides them.
        whole = torch.nn.functional.pad(torch.arange(kv.blocks, dtype=torch.int32), (0, -kv.blocks % 8)).reshape(1, -1)
        pages[pos_start] = (
            ttnn.from_torch(from_here, **rm, **dev_kw),
            ttnn.from_torch(whole, **rm, **dev_kw),
            ttnn.from_torch(torch.tensor([pos_start], dtype=torch.int32), **rm, **dev_kw),
        )
    return pages[pos_start]


def _window_read_tables(kv, pos_start, rows, window):
    """Rebase only SDPA's view. Keep one complete window before the first query."""
    import ttnn

    block = int(kv.k.shape[2])
    first = (pos_start - window) // block
    end = (pos_start + rows + block - 1) // block
    pages = kv.__dict__.setdefault("window_pages", {})
    key = first, end, window
    if key not in pages:
        table = torch.arange(first, end, dtype=torch.int32)
        table = torch.nn.functional.pad(table, (0, -len(table) % 8)).reshape(1, -1)
        rm = dict(dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=kv.device,
                  **_replicated(kv.device, kv.device.get_num_devices()))
        pages[key] = (
            ttnn.from_torch(table, **rm),
            ttnn.from_torch(torch.tensor([window], dtype=torch.int32), **rm),
        )
    return pages[key]


def attend_paged(kv, q, k, v, pos_start: int, *, fill=None, bound_window=False, **kw):
    """Write a piece's keys and values [1, heads, rows, dim] to a PagedKV cache and attend from q.

    The first piece attends to itself, later ones to the cache. `fill` replaces (k, v) in the cache when its format
    differs. Frees nothing.
    """
    import ttnn

    k_cache, v_cache = fill or (k, v)
    if pos_start == 0:
        kv.fill(k_cache, v_cache)
        return ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, **kw)
    table, whole, start = paged_prefill_tables(kv, pos_start)
    kv.fill(k_cache, v_cache, page_table=table)
    if bound_window:
        window = kw.get("sliding_window_size")
        if window and pos_start > window and (pos_start - window) % int(kv.k.shape[2]) == 0:
            whole, start = _window_read_tables(kv, pos_start, int(q.shape[-2]), window)
    return ttnn.transformer.chunked_scaled_dot_product_attention(
        q, kv.k, kv.v, whole, chunk_start_idx_tensor=start, **kw
    )


def window_span(start_pos: int, rows: int, window: int) -> tuple[int, int, int]:
    """Which cache rows the sliding window of `rows` queries from start_pos on needs: (first row, rows, lead).

    The cache holds position p in row p + lead, so that a full window lies before position 0 as well and the number of
    rows never depends on the position. A piece of a prompt starts at a tile; a single row may start anywhere.
    """
    lead = (window + TILE - 1) // TILE * TILE
    if rows == 1:
        return (start_pos + lead - window + 1) // TILE * TILE, lead + TILE, lead
    return start_pos, lead + rows, lead


def window_mask(start_pos: int, real_n: int, rows: int, window: int) -> torch.Tensor:
    """What the queries see of `window_span`: 0 for visible, -1e9 for hidden, [1, 1, rows, span]."""
    first, span, lead = window_span(start_pos, rows, window)
    query = torch.arange(start_pos, start_pos + rows)[:, None]
    key = torch.arange(first - lead, first - lead + span)[None, :]
    seen = (key >= 0) & (key <= query) & (key > query - window)
    seen[real_n:] = False
    return torch.where(seen, 0.0, -1e9).to(torch.bfloat16).reshape(1, 1, rows, span)


GROUPS = 512  # the first step of a compressed cache, a multiple of the longest piece


def groups_step(lengths: tuple[int, ...] | None = None) -> int:
    """First step of a compressed cache: a multiple of the longest configured piece."""
    longest = (prompt_lengths() if lengths is None else lengths)[-1]
    return max(GROUPS, longest)


def groups_capacity(rows_seen: int, rate: int, most: int, *, step: int | None = None) -> int:
    """How many rows of compressed groups the attention reads once `rows_seen` positions are filled.

    Few steps, so that short contexts stay fast and the warm-up can run them all. The steps lie where pieces begin. A step
    that would be close to `most` is left out.
    """
    capacity = groups_step() if step is None else int(step)
    while capacity < rows_seen // rate:
        capacity *= 2
    return most if capacity * 9 // 8 >= most else capacity


def groups_starts(rate: int, max_seq: int, *, step: int | None = None) -> tuple[int, ...]:
    """The positions at which groups_capacity takes its next step, as `starts` for warm_up_steps."""
    base = groups_step() if step is None else int(step)
    starts, start, most = [], base * rate, max_seq // rate
    while start < max_seq:
        if groups_capacity(start, rate, most, step=base) != groups_capacity(start + rate, rate, most, step=base):
            starts.append(start)
        start *= 2
    return tuple(starts)


def groups_mask(start_pos: int, real_n: int, rows: int, rate: int, groups: int, capacity: int) -> torch.Tensor:
    """What the queries see of `capacity` compressed groups of which `groups` are complete: [1, 1, rows, capacity]."""
    query = torch.arange(start_pos, start_pos + rows)[:, None]
    index = torch.arange(capacity)[None, :]
    seen = (index < groups) & (index < (query + 1) // rate)
    seen[real_n:] = False
    return torch.where(seen, 0.0, -1e9).to(torch.bfloat16).reshape(1, 1, rows, capacity)


def pages_from(owner, name: str, pages: int, first_row: int, dev, chips: int):
    """The identity page table of a cache seen from a row on. Keeps its length, so that its shape is always the same."""
    import ttnn

    assert first_row % TILE == 0, first_row
    tables = owner.__dict__.setdefault("piece_tables", {})
    if (name, first_row) not in tables:
        order = torch.arange(pages, dtype=torch.int32).roll(-(first_row // TILE)).reshape(1, -1)
        tables[name, first_row] = ttnn.from_torch(
            order, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **_replicated(dev, chips),
        )
    return tables[name, first_row]
