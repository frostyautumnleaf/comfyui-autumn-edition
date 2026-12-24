"""One MiniMax H3 generation split across several GPUs: the DiT (sequence parallelism) and the Qwen3-VL text encoder.

The DiT, for every model call of the sampler:
- The packed token sequence is cut into one contiguous share per GPU. Each GPU runs the norms, projections and MLPs of every block on its own share.
- For attention the GPUs swap queries, keys and values, so each one holds the whole sequence for its own share of the attention heads, computes exact full
  attention for those, and swaps the results back. Heads are independent and so are queries, so this is the same math as on one GPU: nothing is skipped
  or approximated. Where a head is shared by two GPUs it is cut at a multiple of 128 queries, the block the INT8 attention kernel works in.
- The swaps run on side streams in chunks, so while a GPU computes attention for one chunk the next is still being copied in and the previous one's results
  are being copied out.
- Both kinds of shares follow each GPU's measured speed, for attention and for the other layers separately, and are adjusted several times within a call: a
  hot or power limited card clocks down, and every GPU waits for the slowest one twice per block.

The text encoder: each GPU runs every layer on its own share of the tokens, with the keys and values of the tokens before them (all that causal attention
sees) copied from the other GPUs. Reference pictures go through the vision tower on whichever GPU is free."""
import contextlib
import functools
import logging
import math
import weakref

import torch

import comfy.ldm.minimax.model as h3
import comfy.model_management
import comfy.model_prefetch
import comfy.multigpu_pins
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import AttentionTensorContainer
from comfy.multigpu_split import Balancer, Exchange, Split, split_patcher, weighted_ranges

KEY = "minimax_h3_multigpu"
# Where each GPU's whole attention heads are cut into chunks, so copies of one overlap attention on another. Attention cannot start before the first chunk
# has arrived, and the block cannot go on before the results of the last one have, so those two are small.
HEAD_CHUNK_STOPS = (0.1, 0.4, 0.65, 0.9, 1.0)
# Queries, keys and values are made and sent in this many parts, so that most have arrived when the last are made.
ROW_PARTS = 4
# Queries per block of the attention kernels: heads are only ever shared along these.
QUERY_BLOCK = 128
# Heads can be shared in this many parts.
HEAD_PARTS = 8
# The shares are reconsidered every this many blocks,
REBALANCE_BLOCKS = 5
# and changed if that makes the slowest GPU's share at least this much faster.
REBALANCE_GAIN = 0.015
# Shares of the per-token work of a block, by the size of their weights: qkv_proj, out_proj and the MLP.
QKV_WORK, OUT_WORK, MLP_WORK = 0.3, 0.1, 0.6


# main diffusion model -> its Balancer
_balancers = weakref.WeakKeyDictionary()


class Shares:
    """Which tokens and which part of the attention each GPU does."""

    def __init__(self, tokens, heads, first_query, token_speeds, attention_speeds):
        self.tokens = weighted_ranges(tokens, token_speeds)
        self.first_query = first_query // QUERY_BLOCK * QUERY_BLOCK
        blocks = math.ceil((tokens - self.first_query) / QUERY_BLOCK)
        part = max(1, math.ceil(blocks / HEAD_PARTS))
        parts = math.ceil(blocks / part)
        # chunks[rank] = [(first head, stop head, first query, stop query), ...]
        self.chunks = []
        for a, b in weighted_ranges(heads * parts, attention_speeds):
            chunks = []

            def queries(first, stop):
                return self.first_query + first * part * QUERY_BLOCK, min(self.first_query + stop * part * QUERY_BLOCK, tokens)

            first_head, first_part = divmod(a, parts)
            last_head, last_part = divmod(b, parts)
            if first_head == last_head:
                chunks.append((first_head, first_head + 1) + queries(first_part, last_part))
            else:
                if first_part > 0:
                    chunks.append((first_head, first_head + 1) + queries(first_part, parts))
                    first_head += 1
                start = first_head
                for fraction in HEAD_CHUNK_STOPS:
                    stop = first_head + math.ceil((last_head - first_head) * fraction)
                    if stop > start:
                        chunks.append((start, stop) + queries(0, parts))
                        start = stop
                if last_part > 0:
                    chunks.append((last_head, last_head + 1) + queries(0, last_part))
            self.chunks.append(chunks)

    def result_rows(self, owner, chunk):
        """The (start, stop) tokens of GPU 'owner' that 'chunk' computes attention results for."""
        start, stop = self.tokens[owner]
        lo, hi = max(start, chunk[2]), min(stop, chunk[3])
        return (lo, hi) if lo < hi else None


def attention(attn, x, rope, transformer_options, rank, exchange, shares, balancer):
    """Exact full-sequence attention for this GPU's tokens 'x', with the heads split across the GPUs. Returns results for the tokens from
    shares.first_query on (None if this GPU has none of them)."""
    heads, head_dim = attn.heads, attn.head_dim
    dtype = x.dtype
    compute = torch.cuda.current_stream(x.device)
    mine = shares.chunks[rank]

    def row_parts(rows):
        return [(rows * i // ROW_PARTS, rows * (i + 1) // ROW_PARTS) for i in range(ROW_PARTS)]

    # where the other GPUs' tokens for this GPU's heads land, as [tokens, 3 * chunk heads, head_dim] per chunk
    qkv_in = []
    landings = []
    for source, (start, stop) in enumerate(shares.tokens):
        if source == rank:
            qkv_in.append(None)
            landings.append(None)
        else:
            qkv_in.append([torch.empty((stop - start, 3 * (b - a), head_dim), dtype=dtype, device=x.device) for a, b, _, _ in mine])
            landings.append([buffer[a:b] for a, b in row_parts(stop - start) for buffer in qkv_in[source]])
    buffers_ready = torch.cuda.Event()
    buffers_ready.record(compute)
    # this GPU's tokens for each chunk of every GPU's heads
    outgoing = [[] for _ in shares.chunks]
    for start, stop in row_parts(x.shape[0]):
        with balancer.timed(rank, "tokens", (stop - start) * QKV_WORK, compute):
            q, k, v = h3.linear(attn.qkv_proj, x[start:stop]).split(heads * head_dim, dim=-1)
        v = v.view(stop - start, heads, head_dim)
        # same per-token RMSNorm + rope as the single-GPU block
        q = q.view(1, stop - start, heads, head_dim)
        k = k.view(1, stop - start, heads, head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope[:, start:stop], qw, kw, epsilon=attn.q_norm.eps, rot_dim=rope.shape[-3] * 2)
        q, k = q[0], k[0]
        pieces = [[torch.cat([q[:, a:b], k[:, a:b], v[:, a:b]], dim=1) for a, b, _, _ in chunks] for chunks in shares.chunks]
        del q, k, v
        ready = torch.cuda.Event()
        ready.record(compute)
        for dest, chunk_pieces in enumerate(pieces):
            outgoing[dest] += [(piece, ready) for piece in chunk_pieces]
        del pieces, chunk_pieces
    qkv_events = exchange.swap(rank, outgoing, landings, buffers_ready)
    del landings
    # where the other GPUs' heads for this GPU's tokens land, allocated before the attention work is queued so copies into them need not wait for it
    results_in = []
    for source, chunks in enumerate(shares.chunks):
        buffers = []
        for chunk in chunks:
            rows = shares.result_rows(rank, chunk)
            if source == rank or rows is None:
                buffers.append(None)
            else:
                buffers.append(torch.empty((rows[1] - rows[0], (chunk[1] - chunk[0]) * head_dim), dtype=dtype, device=x.device))
        results_in.append(buffers)
    results_ready = torch.cuda.Event()
    results_ready.record(compute)
    results = [[] for _ in shares.tokens]
    total = shares.tokens[-1][1]
    for c, chunk in enumerate(mine):
        count = chunk[1] - chunk[0]
        for events in qkv_events:
            if events is not None:
                # copies from one GPU finish in order: the chunk is complete with its last rows
                compute.wait_event(events[(ROW_PARTS - 1) * len(mine) + c])
        with balancer.timed(rank, "attention", count * (chunk[3] - chunk[2]), compute):
            # straight into the [heads, tokens, head_dim] layout attention works on
            qkv = torch.empty((3 * count, total, head_dim), dtype=dtype, device=x.device)
            for source, (start, stop) in enumerate(shares.tokens):
                if source == rank:
                    for part, (a, b) in enumerate(row_parts(stop - start)):
                        qkv[:, start + a:start + b].copy_(outgoing[rank][part * len(mine) + c][0].transpose(0, 1))
                else:
                    qkv[:, start:stop].copy_(qkv_in[source][c].transpose(0, 1))
            q = AttentionTensorContainer(qkv[:count, chunk[2]:chunk[3]].unsqueeze(0))
            k = AttentionTensorContainer(qkv[count:2 * count].unsqueeze(0))
            v = AttentionTensorContainer(qkv[2 * count:].unsqueeze(0))
            del qkv
            out = h3.optimized_attention(q, k, v, count, preferred_attention=attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options)
            del q, k, v
        event = torch.cuda.Event()
        event.record(compute)
        out = out.squeeze(0)
        for owner in range(len(shares.tokens)):
            rows = shares.result_rows(owner, chunk)
            results[owner].append((None if rows is None else out[rows[0] - chunk[2]:rows[1] - chunk[2]], event))
        del out
    exchange.release(rank)
    del outgoing, qkv_in
    result_events = exchange.swap(rank, results, results_in, results_ready)
    start, stop = shares.tokens[rank]
    start = max(start, shares.first_query)
    out = torch.empty((stop - start, heads, head_dim), dtype=dtype, device=x.device) if start < stop else None
    for source, chunks in enumerate(shares.chunks):
        for c, chunk in enumerate(chunks):
            rows = shares.result_rows(rank, chunk)
            if rows is None:
                continue
            if source == rank:
                piece = results[rank][c][0]
            else:
                compute.wait_event(result_events[source][c])
                piece = results_in[source][c]
            out[rows[0] - start:rows[1] - start, chunk[0]:chunk[1]] = piece.view(rows[1] - rows[0], chunk[1] - chunk[0], head_dim)
            piece = None
    del results_in
    exchange.release(rank)
    del results
    if out is None:
        return None
    with balancer.timed(rank, "tokens", (stop - start) * OUT_WORK, compute):
        return h3.linear(attn.out_proj, out.view(stop - start, heads * head_dim))


def local_segments(mod_segments, start, stop):
    """Clips the packed sequence's (start, stop, mod_row) modulation segments to a token range, in positions relative to its start."""
    result = []
    for a, b, row in mod_segments:
        lo = max(a, start)
        hi = min(b, stop)
        if lo < hi:
            result.append((lo - start, hi - start, row[lo - a:hi - a] if isinstance(row, torch.Tensor) else row))
    return result


def run_block(block, x, t_emb, mod_segments, rope, transformer_options, rank, exchange, shares, balancer):
    """DiTBlock.forward for one GPU's tokens. Tokens before shares.first_query are only used as keys and values, and come back unfinished."""
    start, stop = shares.tokens[rank]
    segments = local_segments(mod_segments, start, stop)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    h = h3._mod_scale_shift(block.norm1(x), shift_msa, scale_msa, segments)
    out = attention(block.attn, h, rope[:, start:stop], transformer_options, rank, exchange, shares, balancer)
    del h
    if out is None:
        return x
    done = max(start, shares.first_query)
    if done > start:
        segments = local_segments(mod_segments, done, stop)
    rows = x[done - start:]
    h3._mod_gate(rows, gate_msa, out, segments)
    del out
    with balancer.timed(rank, "tokens", (stop - done) * MLP_WORK, torch.cuda.current_stream(x.device)):
        h = h3._mod_scale_shift(block.norm2(rows), shift_mlp, scale_mlp, segments)
        for hs in h.tensor_split(max(1, math.ceil(h.shape[0] / (2 * h3.MLP_CHUNK_TOKENS)))):
            hs.copy_(block.mlp(hs))
        h3._mod_gate(rows, gate_mlp, h, segments)
    return x


def unsupported_reason(dm, transformer_options):
    """A reason the single-GPU path must run instead, or None. Raises for setups that cannot be split correctly."""
    if transformer_options.get("seamless_tiling"):
        return "seamless tiling"
    if len(transformer_options.get("patches_replace", {}).get("dit", {})) > 0:
        return "block replace patches"
    for block in dm.blocks:
        if "forward" in block.__dict__ or "forward" in block.attn.__dict__:
            raise RuntimeError("Multi-GPU generation cannot run with nodes that replace MiniMax H3 block code (such as H3 Optimizations' memory optimization or sparse attention). Disable those, or disable multi-GPU generation.")
    return None


def slowest(shares, tokens_speeds, attention_speeds):
    """How long the slowest GPU takes for its share of the tokens and of the attention, relative to perfectly balanced shares."""
    tokens = [(b - a) / speed for (a, b), speed in zip(shares.tokens, tokens_speeds)]
    queries = [sum((c[1] - c[0]) * (c[3] - c[2]) for c in chunks) / speed for chunks, speed in zip(shares.chunks, attention_speeds)]
    ideal_tokens = sum(b - a for a, b in shares.tokens) / sum(tokens_speeds)
    ideal_queries = sum((c[1] - c[0]) * (c[3] - c[2]) for chunks in shares.chunks for c in chunks) / sum(attention_speeds)
    return 0.5 * max(tokens) / ideal_tokens + 0.5 * max(queries) / ideal_queries


def run_blocks(dm, split, h, t_emb, mod_segments, layout, transformer_options):
    """Replacement for MiniMaxH3Model._run_blocks that runs every block on all GPUs at once."""
    reason = unsupported_reason(dm, transformer_options)
    total = h.shape[0]
    if reason is not None or total < split.count * 2 * QUERY_BLOCK or comfy.model_management.in_training:
        if reason is not None:
            logging.warning(f"MiniMax H3 multi-GPU: {reason} active, running this model call on one GPU.")
        return type(dm)._run_blocks(dm, h, t_emb, mod_segments, layout, transformer_options)
    heads = dm.blocks[0].attn.heads
    balancer = _balancers.get(dm)
    if balancer is None or balancer.count != split.count:
        balancer = Balancer(split.count, ("tokens", "attention"))
        _balancers[dm] = balancer
    rope = h3.rope_rotation_table(dm.rope_freqs(layout.position_ids, h.device), h.dtype)
    # only the target streams are read after the last block, so that one computes nothing else
    first_target = min(a for a, _, kind in layout.segments if kind in ("audio", "video"))
    last = len(dm.blocks) - 1

    def new_shares(first_query=0):
        balancer.collect()
        return Shares(total, heads, first_query, balancer.speeds("tokens"), balancer.speeds("attention"))

    exchange = Exchange(split.devices)
    first_shares = new_shares()
    history = [first_shares]

    def reconsider():
        shares = new_shares()
        speeds = balancer.speeds("tokens"), balancer.speeds("attention")
        if slowest(history[-1], *speeds) - slowest(shares, *speeds) >= REBALANCE_GAIN:
            history.append(shares)
        return history[-1]

    def last_shares():
        shares = new_shares(first_target)
        # moving tokens for a single block is not worth it
        shares.tokens = history[-1].tokens
        return shares

    def run_rank(rank):
        device = split.devices[rank]
        model = split.models[rank]
        shares = first_shares
        start, stop = shares.tokens[rank]
        # each rank pulls its own share, so every allocation happens on the thread that owns the device
        x = h[start:stop].to(device, copy=True)
        local_rope = rope.to(device)
        local_t_emb = t_emb.to(device)
        segments = [(a, b, row.to(device) if isinstance(row, torch.Tensor) else row) for a, b, row in mod_segments]
        options = dict(transformer_options)
        queue = comfy.model_prefetch.make_prefetch_queue(list(model.blocks), device, options)
        for i, block in enumerate(model.blocks):
            comfy.model_prefetch.prefetch_queue_pop(queue, device, block)
            options["block_index"] = i
            if i == last:
                shares = exchange.agree(last_shares)
            elif i > 0 and i % REBALANCE_BLOCKS == 0:
                old, shares = shares, exchange.agree(reconsider)
                x = exchange.move_rows(rank, x, old.tokens, shares.tokens)
            x = run_block(block, x, local_t_emb, segments, local_rope, options, rank, exchange, shares, balancer)
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)
        return x

    comfy.multigpu_pins.resume_sharing()
    try:
        # the memory compiler needs every block to allocate alike, which changing shares do not
        with comfy.model_prefetch.pause_malloc_graph():
            outputs = split.run(run_rank, on_error=exchange.abort)
    except BaseException:
        balancer.drop_samples()
        raise
    shares = history[-1]
    logging.info("MiniMax H3 multi-GPU: tokens per GPU %s, attention per GPU %s%%, shares adjusted %d times during this step",
                 [b - a for a, b in shares.tokens],
                 [round(100 * sum((c[1] - c[0]) * (c[3] - c[2]) for c in chunks) / (heads * total), 1) for chunks in shares.chunks], len(history) - 1)
    return torch.cat([out.to(h.device) for out in outputs], dim=0)


def _calc_cond_batch_wrapper(executor, model, conds, x_in, timestep, model_options):
    """Runs the conds one at a time on the main GPU path (instead of ComfyUI's cond-per-GPU split) and hands the per-GPU model copies to the block runner."""
    clones = model_options.get("multigpu_clones")
    pool = model_options.get("multigpu_thread_pool")
    if not clones or pool is None:
        return executor(model, conds, x_in, timestep, model_options)
    model_options = dict(model_options)
    model_options.pop("multigpu_clones")
    main_device = model.current_patcher.load_device if getattr(model, "current_patcher", None) is not None else x_in.device
    devices = [main_device] + sorted([d for d in clones.keys() if d != main_device], key=lambda d: (d.type, d.index or 0))
    transformer_options = dict(model_options.get("transformer_options", {}))
    transformer_options[KEY] = Split(devices, [None] + [clones[d].model.diffusion_model for d in devices[1:]], pool)
    model_options["transformer_options"] = transformer_options
    return executor(model, conds, x_in, timestep, model_options)


def _diffusion_model_wrapper(executor, x, timestep, context, transformer_options, *args, **kwargs):
    """Swaps in the multi-GPU block runner for the duration of one MiniMax H3 model call."""
    split = transformer_options.get(KEY)
    dm = executor.class_obj
    if split is None or "_run_blocks" in dm.__dict__:
        return executor(x, timestep, context, transformer_options, *args, **kwargs)
    dm._run_blocks = functools.partial(run_blocks, dm, Split(split.devices, [dm] + split.models[1:], split.pool))
    try:
        return executor(x, timestep, context, transformer_options, *args, **kwargs)
    finally:
        del dm._run_blocks


def split_model(patcher, max_gpus=0):
    """A clone of a MiniMax H3 model whose model calls are each split across up to 'max_gpus' GPUs (0: all)."""
    if not isinstance(patcher.get_model_object("diffusion_model"), h3.MiniMaxH3Model):
        raise ValueError("This multi-GPU mode only supports MiniMax H3 models.")
    patcher = split_patcher(patcher, max_gpus)
    for wrapper_type, wrapper in ((comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, _calc_cond_batch_wrapper),
                                  (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _diffusion_model_wrapper)):
        patcher.remove_wrappers_with_key(wrapper_type, KEY)
        patcher.add_wrapper_with_key(wrapper_type, KEY, wrapper)
    return patcher


# ---- text encoder ----

# Shorter prompts run on one GPU.
MIN_TEXT_TOKENS = 1024
# Queries per attention call. Each call only reads the keys its queries can see.
TEXT_QUERY_CHUNK = 1024
# The shares are corrected from measured times before these layers.
TEXT_REBALANCE_LAYERS = (3, 12, 26)
# Rough cost of a token's place in the sequence relative to that of the token itself: its queries read every key before it.
TEXT_POSITION_COST = 6e-5


def causal_ranges(tokens, speeds):
    """Contiguous token ranges that take GPUs of these relative speeds equally long, when a token's cost grows with the number of tokens before it."""
    def cost(t):
        return t + TEXT_POSITION_COST * t * t / 2
    total = cost(tokens)
    speed_sum = sum(speeds)
    ranges = []
    start = 0
    used = 0.0
    for i, speed in enumerate(speeds):
        used += speed / speed_sum
        stop = round((math.sqrt(1 + 2 * TEXT_POSITION_COST * total * used) - 1) / TEXT_POSITION_COST)
        stop = tokens if i == len(speeds) - 1 else min(max(stop, start + 1), tokens - (len(speeds) - 1 - i))
        ranges.append((start, stop))
        start = stop
    return ranges


def text_linear(linear, x):
    """``linear(x)`` for a 32-bit stream on the GPU's 16-bit matrix cores, several times faster than in 32 bits. Sums stay 32-bit (see run_text_layers),
    so only the factors are rounded, by far less than the encoder's INT8 weights already are. Rows are scaled by a power of two to a norm of at most 128, so
    results stay in 16-bit range for any weight row up to a norm of 500."""
    if linear.bias is not None:
        return linear(x)
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_(min=1e-20)
    scale = torch.exp2(torch.ceil(torch.log2(norm / 128.0)))
    return linear((x / scale).half()).to(x.dtype).mul_(scale)


def text_mlp(mlp, x):
    if mlp.merged_mlp:
        return mlp(x)
    return text_linear(mlp.down_proj, mlp.activation(text_linear(mlp.gate_proj, x)).mul_(text_linear(mlp.up_proj, x)))


def _causal_attention(q, k, v, start, heads):
    """Attention for queries of tokens 'start' and up over all keys before each. The keys after a query, which a causal mask hides, are left out where a
    whole chunk of queries cannot see them."""
    out = []
    for a in range(0, q.shape[2], TEXT_QUERY_CHUNK):
        b = min(a + TEXT_QUERY_CHUNK, q.shape[2])
        stop = start + b
        mask = torch.zeros((b - a, stop), dtype=q.dtype, device=q.device)
        mask[:, stop - (b - a):] = torch.full((b - a, b - a), torch.finfo(q.dtype).min / 4, dtype=q.dtype, device=q.device).triu_(1)
        out.append(comfy.ops.scaled_dot_product_attention(q[:, :, a:b], k[:, :, :stop], v[:, :, :stop], attn_mask=mask, dropout_p=0.0, is_causal=False, enable_gqa=q.shape[1] != k.shape[1]))
    return torch.cat(out, dim=2).transpose(1, 2).flatten(2)


def run_text_layers(split, llama, embeds, position_ids, visual_pos_masks, deepstack_embeds):
    """The layers of a causal language model (comfy.text_encoders.llama.Llama2_) on all GPUs at once. Returns the last layer's output."""
    total = embeds.shape[1]
    if position_ids is None:
        position_ids = torch.arange(total, device=embeds.device).unsqueeze(0)
    freqs = llama.compute_freqs_cis(position_ids, embeds.device)
    exchange = Exchange(split.devices)
    balancer = Balancer(split.count, ("layer",))
    first_ranges = causal_ranges(total, [1.0] * split.count)
    history = [first_ranges]
    visual = None if deepstack_embeds is None else visual_pos_masks[0].nonzero()[:, 0].cpu()

    def rebalance():
        balancer.collect()
        history.append(causal_ranges(total, balancer.speeds("layer")))
        return history[-1]

    def layer_cost(a, b):
        return (b - a) + TEXT_POSITION_COST * (b * b - a * a) / 2

    def run_rank(rank):
        device = split.devices[rank]
        layers = split.models[rank].layers
        compute = torch.cuda.current_stream(device)
        ranges = first_ranges
        start, stop = ranges[rank]
        x = embeds[:, start:stop].to(device, copy=True)
        local_freqs = tuple(f.to(device) for f in freqs)
        queue = comfy.model_prefetch.make_prefetch_queue(list(layers), device, {"prefetch_dynamic_vbars": True})
        for i, layer in enumerate(layers):
            comfy.model_prefetch.prefetch_queue_pop(queue, device, layer)
            if i in TEXT_REBALANCE_LAYERS:
                compute.synchronize()
                old, ranges = ranges, exchange.agree(rebalance)
                x = exchange.move_rows(rank, x[0], old, ranges).unsqueeze(0)
                start, stop = ranges[rank]
            cost = layer_cost(start, stop)
            attn = layer.self_attn
            with balancer.timed(rank, "layer", 0, compute):
                q, k, v = attn.project_qkv(layer.input_layernorm(x), tuple(f[..., start:stop, :] for f in local_freqs), text_linear)
                kv = torch.cat([k, v], dim=1)[0].transpose(0, 1).contiguous()
            # tokens only see the ones before them, so each GPU needs the keys and values of the GPUs before it
            ready = torch.cuda.Event()
            ready.record(compute)
            buffers = [[kv.new_empty((b - a,) + kv.shape[1:]) if source < rank else None] for source, (a, b) in enumerate(ranges)]
            buffers_ready = torch.cuda.Event()
            buffers_ready.record(compute)
            events = exchange.swap(rank, [[(kv if dest > rank else None, ready)] for dest in range(split.count)], buffers, buffers_ready)
            for source in range(rank):
                compute.wait_event(events[source][0])
            with balancer.timed(rank, "layer", cost, compute):
                kv_all = torch.cat([buffers[source][0] for source in range(rank)] + [kv], dim=0).transpose(0, 1).unsqueeze(0)
                k, v = kv_all.chunk(2, dim=1)
                x = x + text_linear(attn.o_proj, _causal_attention(q, k, v, start, attn.num_heads))
                del q, k, v, kv_all, buffers
                x = x + text_mlp(layer.mlp, layer.post_attention_layernorm(x))
            exchange.release(rank)
            del kv
            if deepstack_embeds is not None and i < len(deepstack_embeds):
                # per-layer picture features, added at the picture tokens (Qwen3-VL)
                lo, hi = torch.searchsorted(visual, torch.tensor([start, stop])).tolist()
                if lo < hi:
                    index = (visual[lo:hi] - start).to(device)
                    x[0, index] = x[0, index] + deepstack_embeds[i][lo:hi].to(x)
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)
        return x

    # text_linear needs 32-bit sums
    fp16_accumulation = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    try:
        outputs = split.run(run_rank, on_error=exchange.abort)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = fp16_accumulation
    logging.info("MiniMax H3 multi-GPU: text encoder ran %d tokens on %d GPUs, tokens per GPU %s", total, split.count, [b - a for a, b in history[-1]])
    return torch.cat([out.to(embeds.device) for out in outputs], dim=1)


@contextlib.contextmanager
def attribute(obj, name, value):
    """Sets an instance attribute for as long as this is active."""
    setattr(obj, name, value)
    try:
        yield
    finally:
        delattr(obj, name)
