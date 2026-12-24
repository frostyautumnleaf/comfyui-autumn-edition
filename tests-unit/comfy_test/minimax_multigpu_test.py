"""The shares MiniMax H3's multi-GPU mode gives the GPUs cover all of the work exactly once, whatever the sizes and the GPU speeds."""
import random

import torch

from comfy.cli_args import args

args.cpu = True

import comfy.ops  # noqa: E402
from comfy.ldm.minimax.parallel import QUERY_BLOCK, Shares, causal_ranges, text_linear  # noqa: E402


def assert_contiguous(ranges, total):
    assert ranges[0][0] == 0 and ranges[-1][1] == total
    assert all(a < b for a, b in ranges)
    assert all(first[1] == second[0] for first, second in zip(ranges, ranges[1:]))


def test_shares_cover_every_head_and_query_once():
    rng = random.Random(0)
    for _ in range(500):
        tokens = rng.randint(800, 120000)
        gpus = rng.choice([2, 3, 4])
        first_query = rng.choice([0, rng.randint(0, tokens - 1)])
        shares = Shares(tokens, 56, first_query, [rng.uniform(0.2, 2) for _ in range(gpus)], [rng.uniform(0.2, 2) for _ in range(gpus)])
        assert_contiguous(shares.tokens, tokens)
        assert shares.first_query <= first_query
        spans = {head: [] for head in range(56)}
        for chunks in shares.chunks:
            for first, stop, start, end in chunks:
                assert start % QUERY_BLOCK == 0 and (end % QUERY_BLOCK == 0 or end == tokens)
                for head in range(first, stop):
                    spans[head].append((start, end))
        for head_spans in spans.values():
            head_spans.sort()
            assert head_spans[0][0] == shares.first_query and head_spans[-1][1] == tokens
            assert all(first[1] == second[0] for first, second in zip(head_spans, head_spans[1:]))


def test_result_rows_give_each_token_every_head():
    shares = Shares(10007, 8, 5000, [1, 1, 0.5], [1, 0.7, 0.4])
    for owner, (start, stop) in enumerate(shares.tokens):
        wanted = max(0, stop - max(start, shares.first_query))
        got = 0
        for chunks in shares.chunks:
            for chunk in chunks:
                rows = shares.result_rows(owner, chunk)
                got += 0 if rows is None else (rows[1] - rows[0]) * (chunk[1] - chunk[0])
        assert got == wanted * 8


def test_causal_ranges_are_contiguous():
    rng = random.Random(0)
    for _ in range(500):
        tokens = rng.randint(1024, 40000)
        assert_contiguous(causal_ranges(tokens, [rng.uniform(0.2, 2) for _ in range(rng.choice([2, 3, 4]))]), tokens)


def test_text_linear_matches_32_bit_for_any_row_size():
    torch.manual_seed(0)
    linear = comfy.ops.manual_cast.Linear(256, 64, bias=False)
    torch.nn.init.normal_(linear.weight, std=0.02)
    # beyond 16-bit range, below it, and an empty row
    x = torch.randn(1, 5, 256) * torch.tensor([1.0, 1e6, 1e-9, 300.0, 0.0]).view(1, 5, 1)
    wanted = linear(x)
    got = text_linear(linear, x)
    assert got.dtype == torch.float32
    assert ((got - wanted).norm(dim=-1) <= 2e-3 * wanted.norm(dim=-1)).all()
