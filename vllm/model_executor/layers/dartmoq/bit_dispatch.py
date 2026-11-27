"""Small-batch device-side routing into rank-local DartMoQ expert pools."""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _dispatch_pool(
    ids, weights, members, gate_info, down_info, tokens, packed_weights, slots,
    valid, n_routes, TOP_K: tl.constexpr, CAPACITY: tl.constexpr,
    MEMBERS: tl.constexpr, ROW_BLOCK: tl.constexpr, MEMBER_BLOCK: tl.constexpr,
):
    row = tl.arange(0, ROW_BLOCK)
    expert = tl.load(ids + row, mask=row < n_routes, other=0).to(tl.int32)
    member = tl.load(members + expert)
    member = tl.where((row < n_routes) & (member >= 0), member, MEMBER_BLOCK)
    counts = tl.histogram(member, MEMBER_BLOCK)
    starts = tl.cumsum(counts, axis=0) - counts
    lane = tl.arange(0, MEMBER_BLOCK)
    tl.store(gate_info + 4 * lane, starts, mask=lane < MEMBERS)
    tl.store(down_info + 4 * lane, starts, mask=lane < MEMBERS)
    tl.store(gate_info + 4 * lane + 1, counts, mask=lane < MEMBERS)
    tl.store(down_info + 4 * lane + 1, counts, mask=lane < MEMBERS)

    key = tl.sort(member * ROW_BLOCK + row, 0)
    source = key % ROW_BLOCK
    slot = key // ROW_BLOCK
    live = slot < MEMBERS
    weight = tl.load(weights + source, mask=live, other=0)
    tl.store(tokens + row, tl.where(live, source // TOP_K, 0), mask=row < CAPACITY)
    tl.store(packed_weights + row, weight, mask=row < CAPACITY)
    tl.store(slots + row, tl.where(live, slot, 0), mask=row < CAPACITY)
    tl.store(valid + row, live, mask=row < CAPACITY)


def dispatch_pool(ids, weights, lut, pool, mask):
    _dispatch_pool[(1,)](
        ids, weights, lut, pool.expert_info_gu, pool.expert_info_dn,
        pool.tokens_buf, pool.weights_buf, pool.slot_local_buf, mask, ids.numel(),
        ids.shape[1], pool.capacity, pool.num_members,
        max(2, triton.next_power_of_2(pool.capacity)),
        max(2, triton.next_power_of_2(pool.num_members)),
    )


def pools_by_width(expert_offsets):
    """Group equal-width slices without rebasing packed rows or QR group offsets."""
    plan = []
    for key, offsets in expert_offsets.items():
        buckets = {}
        for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if end > start:
                buckets.setdefault(end - start, []).append((expert, start, end))
        plan.extend((key, members) for members in buckets.values())
    return plan


class BitDispatch:
    def __init__(self, block, plan, capacity, device, dtype):
        from quantization.wxa16.bit_partitioned_moe import _StaticPoolState

        self.capacity = capacity
        self.pools = []
        self.mask = torch.empty(capacity, dtype=torch.bool, device=device)
        contexts = block._get_bit_context(device)
        for key, members in plan:
            pool = _StaticPoolState(
                key, members, contexts[key], capacity, dtype,
                cfg_getter=block._static_cfg_getter(int(key)),
                max_rows_per_expert=capacity // block.top_k,
                min_groups=1,
            )
            lut = [-1] * block.num_experts
            for slot, (expert, _, _) in enumerate(members):
                lut[expert] = slot
            mapping = torch.tensor(lut, dtype=torch.int32, device=device)
            self.pools.append((mapping, pool))

    @classmethod
    def build(cls, block, max_seqs, device, dtype, layer_idx):
        max_tokens = min(max_seqs, 64 // block.top_k)
        plan = pools_by_width(block._expert_offsets_cpu)
        if not max_tokens or not plan:
            logger.info(
                "DartMoQ layer %d: host dispatch (top_k=%d, local subpools=%d)",
                layer_idx, block.top_k, len(plan),
            )
            return None
        summary = [(key, group[0][2] - group[0][1], len(group)) for key, group in plan]
        if layer_idx == 0:
            logger.info("DartMoQ layer 0 local subpools (bits, width, experts): %s",
                        summary)
        logger.info_once(
            "DartMoQ device bit dispatch enabled for up to %d tokens per step",
            max_tokens,
        )
        return cls(block, plan, max_tokens * block.top_k, device, dtype)

    def forward(self, block, hidden):
        _, weights, ids = block.gate(hidden)
        output = torch.zeros_like(hidden)
        for lut, pool in self.pools:
            dispatch_pool(ids, weights, lut, pool, self.mask)
            block._static_pool_compute(
                pool, hidden, pool.tokens_buf[:self.capacity],
                pool.weights_buf[:self.capacity], self.mask, output,
            )
        return output
