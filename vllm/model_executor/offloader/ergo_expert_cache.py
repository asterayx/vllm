# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager Ergo expert paging after routing, using a shared GPU LRU cache."""

from collections import OrderedDict

import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.prefetch import PrefetchOffloader, StaticBufferPool

logger = init_logger(__name__)


class ExpertSlots:
    """Plan replacements while protecting every expert needed by this invocation."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Expert cache capacity must be positive")
        self.capacity = capacity
        self.entries: OrderedDict[tuple[int, int], int] = OrderedDict()

    def acquire(self, layer: int, experts: list[int]):
        keys = list(dict.fromkeys((layer, expert) for expert in experts))
        if len(keys) > self.capacity:
            raise ValueError("Requested experts exceed GPU cache capacity")
        protected = set(keys)
        result = []
        for key in keys:
            miss = key not in self.entries
            if miss:
                if len(self.entries) < self.capacity:
                    slot = min(set(range(self.capacity)) - set(self.entries.values()))
                else:
                    victim = next(k for k in self.entries if k not in protected)
                    slot = self.entries.pop(victim)
                self.entries[key] = slot
            self.entries.move_to_end(key)
            result.append((key[1], self.entries[key], miss))
        return result


class ErgoExpertCacheOffloader(PrefetchOffloader):
    """Keep one local-expert-sized buffer; page only routed cache misses.

    Initial CPU loading and quantization refresh reuse PrefetchOffloader. Unlike
    layer prefetch, rows retain their identity across layers and decoding steps.
    Routing is synchronized to CPU in this eager implementation. Both cache
    replacement and expert-map updates are ordered on the compute stream.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.prefetch_step != 1:
            raise ValueError("ergo_expert_cache requires offload_prefetch_step=1")
        self.expert_layers = []
        self.ownership = []
        self.host_maps = []
        self.host_map_views = []
        self.map_copy_events = []
        self.calls = self.hits = self.misses = self.copied_bytes = 0

    def _hook_module_forward(self, index, module):
        from vllm.models.ergo.nvidia.moe import ErgoMoE

        if not isinstance(module.feed_forward, ErgoMoE):
            raise ValueError("ergo_expert_cache supports Ergo MoE layers only")
        runner = module.feed_forward.experts
        if runner.routed_experts.quant_method.is_monolithic:
            raise ValueError("Expert cache requires modular MoE routing")
        self.expert_layers.append(runner.routed_experts)
        select = runner.router.select_experts

        def select_and_page(*args, **kwargs):
            weights, ids = select(*args, **kwargs)
            self.page(index, ids)
            return weights, ids

        runner.router.select_experts = select_and_page

    def post_init(self):
        if not self.module_offloaders:
            raise ValueError("Expert cache selected no MoE layers")
        infos = []
        expected = None
        for offloader, layer in zip(self.module_offloaders, self.expert_layers):
            offloader.sync_cpu_storage()
            current = offloader.get_param_infos()
            keys = {info.key for info in current}
            if expected is not None and keys != expected:
                raise ValueError("Expert cache requires identical per-layer layouts")
            expected = keys
            count = layer.local_num_experts
            if any(not info.shape or info.shape[0] != count for info in current):
                raise ValueError("Expert cache requires expert-major parameters")
            infos.extend(current)
            original = layer.expert_map
            if original is None:
                original = torch.arange(
                    count, device=offloader.device, dtype=torch.int32
                )
            self.ownership.append(original.cpu().tolist())
            # Do not mutate ExpertMapManager's fixed EP ownership/routing metadata.
            layer.register_buffer("_expert_map", original.clone(), persistent=False)
            host_map = torch.empty(
                original.shape, dtype=original.dtype, pin_memory=True
            )
            self.host_maps.append(host_map)
            self.host_map_views.append(host_map.numpy())
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(offloader.device))
            self.map_copy_events.append(event)
        self.slots = ExpertSlots(self.expert_layers[0].local_num_experts)
        self.buffer_pool = StaticBufferPool(infos, 1, self.module_offloaders[0].device)
        for offloader in self.module_offloaders:
            offloader.assign_buffer_slot(self.buffer_pool, 0)
            offloader.post_init()
            self.total_offloaded_bytes += offloader.offloaded_bytes
        logger.info("[ErgoExpertCache] Initialized: %s", self.memory_report())

    def page(self, index: int, topk_ids: torch.Tensor):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Expert cache requires eager execution")
        # Read the exact router decisions, including its bias and tie handling.
        global_ids = set(topk_ids.flatten().tolist())
        ownership = self.ownership[index]
        local_ids = sorted(
            {ownership[g] for g in global_ids if g >= 0 and ownership[g] >= 0}
        )
        placements = self.slots.acquire(index, local_ids)
        offloader = self.module_offloaders[index]
        # Same stream ordering protects in-flight readers before replacing slots.
        for expert, slot, miss in placements:
            if miss:
                self.misses += 1
                for param in offloader._param_offloaders.values():
                    source = param._cpu_storage[expert]
                    param._gpu_buffer[slot].copy_(source, non_blocking=True)
                    self.copied_bytes += source.numel() * source.element_size()
            else:
                self.hits += 1
        # Protect the pinned source before reuse, even if the caller changes streams.
        self.map_copy_events[index].synchronize()
        mapping = self.host_map_views[index]
        mapping.fill(-1)
        local_slots = {expert: slot for expert, slot, _ in placements}
        for global_id in global_ids:
            if global_id >= 0 and ownership[global_id] in local_slots:
                mapping[global_id] = local_slots[ownership[global_id]]
        target = self.expert_layers[index].expert_map
        target.copy_(self.host_maps[index], non_blocking=True)
        self.map_copy_events[index].record(torch.cuda.current_stream(target.device))
        self.calls += 1
        if self.calls % 512 == 0:
            logger.info("[ErgoExpertCache] Stats: %s", self.cache_stats())

    def memory_report(self):
        report = super().memory_report()
        report["full_layer_payload_bytes_per_sweep"] = report.pop(
            "h2d_payload_bytes_per_sweep"
        )
        report["policy"] = "routed_expert_lru"
        return report

    def cache_stats(self):
        return dict(
            calls=self.calls,
            hits=self.hits,
            misses=self.misses,
            copied_bytes=self.copied_bytes,
            capacity=self.slots.capacity,
        )

    def sync_prev_onload(self):
        pass

    def join_after_forward(self):
        pass
