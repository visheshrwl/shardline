"""Layer placement across workers."""

from __future__ import annotations


class KnapsackPartitioner:
    """Partition contiguous layer ranges across workers."""

    @staticmethod
    def partition(layer_sizes: list[int], worker_vram: dict[str, int]) -> dict[str, list[int]]:
        if not worker_vram:
            raise ValueError("at least one worker is required")
        if any(size < 0 for size in layer_sizes):
            raise ValueError("layer sizes must be non-negative")
        if any(vram < 0 for vram in worker_vram.values()):
            raise ValueError("worker VRAM values must be non-negative")

        workers = list(worker_vram)
        assignment: dict[str, list[int]] = {worker: [] for worker in workers}
        if not layer_sizes:
            return assignment

        largest_layer = max(layer_sizes)
        largest_vram = max(worker_vram.values())
        if largest_vram < largest_layer:
            raise ValueError(
                f"Layer {layer_sizes.index(largest_layer)} (size {largest_layer}) "
                "does not fit in any worker"
            )
        if sum(layer_sizes) > sum(worker_vram.values()):
            raise ValueError("total layer size exceeds total worker VRAM")

        layer_count = len(layer_sizes)
        worker_count = len(workers)
        prefix = [0]
        for size in layer_sizes:
            prefix.append(prefix[-1] + size)

        # dp[i][j] is the best normalized bottleneck for workers 0..i-1
        # covering layers 0..j-1. Back-pointers preserve the chosen cuts.
        infinity = float("inf")
        dp = [[infinity] * (layer_count + 1) for _ in range(worker_count + 1)]
        previous = [[0] * (layer_count + 1) for _ in range(worker_count + 1)]
        dp[0][0] = 0.0

        for worker_index in range(1, worker_count + 1):
            worker = workers[worker_index - 1]
            capacity = worker_vram[worker]
            for layer_end in range(layer_count + 1):
                for layer_begin in range(layer_end + 1):
                    if dp[worker_index - 1][layer_begin] == infinity:
                        continue
                    load = prefix[layer_end] - prefix[layer_begin]
                    if load > capacity:
                        continue
                    utilization = load / capacity if capacity else 0.0
                    candidate = max(dp[worker_index - 1][layer_begin], utilization)
                    if candidate < dp[worker_index][layer_end]:
                        dp[worker_index][layer_end] = candidate
                        previous[worker_index][layer_end] = layer_begin

        if dp[worker_count][layer_count] == infinity:
            raise ValueError(
                "layer sizes cannot be split into contiguous ranges within worker VRAM"
            )

        layer_end = layer_count
        for worker_index in range(worker_count, 0, -1):
            layer_begin = previous[worker_index][layer_end]
            assignment[workers[worker_index - 1]] = list(range(layer_begin, layer_end))
            layer_end = layer_begin

        return assignment
