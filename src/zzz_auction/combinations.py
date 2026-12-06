from __future__ import annotations

from collections import defaultdict
from itertools import accumulate, combinations_with_replacement
from random import Random

import numpy as np

from .catalog import CollectibleCatalog
from .models import Collectible, StatRow


class SmallGroup:
    """Catalogue completions for one- and two-item clues, including repeats."""

    def __init__(self, items: list[Collectible], row: StatRow, catalog: CollectibleCatalog):
        self.support: set[int] = set()
        self.completions = defaultdict(list)
        for combo in combinations_with_replacement(items, row.count):
            cells = sum(it.occupied_cells for it in combo)
            if row.total_cells is not None and cells != row.total_cells:
                continue
            total = sum(it.value for it in combo)
            if row.total_value is not None and abs(total - row.total_value) > row.total_value_tolerance:
                continue
            if row.avg_value is not None and abs(total / row.count - row.avg_value) > row.avg_value_tolerance:
                continue
            ids = tuple(sorted(it.item_id for it in combo))
            self.support.update(ids)
            # A,B can be drawn in either order. After observing A, only B is left.
            weights = [catalog.item_weight(it) for it in combo]
            mass = weights[0] if len(combo) == 1 else weights[0] * weights[1] * (1 + (ids[0] != ids[1]))
            self.completions[()].append((combo, mass))
            self.completions[ids].append(((), 1.0))
            if len(combo) == 2:
                self.completions[(combo[0].item_id,)].append(((combo[1],), weights[1]))
                if ids[0] != ids[1]:
                    self.completions[(combo[1].item_id,)].append(((combo[0],), weights[0]))


class FillPool:
    """Draw item identities conditional on a remaining cell and item budget."""

    def __init__(self, items: list[Collectible], catalog: CollectibleCatalog, capacity: int):
        weights = [catalog.item_weight(it) for it in items]
        if items and not any(weights):
            weights = [1.0] * len(items)
        total_weight = sum(weights)
        self.by_size = {}
        for size in sorted({it.occupied_cells for it in items}):
            members = [(it, w) for it, w in zip(items, weights) if it.occupied_cells == size and w > 0]
            if members:
                self.by_size[size] = ([it for it, _ in members], list(accumulate(w for _, w in members)))
        self.size_mass = {size: cdf[-1] / total_weight for size, (_, cdf) in self.by_size.items()}
        # P(total cells = c | drawing k independent items), built up to the requested k.
        empty = np.zeros(capacity + 1)
        empty[0] = 1
        self.mass = [empty]
        self.capped = {}
        for cap in range(1, max(self.by_size, default=0) + 1):
            eligible = [(it, w) for it, w in zip(items, weights) if it.occupied_cells <= cap and w > 0]
            if eligible:
                self.capped[cap] = ([it for it, _ in eligible], list(accumulate(w for _, w in eligible)))

    def draw(self, rng: Random, cells: int, count: int | None, exact_cells: bool = True) -> list[Collectible]:
        if not self.by_size or cells <= 0 or count == 0:
            return []
        drawn = []
        if count is not None:
            count = min(count, cells // min(self.by_size))
            while len(self.mass) <= count:
                prev = self.mass[-1]
                layer = np.zeros_like(prev)
                for size, weight in self.size_mass.items():
                    layer[size:] += weight * prev[:-size]
                self.mass.append(layer)
            totals = self.mass[count][:cells + 1]
            if not exact_cells or totals[cells] == 0:
                # With conflicting clues use the closest feasible count/cell
                # budget. The caller tracks and reports infeasible samples.
                while count and not totals.any():
                    count -= 1
                    totals = self.mass[count][:cells + 1]
                if exact_cells:
                    cells = int(np.flatnonzero(totals)[-1])
                else:
                    cells = rng.choices(range(len(totals)), weights=totals)[0]
            for remaining in range(count - 1, -1, -1):
                sizes = [size for size in self.by_size if size <= cells and self.mass[remaining][cells - size]]
                weights = [self.size_mass[size] * self.mass[remaining][cells - size] for size in sizes]
                size = rng.choices(sizes, weights=weights)[0]
                members, cumulative = self.by_size[size]
                drawn.append(rng.choices(members, cum_weights=cumulative)[0])
                cells -= size
            return drawn

        largest = max(self.by_size)
        while cells > 0:
            entry = self.capped.get(min(largest, cells))
            if entry is None:
                break
            members, cumulative = entry
            item = rng.choices(members, cum_weights=cumulative)[0]
            drawn.append(item)
            cells -= item.occupied_cells
        return drawn
