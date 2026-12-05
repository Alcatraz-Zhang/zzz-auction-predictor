from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np

from .catalog import CollectibleCatalog
from .models import (
    AggregateClues,
    BoardItem,
    Collectible,
    HistogramBin,
    ItemEstimate,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
)

BOARD_ROWS = 10
BOARD_COLS = 12
BOARD_CELLS = BOARD_ROWS * BOARD_COLS


def _feasible_shapes_for_dashed(
    r: int,
    c: int,
    solid_mask: np.ndarray,
    all_shapes: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Return all (h, w) shapes that can cover (r, c) without overlapping solid_mask."""
    feasible: List[Tuple[int, int]] = []
    for h, w in all_shapes:
        ok = False
        r_start = max(0, r - h + 1)
        r_end = min(r, BOARD_ROWS - h)
        c_start = max(0, c - w + 1)
        c_end = min(c, BOARD_COLS - w)
        for rr in range(r_start, r_end + 1):
            for cc in range(c_start, c_end + 1):
                if not solid_mask[rr : rr + h, cc : cc + w].any():
                    ok = True
                    break
            if ok:
                break
        if ok:
            feasible.append((h, w))
    return feasible or [(1, 1)]


@dataclass
class _ItemPool:
    items: List[Collectible]
    cells: np.ndarray
    probs: np.ndarray
    mean_cells: float


def _clued_total(
    values: np.ndarray,
    prior_values: np.ndarray,
    quality_totals: Dict[int, float],
    category_totals: Dict[int, float],
    all_qualities_known: bool,
    all_categories_known: bool,
) -> float:
    """Estimate the union of overlapping subtotals. Values exclude exact revealed items."""
    if all_qualities_known:
        return sum(quality_totals.values())
    if all_categories_known:
        return sum(category_totals.values())

    # Reserve exact quality totals. Use each sampled row's category shares to
    # estimate how much of a category clue is already included in that reserve.
    remaining = values.copy()
    reserved_by_category = np.zeros(values.shape[1])
    total = sum(quality_totals.values())
    for quality, target in quality_totals.items():
        row = values[quality]
        if not row.any():
            # A positive OCR subtotal can belong to a group missed in this draw.
            row = prior_values[quality]
        if row.any():
            reserved_by_category += row * (target / row.sum())
        remaining[quality] = 0
    for category, target in category_totals.items():
        total += max(0.0, target - reserved_by_category[category])
        remaining[:, category] = 0
    return total + float(remaining.sum())


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)

    def _pool(self, items: List[Collectible]) -> _ItemPool:
        cells = np.array([it.occupied_cells for it in items], dtype=np.int32)
        weights = np.array([self.catalog.item_weight(it) for it in items], dtype=np.float64)
        if items:
            total_weight = weights.sum()
            weights = weights / total_weight if total_weight > 0 else np.full(len(items), 1 / len(items))
        return _ItemPool(items, cells, weights, float(cells.mean()) if items else 0.0)

    def _estimate_box_cell_bounds(
        self, board_items: List[BoardItem], clues: AggregateClues
    ) -> Tuple[int, int]:
        """Estimate [min_total_cells, max_total_cells] using tight-packing rule."""
        # User rule: 12x10 grid, tightly packed top-to-bottom, left-to-right,
        # tail leaves at most ~2 rows empty => typically 96..120 cells.
        min_cells = 96
        max_cells = BOARD_CELLS

        # From furthest revealed item position
        if board_items:
            max_r = max(it.r1 for it in board_items)
            max_c_at_max_r = max(it.c1 for it in board_items if it.r1 == max_r)
            # Tightly packed row-major: everything before (max_r, max_c_at_max_r) is filled
            # Be slightly conservative (-6) in case a tall item sticks down into max_r
            packed_floor = max_r * BOARD_COLS + (max_c_at_max_r + 1) - 6
            min_cells = max(min_cells, min(BOARD_CELLS, packed_floor))

            revealed_solid = sum(it.cells for it in board_items if it.has_outline)
            revealed_dashed = sum(1 for it in board_items if not it.has_outline)
            min_cells = max(min_cells, min(BOARD_CELLS, revealed_solid + revealed_dashed))

        # From sum of known quality/category total_cells clues
        q_cell_sum = sum(
            s.total_cells for s in clues.by_quality.values() if s.total_cells is not None
        )
        c_cell_sum = sum(
            s.total_cells for s in clues.by_category.values() if s.total_cells is not None
        )
        min_cells = max(min_cells, min(BOARD_CELLS, q_cell_sum), min(BOARD_CELLS, c_cell_sum))
        return min_cells, max_cells

    def _sample_to_fill_cells(
        self,
        target_cells: int,
        target_count: Optional[int],
        pool: _ItemPool,
        max_count: Optional[int],
        spare_cells: Optional[int],
    ) -> Iterator[Collectible]:
        """Draw items within the cell and match-wide count budgets."""
        if not pool.items:
            return
        remaining = target_cells
        limit = target_cells if target_count is None else target_count
        if max_count is not None:
            limit = min(limit, max_count)
        for k in range(limit):
            # Leave at least one cell for every item still required elsewhere.
            largest_fit = remaining if spare_cells is None else min(remaining, 1 + spare_cells)
            fit = pool.cells <= largest_fit
            if not fit.any():
                break
            if target_count is None:
                weights = pool.probs * fit
            else:
                slots = limit - k
                feasible = fit & (pool.cells <= remaining - (slots - 1))
                if feasible.any():
                    fit = feasible
                if slots == 1 and remaining <= largest_fit and (pool.cells == remaining).any():
                    fit = pool.cells == remaining
                distance = np.abs(pool.cells - remaining / slots)
                penalty = (distance + 0.5) ** 2 if slots == 1 else distance + 1.0
                weights = pool.probs * fit / penalty
            weight_sum = weights.sum()
            if weight_sum <= 0:
                weights = fit.astype(np.float64)
                weight_sum = weights.sum()
            idx = int(self.rng.choice(len(pool.items), p=weights / weight_sum))
            item = pool.items[idx]
            remaining -= item.occupied_cells
            if spare_cells is not None:
                spare_cells -= item.occupied_cells - 1
            yield item

    def predict(self, state: MatchState, n_sim: int = 2000) -> PredictionResult:
        notes: List[str] = []
        clues = state.clues
        board_items = state.board_items

        # 1. Build solid occupancy mask
        solid_mask = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                solid_mask[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True

        all_shapes = self.catalog.all_shapes

        # 2. Resolve candidates for each revealed board item
        item_candidates: List[List[Collectible]] = []
        item_probs: List[np.ndarray] = []
        item_estimates: List[ItemEstimate] = []

        known_min_sum = 0
        known_max_sum = 0
        known_mean_sum = 0.0

        # Determine excluded qualities (highest_quality cap, zero-count/zero-cell/zero-value clues,
        # OR already-exhausted qualities where revealed items already meet the total count/cells!)
        excluded_quals_for_grey_and_unk = set(clues.exhausted_qualities)
        excluded_cats_for_unk = set(clues.exhausted_categories)
        if clues.highest_quality is not None:
            for q in range(clues.highest_quality + 1, 6):
                excluded_quals_for_grey_and_unk.add(q)

        revealed_q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
        revealed_q_cells: Dict[int, int] = {q: 0 for q in range(1, 6)}
        for bi in board_items:
            if bi.quality is not None:
                revealed_q_cnt[bi.quality] += 1
                revealed_q_cells[bi.quality] += bi.cells if bi.has_outline else 1

        for q, st in clues.by_quality.items():
            if st.count == 0 or st.total_cells == 0 or st.total_value == 0:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.count is not None and revealed_q_cnt[q] >= st.count:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.total_cells is not None and revealed_q_cells[q] >= st.total_cells:
                excluded_quals_for_grey_and_unk.add(q)

        if excluded_quals_for_grey_and_unk:
            ex_labels = "/".join(QUALITY_LABELS[q] for q in sorted(excluded_quals_for_grey_and_unk))
            notes.append(f"已对灰色未知品质物品及未显露区域剪枝排除: {ex_labels}级")

        for bi in board_items:
            if bi.exact_item_id is not None and bi.exact_item_id in self.catalog.by_id:
                cands = [self.catalog.by_id[bi.exact_item_id]]
            elif bi.has_outline:
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    shape=(bi.rows, bi.cols),
                )
                # Fallback if OCR/icon misread caused empty intersection
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, shape=(bi.rows, bi.cols)
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(shape=(bi.rows, bi.cols))
            else:
                feasible = _feasible_shapes_for_dashed(bi.r0, bi.c0, solid_mask, all_shapes)
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    allowed_shapes=feasible,
                )
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, category_id=bi.category_id
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(quality=bi.quality)

            if not cands:
                cands = list(self.catalog.items)

            # Prune excluded qualities on grey (unknown-quality) items
            if bi.quality is None and excluded_quals_for_grey_and_unk:
                filtered = [c for c in cands if c.quality not in excluded_quals_for_grey_and_unk]
                if filtered:
                    cands = filtered
            elif clues.highest_quality is not None:
                filtered = [c for c in cands if c.quality <= clues.highest_quality]
                if filtered:
                    cands = filtered

            probs = self._pool(cands).probs
            vals = np.array([it.value for it in cands])
            item_candidates.append(cands)
            item_probs.append(probs)

            c_min = int(vals.min())
            c_max = int(vals.max())
            c_mean = float(np.dot(vals, probs))
            known_min_sum += c_min
            known_max_sum += c_max
            known_mean_sum += c_mean

            item_estimates.append(
                ItemEstimate(
                    r0=bi.r0,
                    c0=bi.c0,
                    r1=bi.r1,
                    c1=bi.c1,
                    has_outline=bi.has_outline,
                    quality=bi.quality,
                    category_id=bi.category_id,
                    candidate_count=len(cands),
                    min_value=c_min,
                    max_value=c_max,
                    mean_value=round(c_mean, 1),
                    sample_names=[c.name for c in sorted(cands, key=lambda x: -x.value)[:3]],
                )
            )

        # Cross-check with in-game reference min
        if clues.ref_min is not None:
            diff = clues.ref_min - known_min_sum
            if abs(diff) > 10000:
                if diff > 0:
                    notes.append(
                        f"游戏参考下限({clues.ref_min:,})高于当前解析下限({known_min_sum:,})，可能存在完整物品或高价单格未完全精确识别，已自动计入下限校准。"
                    )
                else:
                    notes.append(
                        f"解析下限({known_min_sum:,})略高于参考下限({clues.ref_min:,})，请检查盘面识别缩略图。"
                    )

        # 3. Prepare pools for constrained unknown simulation
        min_box_cells, max_box_cells = self._estimate_box_cell_bounds(board_items, clues)

        constrained_quals = {
            q
            for q, st in clues.by_quality.items()
            if st.total_cells is not None or st.count is not None
        }
        constrained_cats = {
            cid
            for cid, st in clues.by_category.items()
            if st.total_cells is not None or st.count is not None
        }

        excluded_cats_for_unk.update(
            cid for cid, st in clues.by_category.items()
            if st.count == 0 or st.total_cells == 0 or st.total_value == 0
        )
        eligible = [
            it for it in self.catalog.items
            if it.quality not in excluded_quals_for_grey_and_unk
            and it.category_id not in excluded_cats_for_unk
        ]
        quality_pools = {
            q: self._pool([it for it in eligible if it.quality == q])
            for q in constrained_quals
        }
        after_quality = [it for it in eligible if it.quality not in constrained_quals]
        category_pools = {
            cid: self._pool([it for it in after_quality if it.category_id == cid])
            for cid in constrained_cats
        }
        free = self._pool([it for it in after_quality if it.category_id not in constrained_cats])

        # Remove deterministic revealed values from both sets of clues before
        # estimating the overlap. Their quality/category attribution is exact.
        fixed_values = np.zeros((6, 7))
        for candidates in item_candidates:
            if len(candidates) == 1:
                item = candidates[0]
                fixed_values[item.quality, item.category_id] += item.value
        fixed_total = fixed_values.sum()
        quality_totals = {
            q: max(0.0, row.total_value - fixed_values[q].sum())
            for q, row in clues.by_quality.items() if row.total_value is not None
        }
        category_totals = {
            cid: max(0.0, row.total_value - fixed_values[:, cid].sum())
            for cid, row in clues.by_category.items() if row.total_value is not None
        }
        possible_items = {it.item_id: it for it in eligible}
        for candidates in item_candidates:
            if len(candidates) > 1:
                possible_items.update((it.item_id, it) for it in candidates)
        all_qualities_known = bool(quality_totals) and all(
            it.quality in quality_totals for it in possible_items.values()
        )
        all_categories_known = bool(category_totals) and all(
            it.category_id in category_totals for it in possible_items.values()
        )
        prior_values = np.zeros_like(fixed_values)
        if quality_totals and category_totals:
            for it in possible_items.values():
                prior_values[it.quality, it.category_id] += it.value * self.catalog.item_weight(it)

        # 4. Run Monte Carlo simulations
        sim_totals = np.zeros(n_sim, dtype=np.float64)
        sim_knowns = np.zeros(n_sim, dtype=np.float64)
        sim_unknowns = np.zeros(n_sim, dtype=np.float64)
        sim_weights = np.ones(n_sim, dtype=np.float64)
        sim_box_cells = np.zeros(n_sim, dtype=np.float64)
        sim_unk_cells = np.zeros(n_sim, dtype=np.float64)

        for s in range(n_sim):
            # Sample target total occupied cells in [min_box_cells, max_box_cells]
            if min_box_cells < max_box_cells:
                mode_c = min(max_box_cells, max(min_box_cells, 110))
                target_box = int(round(self.rng.triangular(min_box_cells, mode_c, max_box_cells)))
            else:
                target_box = max_box_cells
            # Each sampled item contributes to both partitions and consumes
            # the same box-wide item/cell budget, regardless of its source.
            group_values = np.zeros((6, 7))
            q_cnt = [0] * 6
            q_cel = [0] * 6
            c_cnt = [0] * 7
            c_cel = [0] * 7
            size_vals: Dict[int, List[float]] = {}
            used_count = 0
            used_cells = 0
            sampled_value = 0

            def record(item: Collectible) -> None:
                nonlocal used_count, used_cells, sampled_value
                q, cid, cells = item.quality, item.category_id, item.occupied_cells
                group_values[q, cid] += item.value
                q_cnt[q] += 1
                q_cel[q] += cells
                c_cnt[cid] += 1
                c_cel[cid] += cells
                size_vals.setdefault(cells, []).append(item.value)
                used_count += 1
                used_cells += cells
                sampled_value += item.value

            for candidates, probs in zip(item_candidates, item_probs):
                idx = int(self.rng.choice(len(candidates), p=probs))
                record(candidates[idx])
            revealed_value, revealed_size = sampled_value, used_cells
            k_val = max(revealed_value, clues.ref_min or 0)
            if clues.total_items is not None:
                minimum_cells = used_cells + max(0, clues.total_items - used_count)
                target_box = max(target_box, min(BOARD_CELLS, minimum_cells))

            def fill(pool: _ItemPool, cells: int, count: Optional[int]) -> None:
                slots = None if clues.total_items is None else max(0, clues.total_items - used_count)
                budget = min(cells, target_box - used_cells)
                spare_cells = None if slots is None else max(0, target_box - used_cells - slots)
                for item in self._sample_to_fill_cells(budget, count, pool, slots, spare_cells):
                    record(item)

            # Satisfy grouped clues first. Category deficits already reflect
            # the items drawn to satisfy quality clues.
            for groups, pools, stats, counts, occupied in (
                (constrained_quals, quality_pools, clues.by_quality, q_cnt, q_cel),
                (constrained_cats, category_pools, clues.by_category, c_cnt, c_cel),
            ):
                for key in groups:
                    row, pool = stats[key], pools[key]
                    count = None if row.count is None else max(0, row.count - counts[key])
                    if row.total_cells is not None:
                        cells = row.total_cells - occupied[key]
                    else:
                        cells = round(count * pool.mean_cells)
                    fill(pool, cells, count)

            remaining_count = None if clues.total_items is None else max(0, clues.total_items - used_count)
            fill(free, target_box - used_cells, remaining_count)
            sim_box_cells[s] = used_cells
            sim_unk_cells[s] = used_cells - revealed_size

            total_v = k_val + sampled_value - revealed_value
            if quality_totals or category_totals:
                total_v = fixed_total + _clued_total(
                    group_values - fixed_values, prior_values, quality_totals, category_totals,
                    all_qualities_known, all_categories_known,
                )

            # Importance weighting for average-value clues
            log_w = 0.0
            for q, st in clues.by_quality.items():
                if st.avg_value is not None and q_cnt[q] > 0:
                    sim_avg = group_values[q].sum() / q_cnt[q]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for cid, st in clues.by_category.items():
                if st.avg_value is not None and c_cnt[cid] > 0:
                    sim_avg = group_values[:, cid].sum() / c_cnt[cid]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for sz, st in clues.by_cell_size.items():
                if st.avg_value is not None and sz in size_vals and size_vals[sz]:
                    sim_avg = float(np.mean(size_vals[sz]))
                    sigma = max(3000.0, 0.30 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2

            sim_totals[s] = max(float(clues.ref_min or 0), total_v)
            sim_knowns[s] = min(k_val, sim_totals[s])
            sim_unknowns[s] = max(0.0, sim_totals[s] - k_val)
            sim_weights[s] = math.exp(max(-30.0, log_w))

        # Normalize importance weights
        w_sum = sim_weights.sum()
        if w_sum <= 0:
            sim_weights = np.ones(n_sim) / n_sim
        else:
            sim_weights /= w_sum
        ess = float(1.0 / np.sum(sim_weights ** 2))

        # Weighted quantiles
        order = np.argsort(sim_totals)
        sorted_v = sim_totals[order]
        sorted_w = sim_weights[order]
        cdf = np.cumsum(sorted_w)

        def wq(q_prob: float) -> float:
            idx = int(np.searchsorted(cdf, q_prob))
            idx = min(max(0, idx), n_sim - 1)
            return float(sorted_v[idx])

        expected_total = float(np.dot(sim_totals, sim_weights))
        known_expected = float(np.dot(sim_knowns, sim_weights))
        unknown_expected = float(np.dot(sim_unknowns, sim_weights))
        p10, p25, p50, p75, p90 = wq(0.10), wq(0.25), wq(0.50), wq(0.75), wq(0.90)

        # Build 16-bin histogram between p02 and p98
        h_low, h_high = wq(0.02), wq(0.98)
        if h_high <= h_low:
            h_high = h_low + 100000.0
        edges = np.linspace(h_low, h_high, 17)
        hist_counts, _ = np.histogram(sim_totals, bins=edges, weights=sim_weights)
        histogram = [
            HistogramBin(low=int(edges[i]), high=int(edges[i + 1]), prob=round(float(hist_counts[i]), 4))
            for i in range(len(hist_counts))
        ]

        # Recommended bids (rounded to 50,000 steps like in-game)
        def round_50k(x: float) -> int:
            return max(0, int(round(x / 50000.0) * 50000))

        revealed_cells = sum(bi.cells for bi in board_items if bi.has_outline) + sum(
            1 for bi in board_items if not bi.has_outline
        )

        return PredictionResult(
            expected_total=round(expected_total, 0),
            median_total=round(p50, 0),
            p10=round(p10, 0),
            p25=round(p25, 0),
            p75=round(p75, 0),
            p90=round(p90, 0),
            known_expected=round(known_expected, 0),
            known_min=known_min_sum,
            known_max=known_max_sum,
            unknown_expected=round(unknown_expected, 0),
            estimated_total_cells=round(float(np.dot(sim_box_cells, sim_weights)), 1),
            revealed_cells=revealed_cells,
            unknown_cells=round(float(np.dot(sim_unk_cells, sim_weights)), 1),
            recommended_bid_safe=round_50k(p25 * 0.92),
            recommended_bid_fair=round_50k(p50 * 0.88),
            simulations=n_sim,
            effective_sample_size=round(ess, 1),
            item_estimates=item_estimates,
            histogram=histogram,
            notes=notes,
        )
