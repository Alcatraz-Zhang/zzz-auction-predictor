from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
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
    CATEGORY_NAMES,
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


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)

    def _build_pool_arrays(
        self, items: List[Collectible]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        values = np.array([it.value for it in items], dtype=np.float64)
        cells = np.array([it.occupied_cells for it in items], dtype=np.int32)
        quals = np.array([it.quality for it in items], dtype=np.int32)
        cats = np.array([it.category_id for it in items], dtype=np.int32)
        weights = np.array([self.catalog.item_weight(it) for it in items], dtype=np.float64)
        w_sum = weights.sum()
        probs = weights / w_sum if w_sum > 0 else np.ones(len(items)) / max(1, len(items))
        return values, cells, quals, cats, probs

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
        pool_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> Tuple[float, int, int, Dict[int, List[float]]]:
        """Sample items from precomputed (vals, cells, probs) to fill ~target_cells."""
        vals, cells, probs = pool_arrays
        n = len(vals)
        if target_cells <= 0 or n == 0:
            return 0.0, 0, 0, {}

        total_val = 0.0
        used_cells = 0
        count = 0
        by_size: Dict[int, List[float]] = {}

        if target_count is not None and target_count > 0:
            rem_c = target_cells
            for k in range(target_count):
                rem_k = target_count - k
                avg_needed = rem_c / rem_k
                if rem_k == 1:
                    mask = cells == rem_c
                    if mask.any():
                        p = probs * mask
                        if p.sum() <= 0:
                            # 命中的物品权重全为 0（如大众场里只剩 Z 级 12 格），
                            # 直接归一化会 0/0 变 NaN，退化为等概率
                            p = mask.astype(np.float64)
                        p /= p.sum()
                    else:
                        dist = np.abs(cells - rem_c) + 0.5
                        p = probs / (dist ** 2)
                        if p.sum() <= 0:
                            p = 1.0 / (dist ** 2)
                        p /= p.sum()
                else:
                    feasible = cells <= max(1, rem_c - (rem_k - 1))
                    if feasible.any():
                        dist = np.abs(cells - avg_needed) + 1.0
                        p = (probs * feasible) / dist
                        if p.sum() <= 0:
                            p = feasible.astype(np.float64) / dist
                        p /= p.sum()
                    else:
                        p = probs if probs.sum() > 0 else np.full(n, 1.0 / n)
                idx = int(self.rng.choice(n, p=p))
                v = float(vals[idx])
                sz = int(cells[idx])
                total_val += v
                used_cells += sz
                rem_c = max(0, rem_c - sz)
                count += 1
                by_size.setdefault(sz, []).append(v)
            return total_val, used_cells, count, by_size

        rem = target_cells
        guard = 0
        while rem > 0 and guard < 80:
            guard += 1
            fit = cells <= rem
            if not fit.any():
                break
            p = probs * fit
            p_sum = p.sum()
            if p_sum <= 0:
                break
            p /= p_sum
            idx = int(self.rng.choice(n, p=p))
            v = float(vals[idx])
            sz = int(cells[idx])
            total_val += v
            used_cells += sz
            rem -= sz
            count += 1
            by_size.setdefault(sz, []).append(v)

        return total_val, used_cells, count, by_size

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

            vals, _, _, _, probs = self._build_pool_arrays(cands)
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
        max_q_allowed = clues.highest_quality or 5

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

        # Pre-filter quality pools and category pools (strictly excluding pruned qualities!)
        q_pools: Dict[int, List[Collectible]] = {
            q: [
                it
                for it in self.catalog.items
                if it.quality == q and it.quality not in excluded_quals_for_grey_and_unk
            ]
            for q in range(1, 6)
        }
        c_pools: Dict[int, List[Collectible]] = {
            cid: [
                it
                for it in self.catalog.items
                if it.category_id == cid
                and it.quality not in excluded_quals_for_grey_and_unk
                and it.quality not in constrained_quals
            ]
            for cid in range(1, 7)
        }
        # Fallback if excluding constrained_quals empties a category pool
        for cid in range(1, 7):
            if not c_pools[cid]:
                c_pools[cid] = [
                    it
                    for it in self.catalog.items
                    if it.category_id == cid and it.quality not in excluded_quals_for_grey_and_unk
                ]

        free_pool = [
            it
            for it in self.catalog.items
            if it.quality not in excluded_quals_for_grey_and_unk
            and it.quality not in constrained_quals
            and it.category_id not in constrained_cats
            and it.category_id not in excluded_cats_for_unk
        ]
        if not free_pool:
            free_pool = [
                it for it in self.catalog.items if it.quality not in excluded_quals_for_grey_and_unk
            ]

        # Precompute pool arrays ONCE outside the Monte Carlo loop
        def _pack(items: List[Collectible]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            v, c, _, _, pr = self._build_pool_arrays(items)
            return v, c, pr

        q_pool_arrs = {q: _pack(lst) for q, lst in q_pools.items()}
        c_pool_arrs = {cid: _pack(lst) for cid, lst in c_pools.items()}
        free_pool_arr = _pack(free_pool)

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
            sim_box_cells[s] = target_box

            # Sample revealed items
            k_val = 0.0
            k_cells = 0
            q_val: Dict[int, float] = {q: 0.0 for q in range(1, 6)}
            q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
            q_cel: Dict[int, int] = {q: 0 for q in range(1, 6)}
            c_val: Dict[int, float] = {cid: 0.0 for cid in range(1, 7)}
            c_cnt: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            c_cel: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            size_vals: Dict[int, List[float]] = {}

            for cands, probs in zip(item_candidates, item_probs):
                idx = int(self.rng.choice(len(cands), p=probs))
                it = cands[idx]
                k_val += it.value
                k_cells += it.occupied_cells
                q_val[it.quality] += it.value
                q_cnt[it.quality] += 1
                q_cel[it.quality] += it.occupied_cells
                c_val[it.category_id] += it.value
                c_cnt[it.category_id] += 1
                c_cel[it.category_id] += it.occupied_cells
                size_vals.setdefault(it.occupied_cells, []).append(float(it.value))

            # If in-game ref_min > k_val (e.g. a full-info high-value item wasn't exact-matched), floor k_val
            if clues.ref_min is not None and k_val < clues.ref_min:
                k_val = float(clues.ref_min)

            rem_cells = max(0, target_box - k_cells)
            sim_unk_cells[s] = rem_cells
            u_val = 0.0

            # Fill constrained qualities first
            for q in constrained_quals:
                if not q_pools[q]:
                    continue
                st = clues.by_quality[q]
                need_cells = max(0, (st.total_cells - q_cel[q])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - q_cnt[q])) if st.count is not None else None

                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    # Estimate cells from count
                    avg_c = float(np.mean([it.occupied_cells for it in q_pools[q]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0:
                    fill_c = min(rem_cells, need_cells)
                    v_add, c_add, cnt_add, sz_add = self._sample_to_fill_cells(
                        fill_c, need_cnt, q_pool_arrs[q]
                    )
                    u_val += v_add
                    q_val[q] += v_add
                    q_cnt[q] += cnt_add
                    q_cel[q] += c_add
                    rem_cells = max(0, rem_cells - c_add)
                    for sz, vlist in sz_add.items():
                        size_vals.setdefault(sz, []).extend(vlist)

            # Fill constrained categories next
            for cid in constrained_cats:
                if not c_pools[cid]:
                    continue
                st = clues.by_category[cid]
                need_cells = max(0, (st.total_cells - c_cel[cid])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - c_cnt[cid])) if st.count is not None else None
                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    avg_c = float(np.mean([it.occupied_cells for it in c_pools[cid]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0:
                    fill_c = min(rem_cells, need_cells)
                    v_add, c_add, cnt_add, sz_add = self._sample_to_fill_cells(
                        fill_c, need_cnt, c_pool_arrs[cid]
                    )
                    u_val += v_add
                    c_val[cid] += v_add
                    c_cnt[cid] += cnt_add
                    c_cel[cid] += c_add
                    rem_cells = max(0, rem_cells - c_add)
                    for sz, vlist in sz_add.items():
                        size_vals.setdefault(sz, []).extend(vlist)

            # Fill remaining unconstrained cells
            rem_total_cnt: Optional[int] = None
            if clues.total_items is not None:
                used_cnt = sum(q_cnt.values())
                if clues.total_items > used_cnt:
                    rem_total_cnt = clues.total_items - used_cnt

            if rem_cells > 0:
                v_add, c_add, cnt_add, sz_add = self._sample_to_fill_cells(
                    rem_cells, rem_total_cnt, free_pool_arr
                )
                u_val += v_add
                for sz, vlist in sz_add.items():
                    size_vals.setdefault(sz, []).extend(vlist)

            total_v = k_val + u_val

            # Exact substitution for known total_value clues!
            for q, st in clues.by_quality.items():
                if st.total_value is not None:
                    total_v = total_v - q_val[q] + st.total_value
            for cid, st in clues.by_category.items():
                if st.total_value is not None:
                    total_v = total_v - c_val[cid] + st.total_value

            # Importance weighting for average-value clues
            log_w = 0.0
            for q, st in clues.by_quality.items():
                if st.avg_value is not None and q_cnt[q] > 0:
                    sim_avg = q_val[q] / q_cnt[q]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for cid, st in clues.by_category.items():
                if st.avg_value is not None and c_cnt[cid] > 0:
                    sim_avg = c_val[cid] / c_cnt[cid]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for sz, st in clues.by_cell_size.items():
                if st.avg_value is not None and sz in size_vals and size_vals[sz]:
                    sim_avg = float(np.mean(size_vals[sz]))
                    sigma = max(3000.0, 0.30 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2

            sim_totals[s] = max(float(clues.ref_min or 0), total_v)
            sim_knowns[s] = k_val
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
