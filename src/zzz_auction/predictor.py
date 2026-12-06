from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple
import numpy as np

from .catalog import CollectibleCatalog
from .combinations import FillPool, SmallGroup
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
OBSERVED_MIN_CELLS = 90
OBSERVED_MAX_CELLS = 118


def _feasible_shapes_for_dashed(
    r: int,
    c: int,
    occupied_mask: np.ndarray,
    all_shapes: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Return all (h, w) shapes anchored at top-left (r, c) without colliding with other items.

    In ZZZ BidKing, a 1x1 dashed partial-reveal cell is ALWAYS the top-left corner of the item,
    so the item must occupy [r : r + h, c : c + w] without overlapping any solid item or any
    other dashed cell (which is the top-left corner of a different item).
    """
    feasible: List[Tuple[int, int]] = []
    for h, w in all_shapes:
        if r + h > BOARD_ROWS or c + w > BOARD_COLS:
            continue
        region = occupied_mask[r : r + h, c : c + w]
        # Only (r, c) itself is allowed to be marked in occupied_mask
        if int(region.sum()) <= (1 if occupied_mask[r, c] else 0):
            feasible.append((h, w))
    return feasible or [(1, 1)]


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)

    def _candidate_probs(self, items: List[Collectible]) -> np.ndarray:
        weights = np.array([self.catalog.item_weight(it) for it in items], dtype=np.float64)
        w_sum = weights.sum()
        return weights / w_sum if w_sum > 0 else np.full(len(items), 1 / len(items))

    def _estimate_box_cell_bounds(
        self, board_items: List[BoardItem], clues: AggregateClues,
        required_end: int, notes: List[str],
    ) -> Tuple[int, int]:
        """Intersect the observed box range with evidence for its row-major end."""
        # 总件数为 0 表示盲盒是空的：任何抽取都是错的，直接锁死 0 格。
        # （约束分组的 target 来自 total_cells，若 rem_cells 不归零仍会抽出物品）
        if clues.total_items == 0 and not board_items:
            return 0, 0

        floor = required_end
        exact = set()
        for rows, labels in ((clues.by_quality, QUALITY_LABELS), (clues.by_category, CATEGORY_NAMES)):
            cells = [rows[k].total_cells for k in labels if k in rows and rows[k].total_cells is not None]
            floor = max(floor, sum(cells))
            if len(cells) == len(labels):
                exact.add(sum(cells))
        floor = max(floor, sum(it.cells if it.has_outline else 1 for it in board_items))
        if len(exact) == 1:
            total = next(iter(exact))
            if floor <= total <= BOARD_CELLS:
                if not OBSERVED_MIN_CELLS <= total <= OBSERVED_MAX_CELLS:
                    notes.append(f"完整占格线索合计 {total} 格，超出实测范围 90～118 格")
                return total, total
        if exact:
            notes.append("完整占格线索与其他线索或盘面冲突，请核对识别结果")
        if floor > OBSERVED_MAX_CELLS:
            notes.append(f"盘面或线索要求至少 {floor} 格，超出实测范围 90～118 格，请核对")
            return min(floor, BOARD_CELLS), BOARD_CELLS
        upper = OBSERVED_MAX_CELLS
        # 已知总件数时，格数不可能超过「件数 × 单件最大 12 格」
        if clues.total_items is not None:
            upper = min(upper, max(0, clues.total_items * BOARD_ROWS))
        if upper < floor:
            upper = floor
        return max(min(OBSERVED_MIN_CELLS, upper), floor), upper

    def predict(self, state: MatchState, n_sim: int = 2000) -> PredictionResult:
        return self._predict(state, n_sim, use_combinations=True)

    def _predict(self, state: MatchState, n_sim: int, use_combinations: bool) -> PredictionResult:
        notes: List[str] = []
        clues = state.clues
        board_items = state.board_items

        # 1. Build occupancy mask (solid items + all dashed top-left anchors)
        occupied_mask = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                occupied_mask[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True
            else:
                occupied_mask[bi.r0, bi.c0] = True

        all_shapes = self.catalog.all_shapes

        # 2. Resolve candidates for each revealed board item
        item_candidates: List[List[Collectible]] = []
        item_probs: List[np.ndarray] = []
        candidate_ends: List[np.ndarray] = []
        item_estimates: List[ItemEstimate] = []

        known_min_sum = 0
        known_max_sum = 0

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

        groups = {}
        for attr, rows, labels in (("quality", clues.by_quality, QUALITY_LABELS),
                                   ("category_id", clues.by_category, CATEGORY_NAMES)):
            for key, row in rows.items():
                visible = [it for it in board_items if getattr(it, attr) == key]
                if row.count is not None and len(visible) > row.count:
                    notes.append(f"{labels[key]}盘面已识别 {len(visible)} 件，超过线索的 {row.count} 件")
                visible_cells = sum(it.cells if it.has_outline else 1 for it in visible)
                if row.total_cells is not None and visible_cells > row.total_cells:
                    notes.append(f"{labels[key]}盘面至少占 {visible_cells} 格，超过线索的 {row.total_cells} 格")
                if not use_combinations or row.count not in (1, 2):
                    continue
                if row.total_cells is None and row.total_value is None and row.avg_value is None:
                    continue
                pool = [it for it in self.catalog.items if getattr(it, attr) == key]
                group = SmallGroup(pool, row, self.catalog)
                if group.support:
                    groups[attr, key] = group
                    notes.append(f"{labels[key]}线索有 {len(group.completions[()])} 种藏品组合")
                else:
                    notes.append(f"{labels[key]}线索在图鉴中无匹配组合，已按近似线索处理")

        def supported(it):
            for attr, key in (("quality", it.quality), ("category_id", it.category_id)):
                group = groups.get((attr, key))
                if group is not None and it.item_id not in group.support:
                    return False
            return True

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
                feasible = _feasible_shapes_for_dashed(bi.r0, bi.c0, occupied_mask, all_shapes)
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

            if groups:
                narrowed = [it for it in cands if supported(it)]
                if narrowed:
                    cands = narrowed

            if bi.has_outline:
                ends = np.full(len(cands), bi.r1 * BOARD_COLS + bi.c1 + 1)
            else:
                fitting = [it for it in cands if bi.r0 + it.rows <= BOARD_ROWS
                           and bi.c0 + it.cols <= BOARD_COLS]
                if not fitting:
                    fitting = self.catalog.filter_candidates(allowed_shapes=_feasible_shapes_for_dashed(
                        bi.r0, bi.c0, occupied_mask, all_shapes))
                    notes.append("虚线格的识别信息与边界冲突，已按可放入的尺寸估计")
                cands = fitting
                ends = np.array([(bi.r0 + it.rows - 1) * BOARD_COLS + bi.c0 + it.cols for it in cands])
            item_candidates.append(cands)
            candidate_ends.append(ends)

        required_end = max((int(ends.min()) for ends in candidate_ends), default=0)
        min_box_cells, max_box_cells = self._estimate_box_cell_bounds(board_items, clues, required_end, notes)
        notes.append(f"本局有效占格范围：{min_box_cells}～{max_box_cells} 格")
        for k, (bi, cands, ends) in enumerate(zip(board_items, item_candidates, candidate_ends)):
            order = np.argsort(ends, kind="stable")
            order = order[ends[order] <= max_box_cells]
            cands = [cands[i] for i in order]
            item_candidates[k] = cands
            candidate_ends[k] = ends[order]
            vals = np.array([it.value for it in cands])
            probs = self._candidate_probs(cands)
            item_probs.append(probs)

            c_min = int(vals.min())
            c_max = int(vals.max())
            c_mean = float(np.dot(vals, probs))
            known_min_sum += c_min
            known_max_sum += c_max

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

        # Small groups are completed before the ordinary quality/category passes.
        unknown_pool = [
            it for it in self.catalog.items
            if it.quality not in excluded_quals_for_grey_and_unk
            and it.category_id not in excluded_cats_for_unk
            and ("quality", it.quality) not in groups
            and ("category_id", it.category_id) not in groups
        ]
        q_pools = {q: [it for it in unknown_pool if it.quality == q] for q in QUALITY_LABELS}
        c_pools = {cid: [it for it in unknown_pool if it.category_id == cid
                         and it.quality not in constrained_quals] for cid in CATEGORY_NAMES}
        free_pool = [it for it in unknown_pool if it.quality not in constrained_quals
                     and it.category_id not in constrained_cats]

        q_pool_arrs = {q: FillPool(lst, self.catalog, BOARD_CELLS) for q, lst in q_pools.items()}
        c_pool_arrs = {cid: FillPool(lst, self.catalog, BOARD_CELLS) for cid, lst in c_pools.items()}
        free_pool_arr = FillPool(free_pool, self.catalog, BOARD_CELLS)

        # Vectorized target box cell sampling
        if min_box_cells < max_box_cells:
            mode_c = min(max_box_cells, max(min_box_cells, 110))
            target_boxes = np.rint(
                self.rng.triangular(min_box_cells, mode_c, max_box_cells, size=n_sim)
            ).astype(np.int32)
        else:
            target_boxes = np.full(n_sim, max_box_cells, dtype=np.int32)

        # Ends are sorted. Each prefix length admits a prefix of each candidate list.
        sampled_known_indices = []
        for ends, probs in zip(candidate_ends, item_probs):
            if len(ends) == 1:
                sampled_known_indices.append(np.zeros(n_sim, dtype=np.int32))
                continue
            allowed = np.searchsorted(ends, target_boxes, side="right")
            cdf = np.cumsum(probs)
            mass = cdf[allowed - 1]
            u = self.rng.random(n_sim)
            indices = np.searchsorted(cdf, u * mass, side="right")
            # A venue prior can assign zero weight to every fitting candidate.
            sampled_known_indices.append(np.where(mass > 0, indices, (u * allowed).astype(int)))

        # 4. Run Monte Carlo simulations
        sim_totals = np.zeros(n_sim, dtype=np.float64)
        sim_knowns = np.zeros(n_sim, dtype=np.float64)
        sim_unknowns = np.zeros(n_sim, dtype=np.float64)
        sim_weights = np.ones(n_sim, dtype=np.float64)
        sim_box_cells = np.zeros(n_sim, dtype=np.float64)
        sim_unk_cells = np.zeros(n_sim, dtype=np.float64)

        valid_combos = np.ones(n_sim, dtype=bool)
        valid_counts = np.ones(n_sim, dtype=bool)
        completion_cache = {}
        # The most selective group is drawn first. Later groups debit shared items.
        group_order = sorted(groups, key=lambda key: len(groups[key].completions[()]))
        # Substitute disjoint totals only. An intersecting subtotal supplies a
        # likelihood instead of adding a second correction to the same items.
        quality_totals = {q for q, row in clues.by_quality.items() if row.total_value is not None}
        category_totals = {c for c, row in clues.by_category.items() if row.total_value is not None}
        prefer_quality = len(quality_totals) / len(QUALITY_LABELS) >= len(category_totals) / len(CATEGORY_NAMES)
        shared = [it for it in self.catalog.items if it.quality in quality_totals
                  and it.category_id in category_totals and supported(it)]
        soft_qualities = set() if prefer_quality else {it.quality for it in shared}
        soft_categories = {it.category_id for it in shared} if prefer_quality else set()
        complete_partition = (len(quality_totals) == len(QUALITY_LABELS) or
                              len(category_totals) == len(CATEGORY_NAMES))

        for s in range(n_sim):
            target_box = int(target_boxes[s])
            sim_box_cells[s] = target_box

            # Gather pre-sampled revealed items
            k_val = 0.0
            k_cells = 0
            q_val: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
            q_cnt: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            q_cel: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            c_val: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
            c_cnt: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
            c_cel: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
            size_vals: Dict[int, List[float]] = {}

            drawn = [cands[int(indices[s])] for cands, indices in zip(item_candidates, sampled_known_indices)]
            def record(it):
                q_val[it.quality] += it.value
                q_cnt[it.quality] += 1
                q_cel[it.quality] += it.occupied_cells
                c_val[it.category_id] += it.value
                c_cnt[it.category_id] += 1
                c_cel[it.category_id] += it.occupied_cells
                size_vals.setdefault(it.occupied_cells, []).append(it.value)

            for it in drawn:
                k_val += it.value
                k_cells += it.occupied_cells
                record(it)

            sampled_known_value = k_val
            # If in-game ref_min > k_val (e.g. a full-info high-value item wasn't exact-matched), floor k_val
            if clues.ref_min is not None and k_val < clues.ref_min:
                k_val = float(clues.ref_min)

            rem_cells = max(0, target_box - k_cells)
            sim_unk_cells[s] = rem_cells
            u_val = 0.0

            completed = set()
            for key in group_order:
                attr, value = key
                seen = tuple(sorted(it.item_id for it in drawn if getattr(it, attr) == value))
                cache_key = (key, seen)
                if cache_key not in completion_cache:
                    options, cumulative = [], []
                    mass = 0.0
                    for combo, weight in groups[key].completions.get(seen, ()):
                        if any(it.quality in excluded_quals_for_grey_and_unk
                               or it.category_id in excluded_cats_for_unk
                               or ("quality", it.quality) in completed
                               or ("category_id", it.category_id) in completed
                               or not supported(it) for it in combo):
                            continue
                        options.append(combo)
                        mass += weight
                        cumulative.append(mass)
                    completion_cache[cache_key] = options, cumulative
                options, cumulative = completion_cache[cache_key]
                if not options:
                    valid_combos[s] = False
                    break
                if cumulative[-1]:
                    chosen = self._py_rng.choices(options, cum_weights=cumulative)[0]
                else:
                    chosen = self._py_rng.choice(options)
                for it in chosen:
                    drawn.append(it)
                    record(it)
                    u_val += it.value
                    rem_cells -= it.occupied_cells
                completed.add(key)
            if not valid_combos[s] or rem_cells < 0:
                valid_combos[s] = False
                continue

            # Every item updates both marginals, including free draws.
            for constrained, rows, counts, cells, pools in (
                (constrained_quals, clues.by_quality, q_cnt, q_cel, q_pool_arrs),
                (constrained_cats, clues.by_category, c_cnt, c_cel, c_pool_arrs),
            ):
                for key in constrained:
                    row = rows[key]
                    count = None if row.count is None else max(0, row.count - counts[key])
                    if row.total_cells is not None:
                        target = max(0, row.total_cells - cells[key])
                    elif count:
                        target = rem_cells
                    else:
                        continue
                    for it in pools[key].draw(self._py_rng, min(rem_cells, target), count,
                                              exact_cells=row.total_cells is not None):
                        record(it)
                        u_val += it.value
                        rem_cells -= it.occupied_cells

            remaining_count = None
            if clues.total_items is not None:
                remaining_count = max(0, clues.total_items - sum(q_cnt.values()))
            for it in free_pool_arr.draw(self._py_rng, rem_cells, remaining_count):
                record(it)
                u_val += it.value
                rem_cells -= it.occupied_cells

            valid_counts[s] = (
                rem_cells == 0 and (clues.total_items is None or sum(q_cnt.values()) == clues.total_items)
                and all((row.count is None or row.count == counts[key])
                        and (row.total_cells is None or row.total_cells == cells[key])
                        for rows, counts, cells in ((clues.by_quality, q_cnt, q_cel),
                                                    (clues.by_category, c_cnt, c_cel))
                        for key, row in rows.items())
            )

            # A complete partition of box values already accounts for revealed
            # items. Adding the reference-floor correction would count it twice.
            total_v = (sampled_known_value if complete_partition else k_val) + u_val

            log_w = 0.0
            for rows, values, keys, soft in (
                (clues.by_quality, q_val, quality_totals, soft_qualities),
                (clues.by_category, c_val, category_totals, soft_categories),
            ):
                for key in keys:
                    row = rows[key]
                    delta = row.total_value - values[key]
                    excess = max(0, abs(delta) - row.total_value_tolerance)
                    if key in soft:
                        sigma = max(5000, 0.25 * row.total_value)
                        log_w -= 0.5 * (excess / sigma) ** 2
                    else:
                        total_v += math.copysign(excess, delta)

            # Importance weighting for average-value clues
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

        if groups and not valid_combos.any():
            result = self._predict(state, n_sim, use_combinations=False)
            result.notes.append("盘面与小组线索未找到兼容样本，已回退至近似估计")
            return result
        if valid_combos.any():
            sim_weights[~valid_combos] = 0
        feasible = valid_counts & valid_combos
        if feasible.any():
            sim_weights[~feasible] = 0
        else:
            notes.append("没有样本同时满足占格与件数线索，当前区间为近似估计")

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
