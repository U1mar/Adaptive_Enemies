"""Cost map building for adaptive enemies."""
from __future__ import annotations
from typing import Dict, Tuple, List, Optional
from pathing import astar
from grid import Grid, Position
from learning import Tracker
from game.constants import MIN_STEP_COST

CostMap = Dict[Position, float]


def build_cost_map(tracker: Tracker, alpha: float, min_step_cost: float = MIN_STEP_COST) -> CostMap:
    """
    Build a cost map from tracker probabilities.

    For patrollers: cost = -alpha * normalized_prob so that likely tiles become cheaper to walk through.
    Normalize probabilities by maximum so costs are in reasonable range.
    Clamp so total step cost stays at least min_step_cost.
    Note: With reduced default alpha (1.5), clamping is less aggressive and preserves more differentiation.
    """
    prob_map = tracker.probability_map()
    cost_map = {}

    if not prob_map:
        return cost_map

    # Normalize by maximum probability
    max_prob = max(prob_map.values()) if prob_map.values() else 1.0

    # Clamp so total step cost (1.0 + cost) stays at least min_step_cost
    # This means cost >= min_step_cost - 1.0
    min_cost = min_step_cost - 1.0

    for pos, prob in prob_map.items():
        # Normalize probability to [0, 1] range
        normalized_prob = prob / max_prob if max_prob > 0 else 0.0
        # cost = -alpha * normalized_prob, making high-probability tiles cheaper
        cost = -alpha * normalized_prob
        # Hard clamp to ensure positive step costs
        if cost < min_cost:
            cost = min_cost
        cost_map[pos] = cost

    return cost_map


def build_flank_targets(grid: Grid, prob_map: Dict[Position, float]) -> Optional[Position]:
    """Select a high-probability chokepoint in the hottest route zone."""

    if not prob_map:
        return None

    # Calculate probability heat for each route zone.
    zones = grid.get_zone_names()
    if not zones:
        return None

    zone_heat = {zone: 0.0 for zone in zones}

    for pos, prob in prob_map.items():
        zone = grid.zone_of(pos)
        if zone in zone_heat:
            zone_heat[zone] += prob

    hottest_zone = max(zone_heat, key=zone_heat.get)

    # Collect tiles belonging to actual generated routes.
    route_tiles = {
        tile
        for route in grid.routes
        for tile in route
        if grid.zone_of(tile) == hottest_zone
    }

    # Prefer chokepoints in the hottest zone that can reach the exit.
    candidates = []

    for pos in route_tiles:
        if not grid.is_walkable(pos):
            continue

        if len(grid.neighbors(pos)) > 2:
            continue

        path, _ = astar(grid, pos, grid.exit)

        if path:
            probability = prob_map.get(pos, 0.0)
            candidates.append((pos, probability, len(path)))

    if candidates:
        return max(candidates, key=lambda item: item[1] - 0.01 * item[2])[0]

    # Fallback: highest-probability reachable tile in the hottest zone.
    fallback = []

    for pos in prob_map:
        if grid.is_walkable(pos) and grid.zone_of(pos) == hottest_zone:
            path, _ = astar(grid, pos, grid.exit)
            if path:
                fallback.append((pos, prob_map[pos], len(path)))

    if fallback:
        return max(fallback, key=lambda item: item[1] - 0.01 * item[2])[0]

    return None

    