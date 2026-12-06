#!/usr/bin/env python3
"""Undervisited Radar: rank small games likeliest to pass 100k visits.

Model summary
-------------
1. Platform drift: the median half-over-half log ratio of daily visits
   across established games (25k+ visits, 30+ days old, unspiked).  In
   the simulated snapshots this separates the week kinds cleanly:
   strongly negative drift is a week where nothing breaks out (answer
   empty), mildly negative a quiet week, near zero normal, strongly
   positive viral.  Pick count follows the week kind (3 / 5 / 10),
   because extra wrong picks dilute the discounted-gain score.
2. Each eligible game (visits < 25,000) is scored by a logistic model
   over engineered features: log-linear growth slope (overall, recent,
   early; shrunk for very young games and for one-day spikes, whose
   level/slope are replaced by the pre-spike baseline), current level,
   trend fit quality, spike size, age, a staying-power quality score
   from favorites ratio and session length (the two are strongly
   correlated, i.e. one latent quality), and physics projections of
   the 30-day total under growth that decays with a quality-dependent
   persistence.  Coefficients were fitted on the 12 public practice
   snapshots with L2-regularised logistic regression and checked by
   leave-one-week-out validation.

Deterministic, standard library only, no network.
"""

import json
import math
import os
import sys

# Two logistic models (different L2 strengths) over the feature list
# built in features(); their ranks are averaged.
MODELS = [
    (4.965, [
        4.8814, 0.1764, 0.7379, 0.0571, 0.4742, -1.7113, -2.9427, 0.1622,
        -0.4123, -0.269, -1.5388, 0.6397, -0.6352, 0.956, 0.0951, -0.2117,
        0.6982, 0.0824, -0.8268, -0.1659, -0.1936, 0.2228, 0.419, -0.7015,
        0.0168, 0.2492, 0.2181, 0.2979, 0.3012, 0.2813, -0.0853, 0.2027,
        0.2743, -0.1971, -0.3546, 0.0598, -0.396,
    ]),
    (3.0785, [
        3.4723, 0.1234, 0.495, 0.0577, 0.3498, -0.7615, -1.6338, 0.1067,
        -0.3458, -0.1616, -0.8028, 0.2969, -0.3557, 0.3529, 0.0827,
        -0.1021, 0.4767, 0.0946, -0.3042, -0.117, -0.0849, 0.3043,
        0.3366, -0.4596, 0.0214, 0.1954, 0.1819, 0.2181, 0.2234, 0.3126,
        -0.0552, 0.1734, 0.1786, -0.109, -0.2612, 0.0815, -0.2258,
    ]),
]


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def cap(value, low, high):
    return max(low, min(high, value))


def platform_drift(games):
    """Median half-over-half log ratio for established, unspiked games."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 6:
            continue
        if game.get("visits", 0) < 25000:
            continue
        if game.get("days_since_release", 0) < 30:
            continue
        med = median(daily)
        if med <= 0 or max(daily) > 2.5 * med:
            continue
        half = len(daily) // 2
        first = sum(daily[:half]) + 1.0
        second = sum(daily[half:]) + 1.0
        # Scale to a 7-day separation between the half centres.
        ratios.append(math.log(second / first) * 7.0 / max(len(daily) - half, 1))
    return median(ratios)


def log_trend(points):
    """Slope, R^2 and residual sd of log visits vs day for (day, visits)."""
    if len(points) < 2:
        return 0.0, 0.0, 0.3
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    ys = [math.log(p[1]) for p in points]
    mean_y = sum(ys) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    slope = 0.0
    if denom > 0:
        slope = sum((p[0] - mean_x) * (y - mean_y)
                    for p, y in zip(points, ys)) / denom
    intercept = mean_y - slope * mean_x
    resid = [y - (intercept + slope * p[0]) for p, y in zip(points, ys)]
    total = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - sum(r * r for r in resid) / total if total > 0 else 0.0
    rsd = math.sqrt(sum(r * r for r in resid) / n)
    return slope, r2, rsd


def features(game, drift):
    daily = game.get("daily_visits") or [0]
    age = max(game.get("days_since_release", 1), 1)
    visits = game.get("visits", 0)
    points = [(i, x) for i, x in enumerate(daily) if x > 0]
    slope, r2, rsd = log_trend(points)
    slope_recent = log_trend([p for p in points if p[0] >= 7])[0]
    slope_early = log_trend([p for p in points if p[0] < 9])[0]
    level = median(daily[-3:])
    fav_ratio = game.get("favorites", 0) / max(visits, 1)
    session = max(game.get("avg_session_min", 10.0), 0.5)
    # Staying-power quality: favorites share and session length load on
    # one latent factor; each component is capped against outliers.
    quality = (cap((math.log(fav_ratio + 0.002) - math.log(0.05)) / 0.7, -2, 2)
               + cap((math.log(session) - math.log(12.0)) / 0.55, -2, 2))
    baseline = median(daily[:-5]) if len(daily) > 5 else median(daily)
    spike = max(daily[-5:]) / max(baseline, 1.0) if age > 14 else 1.0
    adj_level, adj_slope = level, slope
    if spike > 3.0:
        # A fading one-day spike: trust the pre-spike baseline instead.
        adj_level = min(level, baseline * 2.0)
        adj_slope = min(slope, slope_early + 0.02)
    if len(points) <= 4:
        # Slope from a handful of days is noisy; shrink it.
        adj_slope *= len(points) / (len(points) + 2.0)
    projections = []
    for persist0 in (8.0, 20.0):
        persist = persist0 * math.exp(0.4 * quality)
        total = float(visits)
        lev = max(adj_level, 1.0)
        growth = cap(adj_slope, -0.05, 0.22)
        for t in range(30):
            lev *= math.exp(growth * math.exp(-t / max(persist, 1.0))
                            + drift / 70.0)
            total += lev
        projections.append(math.log(total / 100000.0))
    peak = max(daily)
    peak_age = len(daily) - 1 - daily.index(peak)
    jump = max([daily[i] / daily[i - 1] for i in range(1, len(daily))
                if daily[i - 1] > 0] + [1.0])
    first = points[0][1] if points else 0
    young = 1.0 if age <= 4 else 0.0
    log_level = math.log(max(adj_level, 1.0) / 500.0)
    return [
        drift, log_level, adj_slope * 10, slope_recent * 10,
        slope_early * 10, r2, rsd, math.log(min(spike, 50.0)),
        peak_age / 7.0, math.log(age), 1.0 if age <= 2 else 0.0, young,
        1.0 if age <= 14 else 0.0, len(points) / 14.0, quality,
        quality * quality / 4.0, cap(math.log(fav_ratio + 0.002), -5, -1.5),
        cap(math.log(session), 0, 3.6), visits / 25000.0,
        math.log(max((100000 - visits) / 30.0, 1.0) / max(adj_level, 1.0)),
        adj_slope * 10 * quality, adj_slope * 10 * drift * 5,
        math.log(max(daily[-1], 1) / max(level, 1.0)),
        math.log(min(jump, 20.0)),
        math.log((sum(daily[-3:]) + 3.0) / (sum(daily[-7:-3]) + 4.0)),
        max(adj_slope, 0.0) * 10 * max(quality, 0.0),
        projections[0], projections[1], projections[1] + 0.15 * quality,
        drift * 10 * young, drift * 10 * log_level, drift * 5 * quality,
        math.log(max(first, 1) / 500.0),
        math.log(max(adj_level, 1.0) / max(first, 1)),
        young * log_level, young * quality,
        (1.0 if age <= 14 else 0.0) * adj_slope * 10,
    ]


def rank_games(games):
    drift = platform_drift(games)
    if len(games) >= 50 and drift < -0.12:
        return []  # a week where nothing breaks out
    candidates = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        feats = features(game, drift)
        logits = [intercept + sum(w * f for w, f in zip(weights, feats))
                  for intercept, weights in MODELS]
        candidates.append([game["id"], logits, 0])
    for model_index in range(len(MODELS)):
        order = sorted(candidates,
                       key=lambda c: (-c[1][model_index], c[0]))
        for rank, cand in enumerate(order):
            cand[2] += rank
    scored = sorted(candidates, key=lambda c: (c[2], c[0]))
    if drift > 0.09:
        limit = 10   # viral week: denominator is capped at 10 anyway
    elif drift > -0.03:
        limit = 5    # normal week
    else:
        limit = 3    # quiet week (or a tiny snapshot)
    return [cand[0] for cand in scored[:limit]]


def solve(input_path, output_path):
    with open(input_path, "r", encoding="utf-8-sig") as handle:
        snapshot = json.load(handle)
    ranked = rank_games(snapshot.get("games", []))
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle)
        handle.write("\n")


def main(argv):
    if len(argv) >= 3:
        solve(argv[1], argv[2])
        return 0
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if name.endswith(".in"):
                solve(os.path.join("/input", name),
                      os.path.join("/output", name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
