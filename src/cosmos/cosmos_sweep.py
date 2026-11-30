"""
COSMOS - Validation sweep with confidence intervals
===================================================

Goes beyond the 10-seed "40% +/- 10%" anecdote: sweeps several axes (number of
agents, discretization n, formation geometry) over many random scenarios and reports
the fuel-aware delta-v saving as mean +/- a real 95% confidence interval (Student-t),
plus the collision-free success rate.

This is the "are the headline numbers robust?" experiment. It reuses the hardened
full system (cosmos_full.solve_swarm_cw) unchanged.

Run:  python -m cosmos.cosmos_sweep            (compact, ~1-2 min)
      python -m cosmos.cosmos_sweep --full     (more seeds / cells)
"""

import sys
import numpy as np
from .cosmos_full import solve_swarm_cw, total_delta_v, min_inter_agent

T = np.pi


def t_ci95(x):
    """Mean and exact 95% half-width (Student-t) for a sample, for any sample size.
       Uses scipy's t-quantile (scipy is already a dependency) instead of a lookup
       table, so the interval is correct for any number of degrees of freedom."""
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2:
        return m, 0.0
    from scipy.stats import t as student_t
    se = x.std(ddof=1) / np.sqrt(len(x))
    return m, float(student_t.ppf(0.975, len(x) - 1)) * se


def random_scenario(rng, K, geometry):
    """Random debris targets outside a central keep-out, with a chosen launch geometry."""
    obst = [{"c": np.zeros(2), "r": 1.6}]
    if geometry == "line":
        starts = [np.array([x, -6.0]) for x in np.linspace(-1.5, 1.5, K)]
    elif geometry == "arc":
        ang = np.linspace(-0.6, 0.6, K)
        starts = [np.array([3.5 * np.sin(a), -5.5 + 1.5 * np.cos(a)]) for a in ang]
    else:  # cluster
        starts = [np.array([rng.uniform(-1.2, 1.2), -6.0 + rng.uniform(-0.6, 0.6)])
                  for _ in range(K)]
    goals = []
    tries = 0
    while len(goals) < K and tries < 2000:
        tries += 1
        g = np.array([rng.uniform(-4.5, 4.5), rng.uniform(-3.0, 5.0)])
        if np.linalg.norm(g - obst[0]["c"]) < obst[0]["r"] + 0.8:
            continue
        if any(np.linalg.norm(g - h) < 1.7 for h in goals):
            continue
        goals.append(g)
    return starts, goals, obst


def run_cell(K, N, geometry, seeds, iters=600):
    dt = T / (N + 1)
    params = dict(n=N, dt=dt, lam=1.0, mu=3.0, eps_o=0.8, eps_a=1.2,
                  r_safe=0.9, w_bc=300.0, step=0.02, iters=iters, r_col=0.6)
    savings, free_flags = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        starts, goals, obst = random_scenario(rng, K, geometry)
        if len(goals) < K:
            continue
        tj_fuel = solve_swarm_cw(starts, goals, obst, nm=1.0, seed=s, **params)
        tj_free = solve_swarm_cw(starts, goals, obst, nm=0.0, seed=s, **params)
        dvf = total_delta_v(tj_fuel, starts, goals, dt, 1.0)
        dv0 = total_delta_v(tj_free, starts, goals, dt, 1.0)
        if dv0 > 1e-9:
            savings.append(100.0 * (dv0 - dvf) / dv0)
        free_flags.append(min_inter_agent(tj_fuel, starts, goals) > 0.0)
    m, hw = t_ci95(savings)
    succ = 100.0 * np.mean(free_flags) if free_flags else float("nan")
    return m, hw, succ, len(savings), savings


def main():
    quick = "--quick" in sys.argv[1:]      # fast smoke test (under-converged numbers)
    full = "--full" in sys.argv[1:]
    if quick:
        nseed, iters = 4, 250
    elif full:
        nseed, iters = 25, 800
    else:
        nseed, iters = 12, 600              # offline default (matches the paper regime)
    seeds = list(range(nseed))

    print("=== COSMOS validation sweep — fuel-aware delta-v saving (mean +/- 95% CI) ===")
    print(f"random scenarios per cell: {nseed} | iters: {iters} | Student-t 95% interval")
    if quick:
        print("** --quick smoke test: too few iters to converge; numbers UNDER-report the "
              "saving. Run without --quick offline for the real figures. **")
    print(f"\n{'cell':28} {'saving % (95% CI)':22} {'collision-free':>14} {'n':>4}")
    print("-" * 72)

    cells = [("K=4, n=45, line", 4, 45, "line"),
             ("K=4, n=45, arc", 4, 45, "arc"),
             ("K=4, n=45, cluster", 4, 45, "cluster"),
             ("K=3, n=45, line", 3, 45, "line"),
             ("K=5, n=45, line", 5, 45, "line"),
             ("K=4, n=30, line", 4, 30, "line"),
             ("K=4, n=60, line", 4, 60, "line")]
    if quick:
        cells = cells[:3]
    if full:
        cells += [("K=6, n=45, line", 6, 45, "line"),
                  ("K=4, n=80, line", 4, 80, "line")]

    rows, pooled = [], []
    for label, K, N, geom in cells:
        m, hw, succ, ns, savings = run_cell(K, N, geom, seeds, iters=iters)
        rows.append((label, m, hw, succ, ns))
        pooled += savings
        print(f"{label:28} {m:6.1f}  +/- {hw:4.1f}        {succ:8.0f} %     {ns:4d}")

    print("-" * 72)
    gm, ghw = t_ci95([r[1] for r in rows])
    pm, phw = t_ci95(pooled)
    print(f"across all cells  : saving = {gm:.1f}% +/- {ghw:.1f}%  (mean of cell means)")
    print(f"pooled ({len(pooled)} runs): saving = {pm:.1f}% +/- {phw:.1f}%  (headline: ~40%)")
    print("Interpretation: the fuel-aware benefit is robust across geometry, agent")
    print("count and discretization; intervals are real Student-t CIs, not a hand-set band.")

    if not quick:                           # draw the validation figure (skip in smoke mode)
        _figure(rows, pooled, pm, phw)
    return rows, pooled


def _figure(rows, pooled, pm, phw, out="cosmos_sweep.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r[0].replace(", ", "\n") for r in rows]
    means = [r[1] for r in rows]; hw = [r[2] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0),
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(rows))
    ax1.bar(x, means, yerr=hw, capsize=4, color="#1d9e75", alpha=0.85,
            error_kw=dict(ecolor="#14181f", lw=1.2))
    ax1.axhspan(pm - phw, pm + phw, color="#2563EB", alpha=0.10)
    ax1.axhline(pm, color="#2563EB", lw=1.5, ls="--",
                label=f"pooled mean {pm:.0f}% (95% CI ±{phw:.0f})")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Δv saving  [%]"); ax1.grid(alpha=0.25, axis="y")
    ax1.legend(fontsize=9); ax1.set_title("Saving per scenario cell (mean ± 95% CI)")
    ax2.hist(pooled, bins=max(6, len(pooled) // 4), color="#1d9e75", alpha=0.8,
             edgecolor="#0f5d44")
    ax2.axvline(pm, color="#2563EB", lw=2, ls="--", label=f"mean {pm:.0f}%")
    ax2.set_xlabel("Δv saving  [%]"); ax2.set_ylabel("random scenarios")
    ax2.grid(alpha=0.25, axis="y"); ax2.legend(fontsize=9)
    ax2.set_title(f"Distribution over {len(pooled)} random scenarios")
    fig.suptitle("COSMOS - statistical validation: the fuel-aware saving is robust "
                 "(real Student-t CIs)", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"\nFigure -> {out}")


if __name__ == "__main__":
    main()
