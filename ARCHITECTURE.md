# COSMOS — architecture & roadmap

How the project is organized, **why**, and how each part could grow into its own
follow-up work or paper. The guiding principle: **one core idea, cleanly layered, with
everything else hanging off it by an explicit dependency.**

```
                         the one idea
                "the smoothness metric IS the dynamics"
                         A^T A  →  B^T B
                              │
         ┌────────────────────┼────────────────────────┐
     CORE (the contribution)  │                         │
         │                    │                         │
   ┌─────┴─────┐        ┌──────┴──────┐           ┌──────┴──────┐
   │  Layer 0  │        │   Layer 1   │           │   Layer 2   │
   │  numerics │  ───▶  │  the metric │   ───▶    │   safety    │
   │  (_core)  │        │ (chomp_cw)  │           │(Module A/B) │
   └───────────┘        └─────────────┘           └─────────────┘
                              │
         ┌────────────────────┼─────────────────────┐
     EXTENSIONS (hang off the core, each optional)   │
         │                    │                      │
   generality            robustness &           closed-loop &
   (E1 eccentric,        optimality            uncertainty
    E2 Gauss-Newton,     (robustness,          (E4 MPC,
    generality/J2)        benchmark,            E5 chance,
                          validity)             E3 swarm safety)
                              │
                         VALIDATION
             (mission SI, multi-seed sweep, unit tests)
```

## The four tiers (and what each could become)

### Tier A — Core contribution  *(this is the paper)*
The minimal, self-contained story. Everything here would be in a single short paper.

| Module | Role | Lesson |
|---|---|---|
| `_core.py` | shared numerics: Gramian, LQ optimum, projections, time-varying operators | 1, 9 |
| `chomp_single_agent.py` | the CHOMP base (covariant descent) | 6 |
| `chomp_cw.py` | **the contribution** — the fuel metric `B = D₂ − G` | 7 |
| `cosmos_optimal.py` | Module A — provable optimality vs the LQ/Gramian optimum | 9 |
| `cosmos_safe.py` | Module B — Riemannian safety projection | 8 |
| `cli.py` | the unified mission driver that composes the above | — |

→ *Follow-up paper idea:* "A dynamics-induced metric for covariant trajectory optimization", with the core + the SCvx benchmark + the validity map. **Self-contained, publishable as a preprint.**

### Tier B — Generality  *(a natural second paper or a section)*
Shows the construction is not tied to Clohessy–Wiltshire.

| Module | Role | Lesson |
|---|---|---|
| `cosmos_eccentric.py` | E1 — time-varying metric for eccentric orbits (Tschauner–Hempel), 2D/3D | 4, 7 |
| `cosmos_generality.py` | one solver, any linear dynamics (free / CW / J2) | 7 |
| `cosmos_validity.py` | the honest regime map: *when* the dynamics-aware metric pays | 12 |
| `cw_vs_j2_demo.py` | motivation: a CW-passive orbit is not J2-passive | 4 |

→ *Follow-up:* "Dynamics-aware planning across linear relative-motion models, and its validity envelope."

### Tier C — Optimality & performance  *(the credibility layer)*
Why the method is trustworthy and how it compares to the best techniques.

| Module | Role | Lesson |
|---|---|---|
| `cosmos_newton.py` | E2 — the preconditioner is the exact Gauss–Newton step | 3 |
| `cosmos_trustregion.py` | robust obstacle-case solver (Levenberg–Marquardt) | 3 |
| `cosmos_benchmark.py` | COSMOS vs LQ, SLSQP, and **SCvx** | 10 |
| `cosmos_robustness.py` | conditioning & accuracy across discretization | 1 |

→ *Follow-up:* "COSMOS as a warm-start / initial-guess generator for SCvx guidance" — **the most industrially relevant angle** (see `POSITIONING` in the README).

### Tier D — Closed-loop, uncertainty, swarm  *(engineering extensions)*
Real-world robustness. In a paper these are one line each in an "extensions" section.

| Module | Role | Lesson |
|---|---|---|
| `cosmos_swarm_safe.py` | E3 — metric-aware inter-agent safety | 8 |
| `cosmos_mpc.py` | E4 — receding-horizon replanning under disturbance | — |
| `cosmos_chance.py` | E5 — chance-constrained keep-outs | — |
| `cosmos_full.py`, `cosmos_joint.py`, `chomp_swarm.py` | multi-agent machinery | — |

### Tier E — Validation & presentation  *(not contributions, but what makes it credible/usable)*
`cosmos_mission.py` (SI mission), `cosmos_sweep.py` / `cosmos_validation.py` (statistics),
`cosmos_hero.py` (headline figures), `orbital_sim.py` / `pygame_orbital_sim.py` (viewers),
`tests/` (the regression suite), the website and the lessons.

## The connection between parts (read this top-to-bottom)
1. **Tier A** states and proves the idea on the simplest case.
2. **Tier B** shows it is not a one-off (other dynamics, with an honest validity envelope).
3. **Tier C** shows it is near-optimal and competitive with the strongest baselines — and points to the real industrial use (warm-starting heavy solvers).
4. **Tier D** shows it survives real-world complications (swarm, feedback, uncertainty).
5. **Tier E** makes all of the above reproducible, measurable, and teachable.

Each tier **depends only on the ones above it**, so any tier can be lifted into its own repo/paper by taking Tier A + that tier.

## Note on physical file layout
The modules are intentionally kept as a **flat, importable package** (`cosmos.*`) so the
`python -m cosmos.<name>` commands, the tests, and the console entry point stay stable. The
*logical* structure above is the one that matters for reading, extending, and splitting the
work — it does not require moving files and risking the import graph. If a future split into
sub-packages is wanted, it should be done tier by tier with the test suite green at each step.
