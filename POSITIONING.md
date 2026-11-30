# COSMOS — honest positioning

Where this work genuinely stands against the **best available techniques** (not just recent
ones), what it is good for, and what it does not claim. Being explicit about this is what
makes the contribution defensible rather than oversold.

## The one-sentence claim (and nothing more)
> Without any convex solver — just a metric substitution and a closed-form preconditioner —
> COSMOS produces a near-optimal, collision-free relative trajectory on the core
> fuel-plus-keep-out problem at a fraction of the compute, with an **explicitly mapped domain
> of validity**.

It is an argument of **minimalism and structure**, not of absolute performance.

## Vs the best techniques, per goal
| If the goal is… | The best established technique | Does COSMOS beat it? |
|---|---|---|
| Global optimum, no obstacle | LQ / Pontryagin (controllability Gramian) | No — it **matches** it (1.00×). |
| Min-fuel (L1) with constraints, global optimum | **Lossless convexification (LCvx)** | No — COSMOS optimizes L2 and has no global guarantee with obstacles. |
| Rich constraints, non-convex, near real-time | **SCvx / GuSTO** (convergence proofs) | No — SCvx is more general; COSMOS is simpler and cheaper on the core case. |
| Optimal obstacle avoidance / geometric planning | **Graphs of Convex Sets (GCS)** | No — GCS gives global optimality for avoidance. |
| Formal closed-loop safety | **MPC + control barrier functions, funnels** | No — COSMOS offers no formal safety certificate. |
| **Smallest tool that suffices, + proof of when it suffices, at near-zero compute** | — | **This is COSMOS's niche.** |

COSMOS does not win on optimality, generality, or guarantees. It occupies a different point:
*cheapest adequate planner, with its validity made explicit.*

## Could a company actually use it? Yes — as a warm-start / initial-guess generator.
This is the industrially credible role, and it is a real need:

- Onboard convex/SCP guidance (rendezvous, powered descent) converges **faster and more
  reliably from a good feasible initial guess**; SCvx papers devote sections to initialization.
- COSMOS produces exactly that: a near-optimal, collision-free trajectory in near-closed form,
  **with no convex solver**, so it runs on a modest/space-qualified CPU or is called thousands
  of times in design-phase Monte Carlo.

## Does it save enough to reallocate effort to the hard parts? Yes — that's the strongest argument.
Two concrete economies:
- **Compute:** warm-starting SCvx cuts its iteration count (e.g. 2–3 instead of 10–15). In
  mission *design* (Monte Carlo over thousands of scenarios) this multiplies throughput; onboard,
  radiation-hardened processors are ~100× slower than a laptop, so a cheap near-optimal guess is
  worth a lot.
- **Budget reallocation:** being near-optimal at near-zero compute frees compute, engineering
  time, and onboard energy for the genuinely hard 20% — navigation, obstacle detection,
  fine contact control — rather than spending it re-deriving a transfer a cheap tool handles.

So the honest value proposition is a **systems-engineering** one: *the cheap, adequate building
block that lets you concentrate resources where the real difficulty is.*

## Publishability (honest)
- **Preprint (arXiv), single author, no lab:** yes, fully. It timestamps the idea and is the
  right venue for "a minimal dynamics-structured planner + its validity envelope." Frame it
  citing LCvx/SCvx/GCS as superior in generality/optimality.
- **Workshop / poster (IROS/ICRA workshops, student AAS/AIAA):** realistic.
- **Top-tier conference (ICRA, RSS, CDC, AIAA SciTech, AAS), solo, as-is:** difficult — not for
  prestige reasons but because reviewers expect high-fidelity validation and a sharper novelty
  lock than "known pieces, well combined." The path up is **better validation** (real
  propagator, full J2, hardware-in-the-loop), not more features.

### A note on publishing alone
Publishing without a lab is allowed and historically normal (Einstein's 1905 papers were
written outside academia). Peer review is often anonymous (double-blind in much of robotics/ML,
single-blind in much of aerospace), so the obstacle is **not** a missing prestigious name or
affiliation — blind review hides that anyway. The obstacle is the **rigor of the content**,
which a reviewer judges regardless of who you are: exhaustive baselines and high-fidelity
validation. A lab helps not by lending a name but by providing the **expertise and resources**
to produce that rigor. You can reach it solo; it is simply more work (chiefly better validation
— a real propagator, full J2, hardware-in-the-loop). A preprint needs none of this gatekeeping;
a top venue effectively does.

## The fidelity ladder — a maturity roadmap
"The path up is better validation" deserves a concrete map. Guidance work is judged less by the
algorithm alone than by **the fidelity of the model it was validated against**. Borrowing the
spirit of NASA's Technology Readiness Levels, here is the ladder COSMOS climbs — each rung keeps
the same core idea (*the smoothness metric is the dynamics*) but tests it against a harder, more
realistic model. Stating the rungs is a strength: it tells a reader exactly how far the evidence
currently reaches and what the next credible step is.

| Rung | Model it is validated against | What it proves | COSMOS today |
|---|---|---|---|
| **1 — Normalized** | Dimensionless linear CW dynamics (characteristic length/time = 1) | The *mathematics* is correct: the metric substitution and preconditioner behave as derived | ✅ Fully covered — core result, 22 tests, statistical sweep (≈42 % ± 5 % Δv) |
| **2 — SI / physical units** | Same linear CW dynamics, real SI quantities (metres, seconds, m/s) | The result is **dimensionally real** and the Δv numbers are engineering-meaningful (≈1.1 m/s rendezvous) | ✅ Covered by `cosmos_mission` |
| **3 — Nonlinear relative dynamics** | Full two-body relative motion (not the linearized CW approximation) | The trajectory survives when the *linearization error* is removed — larger separations, longer horizons | 🔜 Next credible step |
| **4 — High-fidelity perturbations** | Validated propagator with J2 (and drag), realistic gravity field | It holds against the dominant orbital perturbations a real mission feels | 🔜 Roadmap |
| **5 — Hardware / processor in the loop** | Flight-like processor, sensor/actuator timing, navigation error | It runs within onboard compute and timing budgets, closed-loop, with imperfect state knowledge | 🔜 Roadmap |

**Where COSMOS stands:** solidly on rungs 1–2. The `cosmos_mission` module climbed rung 1 → 2 by
attaching SI units; it did **not** raise physical fidelity (it is still the linear CW model, now
in real units). Rungs 3–5 are exactly what separates a sound preprint from a top-venue paper, and
each is a self-contained, fundable piece of future work rather than a flaw.

This framing is deliberately a **roadmap, not a confession**. A result validated at rung 2 is a
legitimate result at rung 2; naming the higher rungs calibrates the claim and shows the path
forward, which is what a careful reader and a reviewer both want to see.
