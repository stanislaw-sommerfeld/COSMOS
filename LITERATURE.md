# Where COSMOS sits in the literature

A short, honest survey of the fields COSMOS touches, and exactly what is (and is not) new here. Sources are recent and linked; claims about COSMOS are reproduced by scripts in this repository. *Content paraphrased from the cited works for licensing compliance.*

COSMOS lives at the intersection of two communities that rarely cite each other: **robotics trajectory optimization** (CHOMP and its covariant-gradient descendants) and **spacecraft guidance** (optimal control and convex methods for relative orbital motion). Its contribution is the bridge — putting the orbital dynamics *inside* the robotics planner's metric.

---

## 1. Robotics: CHOMP and covariant / metric-based trajectory optimization

**CHOMP** (Ratliff et al., ICRA 2009; Zucker et al., IJRR 2013) introduced the idea COSMOS builds on: refine a trajectory by *covariant* (metric-preconditioned) gradient descent of a functional trading off smoothness against obstacle cost. The covariant step is what makes it converge from poor initial paths and optimize higher-order dynamics ([ICRA 2009](https://publications.ri.cmu.edu/storage/publications/pub_files/2009/5/icra09-chomp.pdf), [IJRR 2013](https://www.ri.cmu.edu/pub_files/2013/5/CHOMP_IJRR.pdf)).

Two lines of descendants are directly relevant:

- **Constrained CHOMP** (Dragan et al., ICRA 2011) extends CHOMP to trajectory-wide constraints by taking unconstrained steps and then *projecting onto the constraints* — the same "step-then-project" structure COSMOS uses for keep-outs ([CMU ICRA 2011](https://www.ri.cmu.edu/pub_files/2011/5/icra2011_cam.pdf)). COSMOS's contribution over this is that its projection is **Riemannian in the fuel metric** $B^\top B$, not Euclidean, which is what cuts the safety premium from 15× to 1.69×.

- **GPMP / GPMP2** (Mukadam, Dong, Boots et al.) recast continuous-time planning as probabilistic inference on a Gaussian-process trajectory, reporting several-times speedups over prior optimizers while staying robust, and an incremental replanning variant ([GPMP2, arXiv 1707.07383](https://arxiv.org/abs/1707.07383v1)); it has been extended to multi-robot *formations* ([arXiv 2010.13148](https://arxiv.org/pdf/2010.13148v1)). CHOMP is still an active base for fleet-level and rolling-horizon planners ([rolling-CHOMP, MDPI Robotics 2025](https://www.mdpi.com/2218-6581/15/10/189)).

**What is new in COSMOS vs this line.** All of the above choose a metric for *smoothness* (an acceleration or GP prior) that is **agnostic to the system's free dynamics**. COSMOS replaces that metric with one derived from the *actual dynamics*, $B = D_2 - G$, so "smoothness" becomes "control effort / fuel". The robotics planners have no notion of a drift field that supplies motion for free; COSMOS's whole point is to exploit it.

---

## 2. Spacecraft guidance: optimal relative-motion trajectories

On the astrodynamics side the relevant baseline is **optimal control under Clohessy–Wiltshire (CW / HCW) dynamics**, which COSMOS also uses.

- **Analytic / structural optima.** The minimum-energy CW transfer has a closed form via the controllability Gramian (Bryson & Ho) — COSMOS uses exactly this as its ground truth (it matches it to 1.00×). For the *minimum-fuel* (L1) problem recent work characterizes the bang-off-bang switching structure: every target reachable in one orbit has a fixed-time minimum-fuel control with a bounded number of switches ([arXiv 2611.19406](https://arxiv.org/html/2611.19406v1)). COSMOS deliberately optimizes the smooth L2 control energy (which gives the metric, preconditioner and closed-form optimum) and *reports* the realized L1 Δv — the continuous low-thrust regime, which recent low-thrust CW initial-guess work also targets ([arXiv 2401.09969](https://arxiv.org/abs/2401.09969)).

- **Sampling- and learning-based guidance.** Propellant-optimized sampling-based planners exist for near-circular orbits ([arXiv 1601.00042](https://arxiv.org/pdf/1601.00042.pdf)), and learning-based methods pair control-Lyapunov functions with supervised learning for certifiably stable, fuel-/time-optimal CW rendezvous ([arXiv 2501.01096](https://arxiv.org/pdf/2501.01096)).

- **The J2 / eccentricity gap.** A known limitation of HCW is that it assumes a circular, unperturbed orbit; zonal-harmonic (J2) perturbations degrade formations designed on the HCW model ([MDPI Appl. Sci. 2023](https://www.mdpi.com/2076-3417/13/8/4969)). COSMOS addresses this honestly: its validity map shows J2 is negligible at LEO over short transfers, while its **time-varying (Tschauner–Hempel) metric** for *eccentric* references is where choosing the right dynamics genuinely pays (up to ~16–19% Δv in our runs).

**What is new in COSMOS vs this line.** Classical CW optimal control gives the unconstrained optimum but has **no native handling of non-convex keep-outs or coupled multi-agent avoidance** — precisely the cases where COSMOS's iterative covariant planner is needed. COSMOS reuses the analytic optimum only as a *benchmark*.

---

## 3. The dominant modern baseline: convex / sequential-convex methods

The current state of the art for constrained aerospace trajectory generation is **convex optimization**: lossless convexification (LCvx) and sequential convex programming (SCvx, GuSTO), surveyed in Malyuta et al.'s tutorial ([arXiv 2106.09125](https://arxiv.org/pdf/2106.09125.pdf)) and the broader review of the last decade of space-vehicle trajectory optimization ([arXiv 2108.02335](https://arxiv.org/html/2108.02335)). These power everything from powered-descent landing to rendezvous, increasingly in real time — e.g. CW rendezvous with keep-out zones solved by factorization-free SCP with a first-order conic solver ([AAS 24-162 / arXiv 2402.04561](https://arxiv.org/pdf/2402.04561)), online SCP for lunar landing ([arXiv 2607.02750](https://arxiv.org/html/2607.02750v1)), and multimode SCP with automatic differentiation ([arXiv 2511.19505](https://arxiv.org/html/2511.19505)).

**This is the baseline COSMOS is measured against — and now implemented, not just cited.** The repo's `cosmos_benchmark` compares COSMOS both to a general-purpose sequential-QP solver (SLSQP) and to a proper **SCvx loop** (`solve_scvx`: linearize the keep-out, solve the convex subproblem in a trust region, adapt the trust region). On the same non-convex keep-out problem COSMOS's trust-region solver is ~7× faster and strictly feasible, while the SCvx linearization cuts the keep-out corner without careful constraint tightening. Honest finding: where the SQP converges, COSMOS matches its optimum to <1% in Δv while staying collision-free, and it scales far better (15–18× faster at larger horizons, staying feasible where the SQP exhausts its budget) because the metric already encodes the dynamics, so each covariant step is a fixed structured solve rather than a growing dense factorization. COSMOS is *not* claimed to beat mature SCP implementations in generality — those handle rich constraint sets (SOCP, state-triggered constraints) COSMOS does not. Its selling point is a **simple, fast, metric-structured** planner that is near-optimal on the fuel objective.

---

## 4. Honest positioning — what COSMOS is and is not

**Genuinely novel (to the best of this survey):**
- Using the *linearized relative orbital dynamics* as the CHOMP smoothness metric ($A^\top A \to B^\top B$, $B=D_2-G$), making a robotics planner fuel-aware.
- A **Riemannian keep-out projection in that fuel metric** (vs the standard Euclidean projection of constrained CHOMP), with a closed form reused for inter-agent and chance constraints.
- An explicit, validated **regime/validity map** for when the dynamics-aware metric pays (eccentricity × amplitude), plus the time-varying (Tschauner–Hempel) generalization.

**Not new / deliberately borrowed:**
- The covariant-descent machinery (CHOMP), the CW/Gramian optimum (classical optimal control), and the step-then-project idea for constraints (constrained CHOMP).
- COSMOS does not compete with production SCP/convex guidance on constraint richness or formal guarantees; it is a lighter, structure-exploiting planner.

**Clear limitations (stated, not hidden):**
- Linear relative dynamics (CW / TH); large-amplitude or strongly perturbed regimes break the linearization (documented in the validity map).
- L2 control-energy objective (realized L1 Δv reported); soft/sphere obstacle models; per-waypoint constraint linearization.

### Key references
1. Ratliff, Zucker, Bagnell, Srinivasa — *CHOMP: Gradient optimization techniques for efficient motion planning.* ICRA 2009.
2. Zucker et al. — *CHOMP: Covariant Hamiltonian Optimization for Motion Planning.* IJRR 2013.
3. Dragan, Ratliff, Srinivasa — *Manipulation planning with goal sets using constrained trajectory optimization.* ICRA 2011.
4. Mukadam, Dong, Yan, Dellaert, Boots — *Continuous-time Gaussian Process Motion Planning via Probabilistic Inference (GPMP2).* arXiv 1707.07383.
5. Malyuta, Reynolds, Szmuk, Lew, Bonalli, Pavone, Açıkmeşe — *Convex Optimization for Trajectory Generation.* arXiv 2106.09125.
6. Malyuta et al. — *Advances in Trajectory Optimization for Space Vehicle Control.* arXiv 2108.02335.
7. *Spacecraft Rendezvous Guidance via Factorization-Free Sequential Convex Programming (PIPG).* AAS 24-162 / arXiv 2402.04561.
8. *Learning-Based Stable Optimal Guidance for Spacecraft Close-Proximity Operations.* arXiv 2501.01096.
9. Clohessy & Wiltshire (1960); Tschauner & Hempel (1965); Schweighart & Sedwick (2002) — relative-motion dynamics.

<sub>Compiled from a web search of recent literature; snippets were paraphrased for licensing compliance. Positioning claims about COSMOS are backed by the repository's reproducible scripts and the regression suite.</sub>
