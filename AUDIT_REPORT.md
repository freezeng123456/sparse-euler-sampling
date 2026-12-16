# Code & Mathematical Proof Audit — `sparse-euler-sampling`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** SISC (Primary), JCP (Secondary)  
**Overall Verdict:** **SISC High-Potential Seed (Not Yet Ready — Major Experimental & Positioning Work Required)**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 46 files): **PASS**
- `python3 verify_results.py`: **PASS** — reproduces all 12 recorded ratios across `Revolve`, `Creases`, `Orbit` at $N \in \{2048, 2^{22}, 2^{28}, 2^{36}\}$ (wall-time speedups `27.44x`, `24.81x`, `19.85x` at $N=2^{36}$, but `0.063x`, `0.056x`, `0.040x` at $N=2048$).

## 2. Mathematical Proof Audit (`outputs/SparseDates/discrete.md`)
- **Strengths:** The discrete Euler endpoint proof is clean and self-contained. In §1–§3, the Dirichlet(1, 1/2, ..., 1/2) gap sampling with ceiling rounding $m_i = \lceil M s_i \rceil$ preserves $M\sqrt{s_i} h_{m_i} \le \beta$, and §6 explicitly tracks dimension dependence ($a = 1/(d+2)$, $\gamma = \beta\sqrt{d}$), yielding $O(1+\gamma^2)$ drift calls and $O(d(1+\gamma^2))$ arithmetic—avoiding silent exponential dimension blowup at fixed $\gamma$.
- **Key Gaps & SISC Referee Risks:**
  1. **Discrete Euler vs. Continuous SDE Priority:** The theorem targets the exact law of an ultra-fine discrete Euler chain ($N = 2^{36}$) rather than the continuous SDE. Against Blanchet, Jin & Liu (Oct 2026, `arXiv:2610.11330`), which already provides minimax-optimal exact simulation of continuous multivariate diffusions and bridges with finite expected cost, the paper must clearly justify *when* sampling a discrete Euler chain is preferable (e.g., degenerate/non-elliptic drifts, specific discrete Markov chains, or superior constants).
  2. **Ideal Arithmetic vs. Binary64:** The proof assumes exact arithmetic with indices up to $M$ and exact Dirichlet/Gaussian draws; `rebuilt.py` enforces $N \le 2^{52}$ and guards `eps > 2**-52` in `_decide`, meaning the doubling factory breaks down in binary64 once $\gamma$ or $|z|$ gets moderately large.

## 3. Code & Numerical Experiment Audit (`outputs/SparseReplication/rebuilt.py`)
- **Hard-coded Prototype Constraints:** `_point` restricts dimension strictly to $d=3$; `_TICKS = 2048` is fixed regardless of requested dates; `0 <= L <= 2` is hard-coded; `setup(b, L, H, N, dates)` accepts an unused `H` argument.
- **Overhead & Baseline Fairness:** At $N = 2^{36}$, call reduction is ~117–155× while wall-time speedup is only ~20–27× (5–7× per-call overhead). At $N = 2048$, the sampler is **16–25× slower** than the reflection control. Moreover, the 3 test fields (`Revolve`, `Creases`, `Orbit`) are low-dimensional synthetic drifts; no comparison against published exact-simulation or MLMC code is included.

## 4. Actionable Recommendations Before SISC Submission
1. Generalize `rebuilt.py` beyond $d=3$, $L \le 2$, and fixed `_TICKS=2048` (adaptive macro-blocking per §6).
2. Benchmark head-to-head against continuous exact simulation (Blanchet–Jin–Liu / Fearnhead–Papaspiliopoulos–Roberts) and MLMC on higher-dimensional ($d=10\text{–}50$) scientific SDEs.
3. Clarify the exact baseline algorithm in `leap.py` so referees immediately see why reflection calls are ~55k rather than $2^{36}$.
