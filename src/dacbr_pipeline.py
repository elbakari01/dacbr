# -*- coding: utf-8 -*-
"""
dacbr33_pipeline.py  --  DA-CBR submission run (paper draft "Dispersion-adaptive
concave bridge--ridge estimation for high-dimensional negative binomial regression")
=====================================================================================

Dispersion-Adaptive Concave Bridge-Ridge (DA-CBR) estimation for high-dimensional
NB2 count regression: Monte Carlo study (full mode) followed by the Barro Colorado
Island (BCI) application, with every table and figure used in the paper draft.

-------------------------------------------------------------------------------------
QUICK START IN JUPYTER (Windows, macOS or Linux)
-------------------------------------------------------------------------------------
1. Put these two files in ONE folder (for example C:/Users/<you>/Dacbr33):
       dacbr33_pipeline.py
       bci_counts_processed.csv      (your BCI count table, one row per plot)
2. Open a notebook in that folder and run ONE cell:

       import os, sys
       os.chdir(r"C:/Users/<you>/Dacbr33")      # the folder above
       sys.path.insert(0, os.getcwd())
       import dacbr33_pipeline as dp
       out = dp.main()                          # full simulation, then BCI

   Importing the file as a module (instead of pasting it into a cell) is what
   lets the parallel worker processes start cleanly on Windows.
3. Optional before step 2: a 2-5 minute smoke test in a separate folder
       out = dp.main(dp.smoke_config())

-------------------------------------------------------------------------------------
RESUMING AFTER A KERNEL RESTART, CRASH, SLEEP OR POWER CUT
-------------------------------------------------------------------------------------
Just run the same cell again. Nothing has to be edited.
  * Simulation: every finished generator-by-replication task is written at once
    to result_dacbr33/sim_checkpoints/ (one small file per task, written
    atomically). A restart reloads them and runs only the remaining tasks.
    At most the tasks that were running at the moment of the restart are lost.
  * BCI: every finished (split, method) fit is written to
    result_dacbr33/real_checkpoints/. A restart refits only the missing ones.
  * Once a stage is complete its final tables (simulation_raw.csv,
    real_BCI_raw.csv, real_BCI_predictions.csv) are reused directly.
  * Checkpoints carry a fingerprint of the design (grids, seeds, methods, data
    file hash). If you change any of these, old checkpoints are ignored
    automatically instead of being mixed with new fits.
  * To force a completely fresh run, delete the output folder, or set
    CONFIG["simulation_mode"] = "fresh" and CONFIG["reuse_real_results"] = False.
  * Progress lines show tasks done, elapsed time and ETA. To stop safely,
    use Kernel -> Interrupt (or restart); finished tasks are already saved.

-------------------------------------------------------------------------------------
WHAT CHANGED RELATIVE TO DACBR32 (all follow the paper draft's limitations list)
-------------------------------------------------------------------------------------
  1. B = 100 replications in EVERY one of the 26 base cells (was 40 off-core).
  2. DA-CBR alpha grid extended below its old lower edge: {0.1, 0.3, 0.5, 0.7, 0.9}
     (alpha = 0.3 was selected in 42% of DACBR32 fits).
  3. High-signal arm (coefficient magnitudes x 2) for the Poisson and NB2
     generators at every rho and phi, B = 100. Base cells run first, so a
     partially finished run already contains the complete base design.
  4. Comparator reuse (optional, large time saving): the five comparators
     (MCP+ridge, SCAD+ridge, lasso, elastic net, ridge) and their grids are
     unchanged. Point CONFIG["reuse_comparators_from"] at a DACBR31/32
     simulation_raw.csv and their rows are reused for every task whose data
     seed matches exactly; DA-CBR is refit on those tasks with the new alpha
     grid. Rows whose seed does not match are never reused.
  5. Per-task simulation checkpoints and per-(split, method) BCI checkpoints.
  6. BCI parallelism over (split x method) pairs instead of splits only
     (better load balance; identical fits).
  7. BCI data are re-processed from the count table you supply: identifier
     column normalised, integer/non-negative checks, response removed from the
     predictors, all-zero and constant species dropped, then the fixed log1p
     transform. Centring and scaling are learned inside each training split only.
     The cleaned table and a JSON report are written to the output folder.
  8. Paper outputs: result_dacbr33/paper/ holds the figures of the draft
     (PDF and PNG) and CSV tables with every number quoted in the text.

Changes that answer the manuscript review (October 2026)
  9. Initialisation is recorded exactly: every DA-CBR fit (all CV candidates
     and the final fit) starts from the NB2 ridge pivot (intercept, coefficients,
     dispersion); there are no lambda1-path warm starts and no restarts. This
     is written to run_config.json and to the 'initialization' column.
 10. Full local-minimality certificate (cert_* columns): finite-difference
     Hessian in (intercept, beta_A, log phi) with inactive coefficients at zero,
     positive beta block and Schur complement (stable between two step sizes),
     analytic stationarity, strict inactive KKT inequality, interior phi.
     Every non-certified fit gets an explicit reason (empty active set,
     phi at a bound, active set too large for n, unstable differences, ...).
     The older intercept-frozen diagnostic is kept as schur_* (conditional).
 11. BCI tuning protocol: grids are expanded INSIDE each outer training sample
     (nested): inner CV on the pre-specified grid; if the selected value is on
     an edge, that axis is extended and inner CV is rerun (<= 2 rounds). The
     outer test set never informs the grid. The first-round fits on the
     pre-specified grid are kept as a sensitivity analysis
     (real_BCI_initial_*.csv, paper/table_bci_grid_protocol_sensitivity.csv).
 12. Predictive calibration beyond the log1p slope: intercept and slope
     (pooled and split-averaged), count-scale slope, total predicted/observed
     ratio, randomized PIT under NB2(mu_hat, phi_hat) with KS distance, and
     coverage of central 80%/90% NB2 predictive intervals.
 13. Support refit: design rank, identifiability, convergence and support size
     are recorded per split; non-identifiable refits are flagged and a separate
     test table uses identifiable splits only.
 14. Inference: setting-level paired mean differences with 95% intervals and a
     design-weighted average of setting means with a stratified SE (no
     symmetry assumption, no 'best comparator' sign test). BCI corrected
     resampled t now reports 95% intervals and is labelled approximate.
 15. Ablation on the six NB2 settings (same seeds, B = 100): DA-CBR with
     alpha = 1 (adaptive lasso + ridge, same pivot/weights/ridge/dispersion
     profiling) and DA-CBR with unit weights. This isolates the contribution
     of bridge concavity and of adaptive weighting to dispersion error.

Estimator, generators, comparator definitions, CV, split seeds and the BCI split
protocol (20 random 38/12 splits, seeds 20260729 + 7919k) are unchanged.

-------------------------------------------------------------------------------------
RUN TIME
-------------------------------------------------------------------------------------
Measured on the DACBR32 run, one base task costs about 460 core-seconds
(DA-CBR ~110 s, MCP+ridge ~165 s, SCAD+ridge ~155 s); the wider alpha grid adds
about 25% to DA-CBR. Approximate wall-clock totals:
    simulation (3,400 tasks)        ~ 60 h on 8 cores, ~ 30 h on 16 cores
    with comparator reuse           ~ 13 h less on 8 cores
    ablation (600 tasks)            ~ 3-4 h on 8 cores
    BCI (20 splits x 6 methods)     ~ 2-4 h on 8 cores
Base cells run first, then the high-signal arm, then the ablation, then BCI.
The run is resumable at any point (see above).
=====================================================================================
"""

from __future__ import annotations

# --- pin numeric-library thread pools BEFORE importing numpy -----------------
import os
import pickle
import hashlib
from contextlib import nullcontext

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    # One numerical thread per loky worker avoids BLAS/Numba oversubscription.
    # This is an execution setting only; it does not change fitted values.
    os.environ[_v] = "1"

# Shared numba cache directory so loky worker processes load the compiled @njit
# kernels from disk instead of each recompiling on its first task.
_cache_base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_cache_base, ".numba_cache"))

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
try:
    from joblib import effective_n_jobs
except ImportError:  # pragma: no cover
    def effective_n_jobs(n_jobs):
        return (os.cpu_count() or 1) if n_jobs is None or n_jobs == -1 else int(n_jobs)
try:
    from joblib.externals.loky.process_executor import BrokenProcessPool
except ImportError:  # pragma: no cover - only very old joblib versions
    class BrokenProcessPool(Exception):
        pass
from numba import njit
try:
    from numba import set_num_threads as _numba_set_num_threads
except ImportError:  # pragma: no cover - older Numba
    _numba_set_num_threads = None
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # optional; environment variables still apply in fresh processes
    threadpool_limits = None
from scipy import stats

import matplotlib
matplotlib.use("Agg")  # headless: never try to open a GUI window
import matplotlib.pyplot as plt
import matplotlib.ticker

# --- publication-style matplotlib defaults (applies to every figure) -------
plt.rcParams.update({
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 8,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.7,
})


# =======================================================================
# SECTION 1 -- Numba-jitted numerical kernels
# =======================================================================
_ETA_MAX = 30.0
_MU_MIN = 1e-8
_MU_MAX = 1e8

# Real-data tuning/validation defaults.  These are defined before the CV
# function declarations because they are used as default argument values.
REAL_LAMBDA1_LOG10_RANGE = (2.0, -5.0)   # 100 ... 1e-5, descending; expanded after BCI boundary hits
REAL_LAMBDA2_LOG10_RANGE = (-7.0, 5.0)  # 1e-7 ... 1e5; expanded after BCI boundary hits
DEFAULT_PREDICTION_CAP_FACTOR = 50.0


@njit(cache=True, fastmath=True)
def soft_threshold(x: float, t: float) -> float:
    """Proximal operator of t*|.| at x: sign(x) * max(|x| - t, 0)."""
    if x > t:
        return x - t
    elif x < -t:
        return x + t
    else:
        return 0.0


@njit(cache=True, fastmath=True)
def linear_predictor(intercept, beta, X):
    return intercept + X @ beta


@njit(cache=True, fastmath=True)
def mu_from_eta(eta):
    """log link: mu = exp(eta), clipped for numerical safety."""
    n = eta.shape[0]
    mu = np.empty(n, dtype=np.float64)
    for i in range(n):
        e = eta[i]
        if e > _ETA_MAX:
            e = _ETA_MAX
        elif e < -_ETA_MAX:
            e = -_ETA_MAX
        m = np.exp(e)
        if m < _MU_MIN:
            m = _MU_MIN
        elif m > _MU_MAX:
            m = _MU_MAX
        mu[i] = m
    return mu


@njit(cache=True, fastmath=True)
def nb2_irls_weights(y, mu, phi):
    """NB2 IRLS weights W_i = mu_i/(1+phi*mu_i) and resid_over_mu = (y-mu)/mu.
    phi = 0 reduces exactly to the Poisson IRLS system (W_i = mu_i)."""
    n = y.shape[0]
    W = np.empty(n, dtype=np.float64)
    resid_over_mu = np.empty(n, dtype=np.float64)
    for i in range(n):
        m = mu[i]
        W[i] = m / (1.0 + phi * m)
        resid_over_mu[i] = (y[i] - m) / m
    return W, resid_over_mu


@njit(cache=True, fastmath=True)
def _lgamma(x):
    return math.lgamma(x)


@njit(cache=True, fastmath=True)
def nb2_negloglik(y, mu, phi):
    """Average NB2 negative log-likelihood; phi <= 0 -> exact Poisson NLL."""
    n = y.shape[0]
    total = 0.0
    if phi <= 1e-12:
        for i in range(n):
            m = mu[i]
            yi = y[i]
            total += m - yi * np.log(m) + _lgamma(yi + 1.0)
        return total / n

    r = 1.0 / phi
    for i in range(n):
        m = mu[i]
        yi = y[i]
        ll = (
            _lgamma(yi + r)
            - _lgamma(r)
            - _lgamma(yi + 1.0)
            + r * np.log(r)
            - (r + yi) * np.log(r + m)
            + yi * np.log(m)
        )
        total += -ll
    return total / n


@njit(cache=True, fastmath=True)
def score_screen(X, W, resid):
    """Active-set screening statistic s_j = (1/n) sum_i W_i X_ij resid_i."""
    n, p = X.shape
    s = np.empty(p, dtype=np.float64)
    for j in range(p):
        acc = 0.0
        for i in range(n):
            acc += W[i] * X[i, j] * resid[i]
        s[j] = acc / n
    return s


@njit(cache=True, fastmath=True)
def weighted_cd_solver(
    X, W, z, a, lambda2, beta0_init, beta_init,
    max_iter=1000, tol=1e-7, active_set_freq=10,
):
    """Coordinate descent for the weighted penalized least-squares surrogate."""
    n, p = X.shape
    beta0 = beta0_init
    beta = beta_init.copy()

    col_ss = np.empty(p, dtype=np.float64)
    for j in range(p):
        acc = 0.0
        for i in range(n):
            acc += W[i] * X[i, j] * X[i, j]
        col_ss[j] = acc / n

    sumW = 0.0
    for i in range(n):
        sumW += W[i]

    resid = np.empty(n, dtype=np.float64)
    for i in range(n):
        pred = beta0
        for j in range(p):
            pred += X[i, j] * beta[j]
        resid[i] = z[i] - pred

    active = np.zeros(p, dtype=np.bool_)
    for j in range(p):
        active[j] = beta[j] != 0.0

    converged = False
    it = 0
    for outer in range(max_iter):
        it = outer + 1

        if outer % active_set_freq == 0:
            s = score_screen(X, W, resid)
            for j in range(p):
                if abs(s[j]) > a[j] or active[j]:
                    active[j] = True

        max_change = 0.0

        wr = 0.0
        for i in range(n):
            wr += W[i] * (resid[i] + beta0)
        new_beta0 = wr / sumW if sumW > 0.0 else 0.0
        delta0 = new_beta0 - beta0
        if delta0 != 0.0:
            for i in range(n):
                resid[i] -= delta0
        beta0 = new_beta0
        if abs(delta0) > max_change:
            max_change = abs(delta0)

        for j in range(p):
            if not active[j]:
                continue
            bj_old = beta[j]
            num = 0.0
            for i in range(n):
                num += W[i] * X[i, j] * (resid[i] + X[i, j] * bj_old)
            num /= n
            denom = col_ss[j] + lambda2
            bj_new = soft_threshold(num, a[j]) / denom if denom > 0.0 else 0.0

            delta = bj_new - bj_old
            if delta != 0.0:
                for i in range(n):
                    resid[i] -= X[i, j] * delta
                beta[j] = bj_new
                if bj_new == 0.0:
                    active[j] = False
                if abs(delta) > max_change:
                    max_change = abs(delta)

        if max_change < tol:
            converged = True
            break

    return beta0, beta, it, converged


# =======================================================================
# SECTION 2 -- Dispersion (phi) profiling
# =======================================================================
@njit(cache=True, fastmath=True)
def pearson_moment_phi(y, mu, phi_min, phi_max):
    """Closed-form truncated Pearson-moment dispersion estimator (initializer)."""
    n = y.shape[0]
    num = 0.0
    den = 0.0
    for i in range(n):
        r = y[i] - mu[i]
        num += r * r - mu[i]
        den += mu[i] * mu[i]
    phi = num / den if den > 1e-12 else phi_min
    if phi < phi_min:
        phi = phi_min
    elif phi > phi_max:
        phi = phi_max
    return phi


@njit(cache=True, fastmath=True)
def profile_phi(y, mu, phi_min, phi_max, tol=1e-6, max_iter=100):
    """Golden-section search for argmin_phi NB2 negative log-likelihood(y, mu, phi).

    Stopping rule uses a RELATIVE interval width, so the tolerance is
    meaningful across the whole [phi_min, phi_max] range (an absolute width
    of 1e-6 is very tight near phi_min but coarse near phi_max)."""
    invphi = 0.6180339887498949  # 1 / golden ratio
    a = phi_min
    b = phi_max
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc = nb2_negloglik(y, mu, c)
    fd = nb2_negloglik(y, mu, d)
    for _ in range(max_iter):
        if abs(b - a) < tol * max(a, 1e-8):
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - invphi * (b - a)
            fc = nb2_negloglik(y, mu, c)
        else:
            a = c
            c = d
            fc = fd
            d = a + invphi * (b - a)
            fd = nb2_negloglik(y, mu, d)
    return 0.5 * (a + b)


# =======================================================================
# SECTION 3 -- Core fitting algorithms
# =======================================================================
@dataclass
class FitResult:
    intercept: float
    coef: np.ndarray
    phi: float
    n_iter: int
    converged: bool
    objective_trace: list = field(default_factory=list)
    stationarity_residual: float = np.nan
    curvature_margin: float = np.nan
    phi_trace: list = field(default_factory=list)
    active_trace: list = field(default_factory=list)
    schur_margin: float = np.nan
    hbb_margin: float = np.nan
    schur_testable: bool = False
    schur_reason: str = "not_requested"
    curvature_reason: str = "not_requested"
    tuning_at_endpoint: bool = False
    tuning_endpoints: list = field(default_factory=list)
    backtrack_count: int = 0
    family: str = "nb2"
    penalty: str = "bridge"
    alpha: Optional[float] = None
    lambda1: float = 0.0
    lambda2: float = 0.0
    bridge_eps: float = 0.0

    @property
    def n_active(self) -> int:
        return int(np.sum(self.coef != 0.0))

    def predict(self, X: np.ndarray, offset: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict means, adding a fixed log-exposure/library-size offset."""
        eta = self.intercept + X @ self.coef
        if offset is not None:
            eta = eta + np.asarray(offset, dtype=float)
        return mu_from_eta(eta)


def _bridge_penalty_value(beta, w, alpha, lambda1, eps=0.0):
    """Epsilon-smoothed adaptive Bridge penalty.

    The subtraction of eps**alpha makes the penalty zero at beta=0 while
    retaining a finite derivative at the origin. The same expression is used
    by the objective, LLA weights, and diagnostics.
    """
    t = np.abs(np.asarray(beta, dtype=float)) + float(eps)
    return lambda1 * float(np.sum(w * (t ** alpha - float(eps) ** alpha)))


def _lasso_penalty_value(beta, lambda1):
    return lambda1 * float(np.sum(np.abs(beta)))


def _bridge_weight_fn(w, alpha, eps):
    """Derivative weights for the epsilon-smoothed Bridge criterion."""
    eps = float(eps)
    if eps <= 0.0:
        raise ValueError("bridge eps must be positive for a finite derivative at zero")

    def fn(beta, lambda1):
        return (lambda1 * w * alpha *
                (np.abs(np.asarray(beta, dtype=float)) + eps) ** (alpha - 1.0))
    return fn


def _fit_irls_cd(
    X, y, *, weight_fn, penalty_value_fn, lambda1, lambda2, phi_min, phi_max,
    phi_fixed=None, beta0_init=0.0, beta_init=None, phi_init=None,
    max_outer=200, tol=1e-6, backtrack_max=20, cd_max_iter=400, cd_tol=1e-6,
    record_trace=True, compute_stationarity=True, offset=None,
) -> FitResult:
    n, p = X.shape
    offset = np.zeros(n, dtype=float) if offset is None else np.asarray(offset, dtype=float)
    if offset.shape != (n,) or not np.isfinite(offset).all():
        raise ValueError("offset must be a finite vector with one value per observation")
    beta = np.zeros(p) if beta_init is None else beta_init.copy()
    beta0 = beta0_init

    poisson_mode = phi_fixed == 0.0
    if phi_fixed is not None:
        phi = phi_fixed
    else:
        eta0 = linear_predictor(beta0, beta, X) + offset
        mu0 = mu_from_eta(eta0)
        phi = phi_init if phi_init is not None else pearson_moment_phi(y, mu0, phi_min, phi_max)

    eta = linear_predictor(beta0, beta, X) + offset
    mu = mu_from_eta(eta)
    obj = nb2_negloglik(y, mu, phi) + penalty_value_fn(beta, lambda1) + 0.5 * lambda2 * float(beta @ beta)

    trace = [float(obj)] if record_trace else []
    phi_trace = [float(phi)] if record_trace else []
    active_trace = [int(np.count_nonzero(beta))] if record_trace else []
    backtrack_count = 0
    converged = False
    outer_it = 0

    for outer in range(max_outer):
        outer_it = outer + 1
        beta0_prev, beta_prev, phi_prev, obj_prev = beta0, beta.copy(), phi, obj

        W, resid_over_mu = nb2_irls_weights(y, mu, phi)
        # The weighted least-squares solver has no offset parameter.  Remove
        # the fixed exposure term from its working response so the fitted
        # intercept and slopes solve for eta - offset.
        z = eta + resid_over_mu - offset

        a = weight_fn(beta, lambda1)

        new_beta0, new_beta, _, _ = weighted_cd_solver(
            X, W, z, a, lambda2, beta0, beta, max_iter=cd_max_iter, tol=cd_tol
        )

        step = 1.0
        for _bt in range(backtrack_max):
            cand_beta0 = beta0_prev + step * (new_beta0 - beta0_prev)
            cand_beta = beta_prev + step * (new_beta - beta_prev)
            cand_eta = linear_predictor(cand_beta0, cand_beta, X) + offset
            cand_mu = mu_from_eta(cand_eta)
            cand_obj = (
                nb2_negloglik(y, cand_mu, phi_prev)
                + penalty_value_fn(cand_beta, lambda1)
                + 0.5 * lambda2 * float(cand_beta @ cand_beta)
            )
            if cand_obj <= obj_prev + 1e-12:
                break
            step *= 0.5
            backtrack_count += 1
        else:
            cand_beta0, cand_beta, cand_mu, cand_obj = beta0_prev, beta_prev, mu, obj_prev

        beta0, beta = cand_beta0, cand_beta
        eta = linear_predictor(beta0, beta, X) + offset
        mu = mu_from_eta(eta)

        if phi_fixed is None:
            candidate_phi = profile_phi(y, mu, phi_min, phi_max)
            if nb2_negloglik(y, mu, candidate_phi) <= nb2_negloglik(y, mu, phi_prev):
                phi = candidate_phi
            else:
                phi = phi_prev

        obj = nb2_negloglik(y, mu, phi) + penalty_value_fn(beta, lambda1) + 0.5 * lambda2 * float(beta @ beta)
        if record_trace:
            trace.append(float(obj))
            phi_trace.append(float(phi))
            active_trace.append(int(np.count_nonzero(beta)))

        # Relative convergence criterion: coefficient change is scaled by the
        # largest |beta| so 'converged' means the same thing at p=300 as at
        # p=40 (an absolute tol mixes intercept/coefficient scales).
        coef_scale = max(1.0, float(np.max(np.abs(beta_prev))) if p else 1.0)
        coef_change = (max(abs(beta0 - beta0_prev),
                           float(np.max(np.abs(beta - beta_prev))) if p else 0.0)
                       / coef_scale)
        logphi_change = (0.0 if poisson_mode
                         else abs(np.log((phi + 1e-12) / (phi_prev + 1e-12))))
        if coef_change < tol and logphi_change < tol:
            converged = True
            break

    stat_res = (
        _stationarity_residual(X, y, beta0, beta, phi, lambda1, lambda2, weight_fn, offset)
        if compute_stationarity else np.nan
    )

    return FitResult(
        intercept=beta0, coef=beta, phi=phi, n_iter=outer_it, converged=converged,
        objective_trace=trace, phi_trace=phi_trace, active_trace=active_trace,
        stationarity_residual=stat_res, curvature_margin=np.nan,
        backtrack_count=backtrack_count, lambda1=lambda1, lambda2=lambda2,
    )


def _stationarity_residual(X, y, beta0, beta, phi, lambda1, lambda2, weight_fn, offset=None):
    """Maximum coefficient/intercept KKT residual for the implemented criterion.

    The previous diagnostic checked active coordinates only. This version also
    reports violations among inactive coordinates through the same finite
    derivative used by the epsilon-smoothed penalty.
    """
    eta = beta0 + X @ beta
    if offset is not None:
        eta = eta + np.asarray(offset, dtype=float)
    mu = mu_from_eta(eta)
    n = X.shape[0]
    score = (X.T @ ((mu - y) / (1.0 + phi * mu))) / n
    a = weight_fn(beta, lambda1)
    grad = score + lambda2 * beta + np.sign(beta) * a
    active = np.abs(beta) > 0.0
    active_residual = float(np.max(np.abs(grad[active]))) if np.any(active) else 0.0
    inactive_violation = (
        float(np.max(np.maximum(np.abs(score[~active]) - a[~active], 0.0)))
        if np.any(~active) else 0.0
    )
    intercept_residual = float(abs(np.mean((mu - y) / (1.0 + phi * mu))))
    return max(active_residual, inactive_violation, intercept_residual)


def _fit_irls_ridge_direct(X, y, lambda2, phi_min=1e-3, phi_max=50.0, phi_fixed=None,
                           max_outer=200, tol=1e-6, backtrack_max=20,
                           record_trace=True, offset=None):
    """Exact weighted-ridge IRLS via a direct linear solve per outer step.

    Ridge is convex with a unique minimizer, so a per-step normal-equation solve
    returns the same point the coordinate-descent path converges to, without
    sweeping coordinates. A backtracking safeguard on the original NB2 objective
    preserves the guaranteed-descent behaviour of the CD engine.
    """
    n, p = X.shape
    offset = np.zeros(n, dtype=float) if offset is None else np.asarray(offset, dtype=float)
    if offset.shape != (n,) or not np.isfinite(offset).all():
        raise ValueError("offset must be a finite vector with one value per observation")
    Xa = np.empty((n, p + 1))
    Xa[:, 0] = 1.0
    Xa[:, 1:] = X
    pen = np.zeros(p + 1)
    pen[1:] = lambda2
    bf = np.zeros(p + 1)
    phi = phi_fixed if phi_fixed is not None else pearson_moment_phi(y, mu_from_eta(Xa @ bf + offset), phi_min, phi_max)

    def _obj(bfull, ph):
        mu = mu_from_eta(Xa @ bfull + offset)
        return nb2_negloglik(y, mu, ph) + 0.5 * lambda2 * float(bfull[1:] @ bfull[1:])

    cur = _obj(bf, phi)
    trace = [cur] if record_trace else []
    phi_trace = [float(phi)] if record_trace else []
    n_iter = 0
    converged = False
    for outer in range(max_outer):
        n_iter = outer + 1
        eta = Xa @ bf + offset
        mu = mu_from_eta(eta)
        W = mu / (1.0 + phi * mu)
        z = eta + (y - mu) / np.maximum(mu, 1e-12) - offset
        if lambda2 > 1e-12:
            # Woodbury form: solve the p>>n ridge system through an n x n
            # kernel.  This keeps the high-dimensional real-data benchmark practical while
            # remaining algebraically identical to the weighted normal
            # equations with an unpenalized intercept.
            wsum = max(float(W.sum()), 1e-12)
            xbar = (W[:, None] * X).sum(axis=0) / wsum
            zbar = float(np.sum(W * z) / wsum)
            xc = X - xbar
            zc = z - zbar
            sw = np.sqrt(np.maximum(W, 0.0))
            U = xc * sw[:, None]
            v = zc * sw
            K = U @ U.T + (n * lambda2) * np.eye(n)
            try:
                beta_target = U.T @ np.linalg.solve(K, v)
            except np.linalg.LinAlgError:
                beta_target = U.T @ np.linalg.lstsq(K, v, rcond=None)[0]
            target = np.empty(p + 1)
            target[0] = zbar - float(xbar @ beta_target)
            target[1:] = beta_target
        else:
            A = (Xa * W[:, None]).T @ Xa / n
            A[np.diag_indices(p + 1)] += pen
            rhs = Xa.T @ (W * z) / n
            try:
                target = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                target = np.linalg.lstsq(A, rhs, rcond=None)[0]
        step = 1.0
        for _bt in range(backtrack_max):
            cand = bf + step * (target - bf)
            if _obj(cand, phi) <= cur + 1e-12:
                break
            step *= 0.5
        else:
            cand = bf
        change = float(np.max(np.abs(cand - bf)))
        bf = cand
        previous_phi = phi
        if phi_fixed is None:
            candidate_phi = profile_phi(y, mu_from_eta(Xa @ bf + offset), phi_min, phi_max)
            if _obj(bf, candidate_phi) <= _obj(bf, phi):
                phi = candidate_phi
        cur = _obj(bf, phi)
        if record_trace:
            trace.append(cur)
            phi_trace.append(float(phi))
        phi_change = 0.0 if phi_fixed is not None else abs(np.log(phi/previous_phi))
        if change < tol and phi_change < tol:
            converged = True
            break
    return bf[0], bf[1:].copy(), phi, n_iter, converged, trace, phi_trace


def fit_nb_ridge_pivot(X, y, lambda2_ridge, phi_min=1e-3, phi_max=50.0, **kwargs) -> FitResult:
    """NB2 ridge fit (a_j = 0 for all j), used as the adaptive-weight pivot."""
    b0, coef, phi, nit, conv, trace, phi_trace = _fit_irls_ridge_direct(
        X, y, lambda2_ridge, phi_min=phi_min, phi_max=phi_max, **kwargs)
    r = FitResult(intercept=b0, coef=coef, phi=phi, n_iter=nit, converged=conv,
                  objective_trace=trace, phi_trace=phi_trace)
    r.family = "nb2"
    r.penalty = "ridge"
    r.lambda2 = lambda2_ridge
    r.stationarity_residual = 0.0
    return r


def adaptive_weights(beta_pivot, delta=1e-3, gamma=1.0):
    """Adaptive Bridge weights, normalised to geometric mean 1.

    w_j = (|beta_pivot_j| + delta)^(-gamma), then divided by their geometric
    mean. Without this normalisation the penalty scale is tied to the absolute
    size of the pivot coefficients: on low-signal / low-count data the pivot
    coefficients are ~0.01-0.05, the raw weights blow up to 20-700, and the
    effective lambda1 is inflated 1-2 orders of magnitude, zeroing every
    coordinate at every lambda1 in the grid on low-signal count data.
    Normalising to GM(w)=1 keeps the *relative* adaptive structure but fixes the
    absolute scale, so a single lambda1 grid behaves consistently across the
    high-dimensional simulation and the low-signal real data.
    """
    w = (np.abs(beta_pivot) + delta) ** (-gamma)
    logw = np.log(w)
    return w / np.exp(logw.mean())


def fit_dacbr(X, y, alpha, lambda1, lambda2, weights, phi_min=1e-3, phi_max=50.0,
              eps=1e-6, beta0_init=0.0, beta_init=None, phi_init=None,
              **kwargs) -> FitResult:
    """Proposed estimator: concave Bridge (alpha in (0,1), adaptive weights) + ridge."""
    # alpha = 1 is admitted only for the ablation arm (adaptive lasso + ridge
    # with the same pivot, weights, ridge and dispersion profiling).
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1] (alpha=1: ablation only), got {alpha}")
    compute_curvature = bool(kwargs.pop("compute_curvature", True))

    w_fn = _bridge_weight_fn(weights, alpha, eps)
    pen_val_fn = lambda beta, lam1: _bridge_penalty_value(
        beta, weights, alpha, lam1, eps=eps)

    result = _fit_irls_cd(
        X, y, weight_fn=w_fn, penalty_value_fn=pen_val_fn, lambda1=lambda1, lambda2=lambda2,
        phi_min=phi_min, phi_max=phi_max, beta0_init=beta0_init, beta_init=beta_init,
        phi_init=phi_init, **kwargs,
    )
    result.penalty = "bridge"
    result.alpha = alpha
    result.bridge_eps = float(eps)

    if compute_curvature:
        result.curvature_margin, result.curvature_reason = observed_curvature_check(
            X, y, result, weights, offset=kwargs.get("offset"))
    else:
        result.curvature_margin, result.curvature_reason = np.nan, "not_requested"
    return result


def _mcp_weight_fn(gamma):
    """LLA weight for MCP: p'(t) = (lambda - t/gamma)_+ . Finite at t=0."""
    def fn(beta, lambda1):
        t = np.abs(beta)
        return np.maximum(lambda1 - t / gamma, 0.0)
    return fn


def _mcp_penalty_value(gamma):
    def fn(beta, lambda1):
        t = np.abs(beta)
        small = t <= gamma * lambda1
        val = np.where(small, lambda1 * t - t ** 2 / (2.0 * gamma),
                       0.5 * gamma * lambda1 ** 2)
        return float(np.sum(val))
    return fn


def _scad_weight_fn(gamma):
    """LLA weight for SCAD."""
    def fn(beta, lambda1):
        t = np.abs(beta)
        return np.where(t <= lambda1, lambda1,
                        np.where(t <= gamma * lambda1,
                                 (gamma * lambda1 - t) / (gamma - 1.0), 0.0))
    return fn


def _scad_penalty_value(gamma):
    def fn(beta, lambda1):
        t = np.abs(beta)
        v = np.where(t <= lambda1, lambda1 * t,
             np.where(t <= gamma * lambda1,
                      (2.0 * gamma * lambda1 * t - t ** 2 - lambda1 ** 2) / (2.0 * (gamma - 1.0)),
                      lambda1 ** 2 * (gamma + 1.0) / 2.0))
        return float(np.sum(v))
    return fn


def fit_concave_glm(X, y, family, penalty, lambda1, lambda2, gamma=3.0,
                    phi_min=1e-3, phi_max=50.0, **kwargs) -> FitResult:
    """MCP- or SCAD-penalised NB2 / Poisson regression via the shared engine."""
    penalty = penalty.lower()
    compute_curvature = bool(kwargs.pop("compute_curvature", True))
    # "eps" is the Bridge smoothing constant (fit_dacbr only); the shared
    # real-data fit_kwargs carry it to every method, so drop it here.
    kwargs.pop("eps", None)
    if penalty == "mcp":
        w_fn, pv_fn = _mcp_weight_fn(gamma), _mcp_penalty_value(gamma)
    elif penalty == "scad":
        w_fn, pv_fn = _scad_weight_fn(gamma), _scad_penalty_value(gamma)
    else:
        raise ValueError(f"unknown concave penalty {penalty!r}")

    result = _fit_irls_cd(
        X, y, weight_fn=w_fn, penalty_value_fn=pv_fn, lambda1=lambda1, lambda2=lambda2,
        phi_min=phi_min, phi_max=phi_max,
        phi_fixed=0.0 if family == "poisson" else None, **kwargs)
    result.family = family
    result.penalty = penalty
    result.alpha = gamma            # store gamma in the alpha slot for reporting
    result.lambda1 = lambda1
    result.lambda2 = lambda2

    if compute_curvature:
        result.curvature_margin, result.curvature_reason = observed_curvature_check(
            X, y, result, offset=kwargs.get("offset"))
    else:
        result.curvature_margin, result.curvature_reason = np.nan, "not_requested"
    return result


def fit_penalized_glm(X, y, family, penalty, lambda1, lambda2, phi_min=1e-3, phi_max=50.0, **kwargs) -> FitResult:
    """Baseline penalized GLMs, sharing the same IRLS/coordinate-descent engine."""
    family = family.lower()
    penalty = penalty.lower()
    if family not in ("nb2", "poisson"):
        raise ValueError(f"unknown family {family!r}")
    if penalty not in ("lasso", "enet", "ridge"):
        raise ValueError(f"unknown penalty {penalty!r}")

    p = X.shape[1]
    # Candidate-only diagnostic flags are harmless for baseline GLMs, which
    # never compute curvature, but must not reach _fit_irls_cd.
    kwargs.pop("compute_curvature", None)
    # Bridge-only smoothing constant; not an argument of _fit_irls_cd.
    kwargs.pop("eps", None)
    phi_fixed = 0.0 if family == "poisson" else None

    if penalty == "ridge":
        b0, coef, phi, nit, conv, trace, phi_trace = _fit_irls_ridge_direct(
            X, y, lambda2, phi_min=phi_min, phi_max=phi_max, phi_fixed=phi_fixed,
            record_trace=kwargs.get("record_trace", True), offset=kwargs.get("offset"))
        result = FitResult(intercept=b0, coef=coef, phi=phi, n_iter=nit, converged=conv,
                           objective_trace=trace, phi_trace=phi_trace, stationarity_residual=np.nan)
        result.family = family
        result.penalty = penalty
        result.lambda1 = 0.0
        result.lambda2 = lambda2
        return result

    eff_lambda1 = lambda1
    eff_lambda2 = 1e-8 if penalty == "lasso" else lambda2
    const_weight_fn = lambda beta, lam1: np.full(p, lam1)

    result = _fit_irls_cd(
        X, y, weight_fn=const_weight_fn, penalty_value_fn=_lasso_penalty_value,
        lambda1=eff_lambda1, lambda2=eff_lambda2, phi_min=phi_min, phi_max=phi_max,
        phi_fixed=phi_fixed, **kwargs,
    )
    result.family = family
    result.penalty = penalty
    result.lambda1 = eff_lambda1
    result.lambda2 = eff_lambda2
    return result


# =======================================================================
# SECTION 4 -- Data-generating processes
# =======================================================================
@dataclass
class SimulatedData:
    X: np.ndarray
    y: np.ndarray
    beta0: float
    beta: np.ndarray
    phi: np.ndarray
    generator: str


def make_block_design(n, p, rho, block_size=10, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    X = np.empty((n, p))
    n_blocks = int(np.ceil(p / block_size))
    for b in range(n_blocks):
        j0, j1 = b * block_size, min((b + 1) * block_size, p)
        bs = j1 - j0
        cov = np.ones((1, 1)) if bs == 1 else (np.full((bs, bs), rho) + (1 - rho) * np.eye(bs))
        L = np.linalg.cholesky(cov)
        Z = rng.standard_normal((n, bs))
        X[:, j0:j1] = Z @ L.T
    return X


SIGNAL_PATTERN = (0.55, 0.40, 0.30, 0.20, 0.10)
N_ACTIVE_BLOCKS = 2


def zero_estimator_coef_mse(p, signal_scale=1.0, signal_pattern=SIGNAL_PATTERN,
                            n_active_blocks=N_ACTIVE_BLOCKS):
    """Coefficient MSE of beta_hat = 0; signs are random but squares are fixed."""
    return float(n_active_blocks * np.sum((np.asarray(signal_pattern) * signal_scale) ** 2) / p)


def make_signed_block_coefficients(p, block_size=10, n_active_blocks=2,
                                   signal_pattern=SIGNAL_PATTERN, rng=None, signal_scale=1.0):
    """Signed-block coefficients with Monte Carlo variability over beta.

    The nonzero POSITIONS (first len(signal_pattern) entries of each active block)
    and the signal MAGNITUDES are held fixed, so signal strength and the true
    support are controlled. The SIGN of each active coefficient is drawn per call
    from the supplied rng, so beta varies across the B replications and the
    reported Monte Carlo standard errors reflect variability over the coefficient
    distribution rather than a single fixed beta.
    """
    rng = np.random.default_rng() if rng is None else rng
    beta = np.zeros(p)
    mag = np.abs(np.asarray(signal_pattern, dtype=np.float64))
    for b in range(n_active_blocks):
        j0 = b * block_size
        k = min(len(mag), block_size, p - j0)
        if k <= 0:
            break
        signs = rng.choice(np.array([-1.0, 1.0]), size=k)
        # signal_scale multiplies after the sign draw, so the RNG stream (and
        # hence every base-scale replication) is unchanged.
        beta[j0 : j0 + k] = signs * mag[:k] * float(signal_scale)
    return beta


def _linear_predictor_np(X, beta0, beta):
    return beta0 + X @ beta


def generate_poisson(X, beta0, beta, rng=None) -> SimulatedData:
    rng = np.random.default_rng() if rng is None else rng
    mu = mu_from_eta(_linear_predictor_np(X, beta0, beta))
    y = rng.poisson(mu).astype(np.float64)
    return SimulatedData(X, y, beta0, beta, np.zeros(X.shape[0]), "poisson")


def generate_nb2(X, beta0, beta, phi, rng=None) -> SimulatedData:
    rng = np.random.default_rng() if rng is None else rng
    mu = mu_from_eta(_linear_predictor_np(X, beta0, beta))
    r = 1.0 / phi
    p_param = r / (r + mu)
    y = stats.nbinom.rvs(n=r, p=p_param, random_state=rng).astype(np.float64)
    return SimulatedData(X, y, beta0, beta, np.full(X.shape[0], phi), "nb2")


def generate_zero_inflated_nb2(X, beta0, beta, phi, pi0=0.15, rng=None) -> SimulatedData:
    # Resolve rng BEFORE any consumption: the fresh-generator branch must seed
    # the whole call (design -> NB2 draw -> zero mask), otherwise calling this
    # without an rng would mix an unseeded stream into a seeded chain.
    rng = np.random.default_rng() if rng is None else rng
    base = generate_nb2(X, beta0, beta, phi, rng)
    structural_zero = rng.random(X.shape[0]) < pi0
    y = base.y.copy()
    y[structural_zero] = 0.0
    return SimulatedData(X, y, beta0, beta, base.phi, "zero_inflated_nb2")


# Contamination multiplier as a named constant: shared by the generator AND the
# mu-clip self-check, so the self-check can never test a stale hard-coded value.
CONTAM_MULTIPLIER = 8.0


def generate_contaminated_nb2(X, beta0, beta, phi, contam_frac=0.05,
                              contam_multiplier=CONTAM_MULTIPLIER, rng=None) -> SimulatedData:
    rng = np.random.default_rng() if rng is None else rng
    mu = mu_from_eta(_linear_predictor_np(X, beta0, beta))
    contaminated = rng.random(X.shape[0]) < contam_frac
    mu = np.clip(np.where(contaminated, mu * contam_multiplier, mu), _MU_MIN, _MU_MAX)
    r = 1.0 / phi
    p_param = r / (r + mu)
    y = stats.nbinom.rvs(n=r, p=p_param, random_state=rng).astype(np.float64)
    return SimulatedData(X, y, beta0, beta, np.full(X.shape[0], phi), "contaminated_nb2")


def generate_covariate_dependent_dispersion(X, beta0, beta, phi_base, phi_gamma=None, rng=None) -> SimulatedData:
    rng = np.random.default_rng() if rng is None else rng
    n, p = X.shape
    if phi_gamma is None:
        phi_gamma = np.zeros(p)
        k = min(5, p)
        phi_gamma[:k] = rng.uniform(-0.3, 0.3, size=k)
    mu = mu_from_eta(_linear_predictor_np(X, beta0, beta))
    phi_i = phi_base * np.exp(np.clip(X @ phi_gamma, -5, 5))
    r_i = 1.0 / phi_i
    p_param = r_i / (r_i + mu)
    y = np.array(
        [stats.nbinom.rvs(n=r_i[i], p=p_param[i], random_state=rng) for i in range(n)],
        dtype=np.float64,
    )
    return SimulatedData(X, y, beta0, beta, phi_i, "covariate_dependent_dispersion")


GENERATORS = {
    "poisson": lambda X, b0, b, rng, **kw: generate_poisson(X, b0, b, rng),
    "nb2": lambda X, b0, b, rng, **kw: generate_nb2(X, b0, b, kw.get("phi", 0.8), rng),
    "zero_inflated_nb2": lambda X, b0, b, rng, **kw: generate_zero_inflated_nb2(
        X, b0, b, kw.get("phi", 0.8), kw.get("pi0", 0.15), rng),
    "contaminated_nb2": lambda X, b0, b, rng, **kw: generate_contaminated_nb2(
        X, b0, b, kw.get("phi", 0.8), kw.get("contam_frac", 0.05),
        kw.get("contam_multiplier", CONTAM_MULTIPLIER), rng),
    "covariate_dependent_dispersion": lambda X, b0, b, rng, **kw: generate_covariate_dependent_dispersion(
        X, b0, b, kw.get("phi_base", 0.8), kw.get("phi_gamma", None), rng),
}


def simulate_replication(n, p, rho, generator, beta0=0.3, seed=None,
                         block_size=10, n_active_blocks=2, signal_scale=1.0,
                         **generator_kwargs) -> SimulatedData:
    if generator not in GENERATORS:
        raise ValueError(f"unknown generator {generator!r}; choose from {list(GENERATORS)}")
    rng = np.random.default_rng(seed)
    X = make_block_design(n, p, rho, block_size=block_size, rng=rng)
    beta = make_signed_block_coefficients(p, block_size=block_size, n_active_blocks=n_active_blocks,
                                          rng=rng, signal_scale=signal_scale)
    return GENERATORS[generator](X, beta0, beta, rng, **generator_kwargs)


# =======================================================================
# SECTION 5 -- Evaluation metrics
# =======================================================================
def nb_negloglik(y, mu, phi) -> float:
    return float(nb2_negloglik(y, mu, phi))


def poisson_deviance(y, mu) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(np.mean(2.0 * (term - (y - mu))))


def mae(y, mu) -> float:
    return float(np.mean(np.abs(y - mu)))


def rmse(y, mu) -> float:
    return float(np.sqrt(np.mean((y - mu) ** 2)))


def msle(y, mu) -> float:
    return float(np.mean((np.log1p(y) - np.log1p(mu)) ** 2))


def calibration_metrics(y, mu):
    """Point-prediction calibration on a log1p scale.

    The fitted relation is log1p(y) = intercept + slope*log1p(mu).
    Slope 1 and intercept 0 are ideal. Near-constant predictions are
    reported as undefined rather than converted into an enormous slope.
    """
    x = np.log1p(np.asarray(mu, dtype=float))
    z = np.log1p(np.asarray(y, dtype=float))
    spread = float(np.std(x)) if x.size else np.nan
    if x.size < 3 or not np.isfinite(spread) or spread < 1e-10:
        return {"calibration_slope": np.nan,
                "calibration_intercept": np.nan,
                "prediction_spread_log1p": spread}
    slope, intercept = np.polyfit(x, z, 1)
    return {"calibration_slope": float(slope),
            "calibration_intercept": float(intercept),
            "prediction_spread_log1p": spread}


def coefficient_mse(beta_hat, beta_true) -> float:
    return float(np.mean((beta_hat - beta_true) ** 2))


def selection_f1(beta_hat, beta_true) -> float:
    sel = beta_hat != 0.0
    true = beta_true != 0.0
    tp = int(np.sum(sel & true))
    fp = int(np.sum(sel & ~true))
    fn = int(np.sum(~sel & true))
    if tp == 0:
        return 0.0 if (fp > 0 or fn > 0) else 1.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def dispersion_error(phi_hat, phi_true) -> float:
    return float(abs(phi_hat - phi_true))


def selection_recall(beta_hat, beta_true):
    true = np.asarray(beta_true) != 0.0
    return float(np.mean(np.asarray(beta_hat)[true] != 0.0)) if true.any() else np.nan


def hamming_distance(beta_hat, beta_true):
    """Unnormalised number of support mismatches, FP + FN."""
    return int(np.count_nonzero((np.asarray(beta_hat) != 0.0) !=
                               (np.asarray(beta_true) != 0.0)))


def selection_precision(beta_hat, beta_true):
    selected = np.asarray(beta_hat) != 0.0
    return float(np.mean(np.asarray(beta_true)[selected] != 0.0)) if selected.any() else 0.0


def summarize_fit(y, mu, phi_hat, beta_hat, beta_true=None, phi_true=None,
                  runtime_s=None, n_iter=None, converged=None) -> dict:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    out = {
        "nb_nll": nb_negloglik(y, mu, phi_hat),
        "poisson_deviance": poisson_deviance(y, mu),
        "mae": mae(y, mu),
        "rmse": rmse(y, mu),
        "msle": msle(y, mu),
        # Robust multiplicative-error diagnostic for heavy-tailed count data.
        # It complements MAE/RMSE, which can be dominated by one explosive
        # prediction in a small held-out test set.
        "median_abs_log_error": float(np.median(np.abs(np.log1p(y) - np.log1p(mu)))),
        "max_prediction": float(np.max(mu)) if mu.size else np.nan,
        "phi_hat": phi_hat,
        "n_active": int(np.sum(beta_hat != 0.0)),
    }
    out.update(calibration_metrics(y, mu))
    if beta_true is not None:
        out["coefficient_mse"] = coefficient_mse(beta_hat, beta_true)
        out["selection_f1"] = selection_f1(beta_hat, beta_true)
        out["selection_recall"] = selection_recall(beta_hat, beta_true)
        out["selection_precision"] = selection_precision(beta_hat, beta_true)
        out["hamming_distance"] = hamming_distance(beta_hat, beta_true)
        out["hamming_fraction"] = out["hamming_distance"] / len(beta_hat)
    if phi_true is not None:
        out["dispersion_error"] = dispersion_error(phi_hat, phi_true)
    if runtime_s is not None:
        out["runtime_s"] = runtime_s
    if n_iter is not None:
        out["n_iter"] = n_iter
    if converged is not None:
        out["converged"] = bool(converged)
    return out


def _safe_validation_nll(y_val, mu_val, phi, y_train=None,
                         prediction_cap_factor=50.0) -> float:
    """Validation score with a pre-specified numerical/explosion guardrail.

    The fitted means are never clipped.  A candidate whose validation means
    exceed ``prediction_cap_factor`` times the largest training response is
    rejected during tuning, because it is an unstable extrapolation rather
    than a useful held-out likelihood optimum.  This keeps the NB objective
    unchanged for accepted candidates and prevents a single high-leverage
    fold from selecting an explosive model.
    """
    y_val = np.asarray(y_val, dtype=np.float64)
    mu_val = np.asarray(mu_val, dtype=np.float64)
    if (not np.isfinite(mu_val).all()) or np.any(mu_val <= 0.0):
        return float("inf")
    if y_train is not None and prediction_cap_factor is not None:
        y_train = np.asarray(y_train, dtype=np.float64)
        if y_train.size:
            cap = max(10.0, float(prediction_cap_factor) * float(np.max(y_train)))
            if float(np.max(mu_val)) > cap:
                return float("inf")
    score = float(nb2_negloglik(y_val, mu_val, phi))
    return score if np.isfinite(score) else float("inf")


# =======================================================================
# SECTION 6 -- Theory-linked diagnostics and self-checks
# =======================================================================
def observed_curvature_check(X, y, result, weights=None, offset=None):
    """Full nonzero active set; intercept and dispersion held fixed.

    The |A| > n exclusion is a reporting convention, not a theorem:
    ridge can make the penalized Hessian positive even when J is singular.
    """
    active = result.coef != 0.0
    k, n = int(active.sum()), len(y)
    if k == 0 or k > n:
        return np.nan, "empty_active" if k == 0 else "active_gt_n"
    eta = result.intercept + X @ result.coef
    if offset is not None:
        eta = eta + np.asarray(offset, dtype=float)
    if np.any((eta <= np.log(_MU_MIN)) | (eta >= np.log(_MU_MAX))):
        return np.nan, "mean_clip_active"
    mu = mu_from_eta(eta)
    wa = mu * (1 + result.phi * y) / (1 + result.phi * mu) ** 2
    xa = X[:, active]
    jmin = float(np.linalg.eigvalsh((xa.T * wa) @ xa / n).min())
    if result.penalty == "bridge":
        a = result.alpha
        pc = result.lambda1 * a * (1-a) * np.max(
            weights[active] * np.abs(result.coef[active]) ** (a-2))
    elif result.penalty in ("mcp", "scad"):
        gamma = result.alpha
        knots = ([result.lambda1 * gamma] if result.penalty == "mcp"
                 else [result.lambda1, result.lambda1 * gamma])
        if any(np.any(np.isclose(np.abs(result.coef[active]), v, rtol=1e-7, atol=1e-10))
               for v in knots):
            return np.nan, "penalty_knot"
        pc = 0.0 if result.lambda1 == 0 else (
            1.0 / gamma if result.penalty == "mcp" else 1.0 / (gamma-1))
    else:
        return np.nan, "not_applicable"
    margin = jmin + result.lambda2 - pc
    return (float(margin), "ok") if np.isfinite(margin) else (np.nan, "nonfinite")


def _central_hessian(fun, x, steps):
    x = np.asarray(x, float)
    h = np.asarray(steps, float)
    d = len(x)
    out = np.empty((d, d), float)
    f0 = fun(x)
    for i in range(d):
        ei = np.zeros(d); ei[i] = h[i]
        out[i, i] = (fun(x+ei) - 2*f0 + fun(x-ei)) / h[i]**2
        for j in range(i):
            ej = np.zeros(d); ej[j] = h[j]
            out[i, j] = out[j, i] = (
                fun(x+ei+ej) - fun(x+ei-ej) - fun(x-ei+ej) + fun(x-ei-ej)
            ) / (4*h[i]*h[j])
    return (out + out.T) / 2


def schur_complement_check(X, y, result, weights, phi_min=1e-3, phi_max=50.0,
                           rel_step=1e-3, stability_tol=5e-3, offset=None):
    """Numerical joint (beta_A, log(phi)) Hessian of the FULL DA-CBR Q.

    Freeze intercept, inactive coefficients, pivot weights and tuning values.
    A positive margin is a conditional curvature diagnostic, not a certificate
    for the freely varying intercept or for a nonstationary/boundary fit.
    """
    answer = dict(schur_margin=np.nan, hbb_margin=np.nan, testable=False,
                  reason="not_applicable", hphi_margin=np.nan, fd_error=np.nan)
    a = np.flatnonzero(result.coef != 0.0)
    k = len(a)
    if result.penalty != "bridge":
        return answer
    if k == 0 or k > len(y) or k+1 > 26:
        answer['reason'] = ('empty_active' if k == 0 else
                            'active_gt_n' if k > len(y) else 'dimension_gt_26')
        return answer
    if not (phi_min < result.phi < phi_max):
        answer['reason'] = 'dispersion_boundary'; return answer
    theta = np.r_[result.coef[a], np.log(result.phi)]
    step = rel_step * np.maximum(1.0, np.abs(theta))
    step[:-1] = np.minimum(step[:-1], 0.1*np.abs(theta[:-1]))
    step[-1] = min(step[-1], 0.2*(theta[-1]-np.log(phi_min)),
                   0.2*(np.log(phi_max)-theta[-1]))
    if np.any(step < 1e-7):
        answer['reason'] = 'step_too_small'; return answer

    def full_objective(t):
        beta = result.coef.copy(); beta[a] = t[:-1]
        eta = result.intercept + X @ beta
        if offset is not None:
            eta = eta + np.asarray(offset, dtype=float)
        if np.any((eta <= np.log(_MU_MIN)) | (eta >= np.log(_MU_MAX))):
            return np.nan
        return float(nb2_negloglik(y, mu_from_eta(eta), np.exp(t[-1]))
                     + _bridge_penalty_value(beta, weights, result.alpha, result.lambda1,
                                             eps=getattr(result, "bridge_eps", 0.0))
                     + 0.5*result.lambda2*(beta @ beta))

    try:
        coarse = _central_hessian(full_objective, theta, step)
        fine = _central_hessian(full_objective, theta, step/2)
        if not np.isfinite(fine).all() or not np.isfinite(coarse).all():
            answer['reason'] = 'nonfinite_or_clip'; return answer
        error = float(np.linalg.norm(fine-coarse, ord=2))
        answer['fd_error'] = error
        answer['hbb_margin'] = float(np.linalg.eigvalsh(fine[:-1, :-1]).min())
        answer['hphi_margin'] = float(fine[-1, -1])
        if error > stability_tol * max(1.0, np.linalg.norm(fine, ord=2)):
            answer['reason'] = 'fd_unstable'; return answer
        if fine[-1, -1] <= max(1e-8, 5*error):
            answer['reason'] = 'nonpositive_or_uncertain_phi_curvature'; return answer
        schur = fine[:-1, :-1] - np.outer(fine[:-1, -1], fine[-1, :-1]) / fine[-1, -1]
        coarse_s = coarse[:-1, :-1] - np.outer(coarse[:-1, -1], coarse[-1, :-1]) / coarse[-1, -1]
        margin = float(np.linalg.eigvalsh(schur).min())
        uncertainty = 5*float(np.linalg.norm(schur-coarse_s, ord=2))
        if abs(margin) <= max(1e-8, uncertainty):
            answer['reason'] = 'schur_sign_uncertain'; return answer
        answer.update(schur_margin=margin, testable=True, reason='ok')
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
        answer['reason'] = 'numerical_failure'
    return answer


def full_certificate_check(X, y, result, weights, phi_min=1e-3, phi_max=50.0,
                           rel_step=1e-3, stability_tol=5e-3, kkt_tol=1e-6,
                           stationarity_tol=1e-4, max_dim=80, offset=None):
    """Certificate of the paper's local-minimality proposition, as stated.

    Conditions checked (all must hold for cert_ok=True):
      (a) non-empty active set A and interior dispersion;
      (b) stationarity: max |gradient| over (intercept, beta_A, log phi) <= tol
          (relative to 1 + |Q|);
      (c) strict KKT on inactive coordinates: |g_j| < lambda1 w_j alpha eps^(alpha-1);
      (d) the finite-difference Hessian H of Q in (intercept, beta_A, log phi),
          inactive coordinates fixed at zero, has H_bb > 0 and Schur complement
          s = h_pp - h_bp' H_bb^{-1} h_bp > 0, with both signs stable between
          step h and h/2.
    `reason` records the first condition that fails or makes the check
    inapplicable, so every non-certified fit has an explicit cause.
    """
    out = dict(testable=False, ok=False, reason="not_applicable", hbb_margin=np.nan,
               schur_margin=np.nan, kkt_margin=np.nan, stationarity=np.nan, fd_error=np.nan,
               active_size=int(np.sum(result.coef != 0.0)))
    if getattr(result, "penalty", None) != "bridge":
        return out
    a = np.flatnonzero(result.coef != 0.0)
    k, n = len(a), len(y)
    if k == 0:
        out["reason"] = "empty_active_set"; return out
    if k + 2 > n:
        out["reason"] = "active_set_too_large_for_n"; return out
    if k + 2 > max_dim:
        out["reason"] = "dimension_above_cap"; return out
    if not (phi_min * (1 + 1e-6) < result.phi < phi_max * (1 - 1e-6)):
        out["reason"] = "dispersion_at_lower_bound" if result.phi <= phi_min * (1 + 1e-6) else "dispersion_at_upper_bound"
        return out
    eps = float(getattr(result, "bridge_eps", 1e-6))
    off = 0.0 if offset is None else np.asarray(offset, dtype=float)
    eta = result.intercept + X @ result.coef + off
    if np.any((eta <= np.log(_MU_MIN)) | (eta >= np.log(_MU_MAX))):
        out["reason"] = "mean_clipped"; return out
    mu = mu_from_eta(eta)
    phi = float(result.phi)
    score = (X.T @ ((mu - y) / (1.0 + phi * mu))) / n
    thresh = result.lambda1 * weights * result.alpha * eps ** (result.alpha - 1.0)
    inactive = np.setdiff1d(np.arange(X.shape[1]), a)
    kkt_margin = float(np.min(thresh[inactive] - np.abs(score[inactive]))) if len(inactive) else np.inf
    out["kkt_margin"] = kkt_margin

    def objective(t):
        beta = result.coef.copy(); beta[a] = t[1:-1]
        e = t[0] + X @ beta + off
        if np.any((e <= np.log(_MU_MIN)) | (e >= np.log(_MU_MAX))):
            return np.nan
        return float(nb2_negloglik(y, mu_from_eta(e), np.exp(t[-1]))
                     + _bridge_penalty_value(beta, weights, result.alpha, result.lambda1, eps=eps)
                     + 0.5 * result.lambda2 * (beta @ beta))

    theta = np.r_[result.intercept, result.coef[a], np.log(phi)]
    step = rel_step * np.maximum(1.0, np.abs(theta))
    step[1:-1] = np.minimum(step[1:-1], 0.1 * np.abs(theta[1:-1]))
    step[-1] = min(step[-1], 0.2 * (theta[-1] - np.log(phi_min)), 0.2 * (np.log(phi_max) - theta[-1]))
    if np.any(step < 1e-8):
        out["reason"] = "coefficient_too_close_to_zero_for_fd"; return out
    try:
        q0 = objective(theta)
        # Analytic gradient in (intercept, beta_A); one-dimensional central
        # difference with a small step in log phi.
        pen_grad = (result.lambda1 * weights[a] * result.alpha
                    * (np.abs(result.coef[a]) + eps) ** (result.alpha - 1.0) * np.sign(result.coef[a]))
        g_beta = score[a] + result.lambda2 * result.coef[a] + pen_grad
        g_int = float(np.mean((mu - y) / (1.0 + phi * mu)))
        hphi = 1e-5
        tp = theta.copy(); tm = theta.copy(); tp[-1] += hphi; tm[-1] -= hphi
        g_phi = (objective(tp) - objective(tm)) / (2 * hphi)
        stat = float(max(np.max(np.abs(g_beta)), abs(g_int), abs(g_phi)) / (1.0 + abs(q0)))
        out["stationarity"] = stat
        coarse = _central_hessian(objective, theta, step)
        fine = _central_hessian(objective, theta, step / 2)
        if not (np.isfinite(fine).all() and np.isfinite(coarse).all()):
            out["reason"] = "nonfinite_hessian"; return out
        err = float(np.linalg.norm(fine - coarse, ord=2)); out["fd_error"] = err
        hbb, hbbc = fine[:-1, :-1], coarse[:-1, :-1]
        out["hbb_margin"] = float(np.linalg.eigvalsh(hbb).min())
        if out["hbb_margin"] <= max(1e-8, 5 * err):
            out.update(testable=True, reason="hessian_beta_block_not_positive"); return out
        hp = fine[:-1, -1]; s_f = fine[-1, -1] - hp @ np.linalg.solve(hbb, hp)
        hpc = coarse[:-1, -1]; s_c = coarse[-1, -1] - hpc @ np.linalg.solve(hbbc, hpc)
        out["schur_margin"] = float(s_f)
        out["testable"] = True
        if err > stability_tol * max(1.0, np.linalg.norm(fine, ord=2)):
            out["reason"] = "finite_difference_unstable"; return out
        if abs(s_f) <= max(1e-8, 5 * abs(s_f - s_c)):
            out["reason"] = "schur_sign_uncertain"; return out
        if s_f <= 0:
            out["reason"] = "schur_not_positive"; return out
        if stat > stationarity_tol:
            out["reason"] = "not_stationary"; return out
        if not kkt_margin > kkt_tol:
            out["reason"] = "inactive_kkt_not_strict"; return out
        out.update(ok=True, reason="certified")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
        out["reason"] = "numerical_failure"
    return out


def curvature_ok(result: FitResult) -> Optional[bool]:
    if not np.isfinite(result.curvature_margin):
        return None
    return bool(result.curvature_margin > 0.0)


def poisson_limit_check(X, y, alpha, lambda1, lambda2, weights,
                        phis=(1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
                        beta0_init=0.0, beta_init=None, phi_init=None) -> dict:
    """Proposition 4 (criterion-level Poisson boundary).

    Proposition 4 concerns the criterion at FIXED coefficients:
    Q_n(beta, phi) -> Q_n^Poisson(beta) as phi -> 0. We fit DA-CBR once at the
    smallest phi to obtain a representative fitted mean, then evaluate the
    criterion gap over a decreasing sequence of FIXED phi. The penalties cancel,
    so the gap is the NB2-vs-Poisson negative-log-likelihood difference at that
    mean, which decreases monotonically to zero. Profiling phi on Poisson data
    instead pins it at phi_min and hides the limit.
    """
    res = fit_dacbr(X, y, alpha, lambda1, lambda2, weights, phi_min=1e-8, phi_max=50.0,
                    phi_fixed=phis[-1], beta0_init=beta0_init, beta_init=beta_init,
                    phi_init=phi_init)
    mu = mu_from_eta(res.intercept + X @ res.coef)
    pois_obj = nb2_negloglik(y, mu, 0.0)
    gaps = [abs(nb2_negloglik(y, mu, phi) - pois_obj) for phi in phis]
    return {"phi_maxes": list(phis), "gaps": gaps,
            "monotone_decreasing": all(gaps[i] >= gaps[i + 1] - 1e-12 for i in range(len(gaps) - 1))}


def run_self_checks(seed=20260729, n=100, p=40, max_signal_scale=1.0) -> Dict[str, bool]:
    checks: Dict[str, bool] = {}

    try:
        fit_dacbr(np.zeros((5, 2)), np.zeros(5), alpha=1.5, lambda1=0.1, lambda2=0.1, weights=np.ones(2))
        checks["rejects_invalid_alpha"] = False
    except ValueError:
        checks["rejects_invalid_alpha"] = True

    g1 = default_lambda1_grid()
    g2 = default_lambda2_grid()
    checks["distinct_penalty_grids"] = not np.array_equal(np.sort(g1), np.sort(g2))

    d1 = simulate_replication(n, p, rho=0.5, generator="nb2", seed=seed)
    d2 = simulate_replication(n, p, rho=0.5, generator="nb2", seed=seed)
    checks["reproducible_rng"] = bool(np.array_equal(d1.y, d2.y) and np.array_equal(d1.X, d2.X))

    data = simulate_replication(n, p, rho=0.3, generator="poisson", seed=seed)
    pivot_sc = fit_nb_ridge_pivot(data.X, data.y, lambda2_ridge=1.0)
    weights = adaptive_weights(pivot_sc.coef)
    pl = poisson_limit_check(data.X, data.y, alpha=0.5, lambda1=0.02, lambda2=0.1, weights=weights,
                             beta0_init=pivot_sc.intercept, beta_init=pivot_sc.coef, phi_init=pivot_sc.phi)
    checks["poisson_limit_recovered"] = pl["gaps"][-1] < 1e-2

    res = fit_dacbr(data.X, data.y, alpha=0.5, lambda1=0.02, lambda2=0.1, weights=weights,
                    beta0_init=pivot_sc.intercept, beta_init=pivot_sc.coef, phi_init=pivot_sc.phi)
    mu = res.predict(data.X)
    checks["finite_fitted_values"] = bool(np.all(np.isfinite(mu)))

    trace = np.asarray(res.objective_trace)
    checks["objective_nonincreasing"] = bool(np.all(np.diff(trace) <= 1e-8))

    # generators must not saturate the mu clip, else "contamination" would be a
    # clipping artefact rather than genuine heavy tails. Uses the SAME named
    # constant as the generator so the check cannot go stale.
    max_mu = 0.0
    for gen in GENERATORS:
        dg = simulate_replication(n, p, rho=0.5, generator=gen, seed=seed,
                                  signal_scale=max_signal_scale)
        mu_g = np.exp(np.clip(dg.beta0 + dg.X @ dg.beta, -30.0, 30.0))
        if gen == "contaminated_nb2":
            mu_g = mu_g * CONTAM_MULTIPLIER  # worst-case contamination multiplier
        max_mu = max(max_mu, float(mu_g.max()))
    checks["generators_below_mu_clip"] = bool(max_mu < 0.01 * _MU_MAX)

    return checks


# =======================================================================
# SECTION 7 -- Regularization path and cross-validation
# =======================================================================
def default_alpha_grid():
    return np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def default_lambda1_grid(n=20, low=-2.5, high=0.3):
    return np.logspace(high, low, n)


def default_lambda2_grid(n=15, low=-4.0, high=2.0):
    # Widened to 1e-4 .. 1e2 after the previous run showed frequent
    # lambda2 endpoint selections.
    return np.logspace(low, high, n)


def _dacbr_lambda1_slice(X, y, alpha, lambda1_grid_desc, lambda2, weights, phi_min, phi_max, fit_kwargs,
                         beta0_init=0.0, beta_init=None, phi_init=None):
    if beta_init is None:
        raise ValueError("_dacbr_lambda1_slice requires a non-null beta_init (the NB ridge pivot).")
    pivot_beta0, pivot_beta, pivot_phi = beta0_init, beta_init.copy(), phi_init
    results = []
    for lambda1 in lambda1_grid_desc:
        res = fit_dacbr(X, y, alpha, lambda1, lambda2, weights, phi_min=phi_min, phi_max=phi_max,
                        beta0_init=beta0_init, beta_init=beta_init, phi_init=phi_init, **fit_kwargs)
        results.append(res)
        if res.n_active > 0:
            beta0_init, beta_init, phi_init = res.intercept, res.coef, res.phi
        else:
            beta0_init, beta_init, phi_init = pivot_beta0, pivot_beta, pivot_phi
    return results


def fit_dacbr_path(X, y, weights, alpha_grid=None, lambda1_grid=None, lambda2_grid=None,
                   phi_min=1e-3, phi_max=50.0, n_jobs=-1, verbose=0,
                   beta0_init=0.0, beta_init=None, phi_init=None, **fit_kwargs) -> List[FitResult]:
    if beta_init is None:
        raise ValueError("fit_dacbr_path requires beta_init (the NB ridge pivot's coefficients).")
    alpha_grid = default_alpha_grid() if alpha_grid is None else np.asarray(alpha_grid)
    lambda1_grid = default_lambda1_grid() if lambda1_grid is None else np.asarray(lambda1_grid)
    lambda2_grid = default_lambda2_grid() if lambda2_grid is None else np.asarray(lambda2_grid)
    lambda1_desc = np.sort(lambda1_grid)[::-1]

    slices = [(a, l2) for a in alpha_grid for l2 in lambda2_grid]
    out = Parallel(n_jobs=n_jobs, prefer="threads", verbose=verbose)(
        delayed(_dacbr_lambda1_slice)(X, y, a, lambda1_desc, l2, weights, phi_min, phi_max, fit_kwargs,
                                      beta0_init, beta_init, phi_init)
        for a, l2 in slices
    )
    return [res for slice_results in out for res in slice_results]


def select_best(results: List[FitResult], X_val, y_val, offset_val=None) -> FitResult:
    best, best_nll = None, np.inf
    for res in results:
        mu_val = res.predict(X_val, offset=offset_val)
        nll = float(nb2_negloglik(y_val, mu_val, res.phi))
        if nll < best_nll:
            best, best_nll = res, nll
    return best


def _make_folds(n, k, rng):
    idx = rng.permutation(n)
    return [idx[i::k] for i in range(k)]


def _candidate_fit_kwargs(fit_kwargs):
    """Return fit options for CV candidates.

    Candidate diagnostics are not used for validation scoring. Suppressing
    their traces, KKT residual, and curvature eigendecomposition does not
    change the fitted coefficients, dispersion, or validation NLL; the final
    selected fit still uses the caller's full diagnostic settings.
    """
    out = dict(fit_kwargs or {})
    out.setdefault("record_trace", False)
    out.setdefault("compute_stationarity", False)
    out.setdefault("compute_curvature", False)
    return out


def _dacbr_fold_scores(X, y, offset, alpha_grid, lambda1_grid, lambda2_grid,
                       phi_min, phi_max, train_idx, val_idx, fit_kwargs,
                       pivot_lambda2=1.0, weight_delta=1e-3, weight_gamma=1.0,
                       prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR,
                       weight_mode="adaptive"):
    """Returns a list of score dicts (one DataFrame is built by the caller).

    The ridge pivot (and hence the adaptive weights) is refit on THIS fold's
    training data -- the manuscript specifies "the ridge pivot is refitted within
    every training fold", and reusing a full-train pivot leaks validation-fold
    information into tuning. Every lambda1 candidate is initialised from that fold
    pivot, exactly like the deployed final fit; warm-starting down the path from a
    previous sparse solution cannot re-activate a zeroed coordinate (the Bridge
    majorization is singular at 0), so it made CV score a different, over-shrunk
    estimator than the one actually returned.
    """
    Xtr, Xval = _fold_design(X, train_idx, val_idx)
    ytr, yval = y[train_idx], y[val_idx]
    offtr = None if offset is None else np.asarray(offset)[train_idx]
    offval = None if offset is None else np.asarray(offset)[val_idx]
    pivot = fit_nb_ridge_pivot(Xtr, ytr, lambda2_ridge=pivot_lambda2, offset=offtr,
                               record_trace=False)
    weights = (np.ones_like(pivot.coef) if weight_mode == "unweighted"
               else adaptive_weights(pivot.coef, delta=weight_delta, gamma=weight_gamma))
    b0, bi, pi = pivot.intercept, pivot.coef, pivot.phi
    rows = []
    candidate_kwargs = _candidate_fit_kwargs(fit_kwargs)
    for alpha in alpha_grid:
        for lambda2 in lambda2_grid:
            for lambda1 in np.sort(lambda1_grid)[::-1]:
                res = fit_dacbr(Xtr, ytr, alpha, lambda1, lambda2, weights,
                                phi_min=phi_min, phi_max=phi_max,
                                beta0_init=b0, beta_init=bi, phi_init=pi, offset=offtr, **candidate_kwargs)
                mu_val = res.predict(Xval, offset=offval)
                nll = _safe_validation_nll(
                    yval, mu_val, res.phi, y_train=ytr,
                    prediction_cap_factor=prediction_cap_factor,
                )
                rows.append({"alpha": alpha, "lambda1": lambda1, "lambda2": lambda2, "val_nll": nll})
    return rows


def cross_validate_dacbr(X, y, alpha_grid=None, lambda1_grid=None, lambda2_grid=None,
                         k=5, phi_min=1e-3, phi_max=50.0, seed=0, n_jobs=-1,
                         pivot_lambda2=1.0, weight_delta=1e-3, weight_gamma=1.0,
                         offset=None, prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR,
                         folds=None, weight_mode="adaptive", **fit_kwargs
                         ) -> Tuple[Dict[str, float], pd.DataFrame]:
    alpha_grid = default_alpha_grid() if alpha_grid is None else np.asarray(alpha_grid)
    lambda1_grid = default_lambda1_grid() if lambda1_grid is None else np.asarray(lambda1_grid)
    lambda2_grid = default_lambda2_grid() if lambda2_grid is None else np.asarray(lambda2_grid)

    n = X.shape[0]
    if folds is None:
        folds = _make_folds(n, k, np.random.default_rng(seed))
    else:
        folds = [np.asarray(f, dtype=int) for f in folds]
        if len(folds) != k:
            raise ValueError("precomputed folds must contain exactly k validation folds")
    all_idx = np.arange(n)

    fold_row_lists = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_dacbr_fold_scores)(
            X, y, offset, alpha_grid, lambda1_grid, lambda2_grid, phi_min, phi_max,
            np.setdiff1d(all_idx, folds[f]), folds[f], fit_kwargs,
            pivot_lambda2, weight_delta, weight_gamma, prediction_cap_factor, weight_mode,
        )
        for f in range(k)
    )
    all_rows = []
    for f, rows in enumerate(fold_row_lists):
        for r in rows:
            r["fold"] = f
        all_rows.extend(rows)
    cv_table = pd.DataFrame(all_rows)

    avg = cv_table.groupby(["alpha", "lambda1", "lambda2"], as_index=False)["val_nll"].mean()
    if avg.empty or not np.isfinite(avg["val_nll"]).any():
        raise RuntimeError("DA-CBR CV found no finite validation scores; relax the prediction guard or inspect the data.")
    best_row = avg.loc[avg["val_nll"].idxmin()]
    best_params = {"alpha": float(best_row["alpha"]), "lambda1": float(best_row["lambda1"]),
                   "lambda2": float(best_row["lambda2"]), "cv_nll": float(best_row["val_nll"])}
    return best_params, cv_table


def _glm_fold_scores(X, y, offset, family, penalty, lambda1_grid, lambda2_grid,
                     phi_min, phi_max, train_idx, val_idx, fit_kwargs,
                     prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR):
    Xtr, Xval = _fold_design(X, train_idx, val_idx)
    ytr, yval = y[train_idx], y[val_idx]
    offtr = None if offset is None else np.asarray(offset)[train_idx]
    offval = None if offset is None else np.asarray(offset)[val_idx]
    rows = []
    candidate_kwargs = _candidate_fit_kwargs(fit_kwargs)
    l2_values = np.array([0.0]) if penalty == "lasso" else lambda2_grid
    l1_values = np.array([0.0]) if penalty == "ridge" else np.sort(lambda1_grid)[::-1]
    for lambda2 in l2_values:
        beta0_init, beta_init = 0.0, None
        for lambda1 in l1_values:
            res = fit_penalized_glm(Xtr, ytr, family, penalty, lambda1, lambda2,
                                    phi_min=phi_min, phi_max=phi_max,
                                    beta0_init=beta0_init, beta_init=beta_init,
                                    offset=offtr, **candidate_kwargs)
            mu_val = res.predict(Xval, offset=offval)
            phi_eval = res.phi if family == "nb2" else 0.0
            nll = _safe_validation_nll(
                yval, mu_val, phi_eval, y_train=ytr,
                prediction_cap_factor=prediction_cap_factor,
            )
            rows.append({"lambda1": res.lambda1, "lambda2": res.lambda2, "val_nll": nll})
    return rows


def _concave_fold_scores(X, y, offset, family, penalty, gamma, lambda1_grid, lambda2_grid,
                         phi_min, phi_max, train_idx, val_idx, fit_kwargs,
                         prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR):
    Xtr, Xval = _fold_design(X, train_idx, val_idx)
    ytr, yval = y[train_idx], y[val_idx]
    offtr = None if offset is None else np.asarray(offset)[train_idx]
    offval = None if offset is None else np.asarray(offset)[val_idx]
    rows = []
    candidate_kwargs = _candidate_fit_kwargs(fit_kwargs)
    for lambda2 in lambda2_grid:
        b0i, bi = 0.0, None
        for lambda1 in np.sort(lambda1_grid)[::-1]:
            res = fit_concave_glm(Xtr, ytr, family, penalty, lambda1, lambda2, gamma=gamma,
                                  phi_min=phi_min, phi_max=phi_max,
                                  beta0_init=b0i, beta_init=bi, offset=offtr, **candidate_kwargs)
            mu_val = res.predict(Xval, offset=offval)
            phi_eval = res.phi if family == "nb2" else 0.0
            rows.append({"lambda1": lambda1, "lambda2": lambda2,
                         "val_nll": _safe_validation_nll(
                             yval, mu_val, phi_eval, y_train=ytr,
                             prediction_cap_factor=prediction_cap_factor,
                         )})
    return rows


def cross_validate_concave(X, y, family, penalty, gamma=3.0, lambda1_grid=None,
                           lambda2_grid=None, k=5, phi_min=1e-3, phi_max=50.0,
                           seed=0, n_jobs=-1, offset=None,
                           prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR,
                           folds=None, **fit_kwargs):
    lambda1_grid = default_lambda1_grid() if lambda1_grid is None else np.asarray(lambda1_grid)
    lambda2_grid = default_lambda2_grid() if lambda2_grid is None else np.asarray(lambda2_grid)
    n = X.shape[0]
    if folds is None:
        folds = _make_folds(n, k, np.random.default_rng(seed))
    else:
        folds = [np.asarray(f, dtype=int) for f in folds]
        if len(folds) != k:
            raise ValueError("precomputed folds must contain exactly k validation folds")
    all_idx = np.arange(n)
    fold_row_lists = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_concave_fold_scores)(X, y, offset, family, penalty, gamma, lambda1_grid, lambda2_grid,
                                      phi_min, phi_max, np.setdiff1d(all_idx, folds[f]),
                                      folds[f], fit_kwargs, prediction_cap_factor)
        for f in range(k))
    all_rows = [r for rows in fold_row_lists for r in rows]
    cv_table = pd.DataFrame(all_rows)
    avg = cv_table.groupby(["lambda1", "lambda2"], as_index=False)["val_nll"].mean()
    if avg.empty or not np.isfinite(avg["val_nll"]).any():
        raise RuntimeError(f"{penalty} CV found no finite validation scores; relax the prediction guard or inspect the data.")
    br = avg.loc[avg["val_nll"].idxmin()]
    return {"lambda1": float(br["lambda1"]), "lambda2": float(br["lambda2"]),
            "cv_nll": float(br["val_nll"])}, cv_table


def cross_validate_glm(X, y, family, penalty, lambda1_grid=None, lambda2_grid=None,
                       k=5, phi_min=1e-3, phi_max=50.0, seed=0, n_jobs=-1, offset=None,
                       prediction_cap_factor=DEFAULT_PREDICTION_CAP_FACTOR, folds=None, **fit_kwargs
                       ) -> Tuple[Dict[str, float], pd.DataFrame]:
    lambda1_grid = default_lambda1_grid() if lambda1_grid is None else np.asarray(lambda1_grid)
    lambda2_grid = default_lambda2_grid() if lambda2_grid is None else np.asarray(lambda2_grid)

    n = X.shape[0]
    if folds is None:
        folds = _make_folds(n, k, np.random.default_rng(seed))
    else:
        folds = [np.asarray(f, dtype=int) for f in folds]
        if len(folds) != k:
            raise ValueError("precomputed folds must contain exactly k validation folds")
    all_idx = np.arange(n)

    fold_row_lists = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_glm_fold_scores)(
            X, y, offset, family, penalty, lambda1_grid, lambda2_grid, phi_min, phi_max,
            np.setdiff1d(all_idx, folds[f]), folds[f], fit_kwargs, prediction_cap_factor,
        )
        for f in range(k)
    )
    all_rows = []
    for f, rows in enumerate(fold_row_lists):
        for r in rows:
            r["fold"] = f
        all_rows.extend(rows)
    cv_table = pd.DataFrame(all_rows)

    avg = cv_table.groupby(["lambda1", "lambda2"], as_index=False)["val_nll"].mean()
    if avg.empty or not np.isfinite(avg["val_nll"]).any():
        raise RuntimeError(f"{penalty} CV found no finite validation scores; relax the prediction guard or inspect the data.")
    best_row = avg.loc[avg["val_nll"].idxmin()]
    best_params = {"lambda1": float(best_row["lambda1"]), "lambda2": float(best_row["lambda2"]),
                   "cv_nll": float(best_row["val_nll"])}
    return best_params, cv_table


# =======================================================================
# SECTION 8 -- Simulation study and real-data application harness
# =======================================================================
# Benchmark methods. Poisson Lasso and Poisson Elastic Net are intentionally
# excluded from method comparisons; Poisson remains a data-generating process
# and is retained for the separate Proposition-4 boundary diagnostic.
DEFAULT_METHODS = [
    ("dacbr", None, "DA-CBR"),
    ("nb2", "mcp", "NB MCP+ridge"),    # concave comparator with ridge term
    ("nb2", "scad", "NB SCAD+ridge"),  # concave comparator with ridge term
    ("nb2", "lasso", "NB Lasso"),
    ("nb2", "enet", "NB Elastic Net"),
    ("nb2", "ridge", "NB Ridge"),
]

# DACBR31 tables used the labels "NB MCP"/"NB SCAD" for the same estimators.
LEGACY_LABELS = {"NB MCP": "NB MCP+ridge", "NB SCAD": "NB SCAD+ridge"}
# Reference benchmarks computed post hoc on the BCI splits (no tuning).
REFIT_LABEL = "DA-CBR support + NB2 refit"
NULL_LABEL = "NB2 intercept-only"
ALL_METHOD_LABELS = [m[2] for m in DEFAULT_METHODS] + [REFIT_LABEL, NULL_LABEL]


def normalize_method_labels(df):
    """Map legacy comparator labels in reused tables to the current names."""
    if df is not None and "method" in getattr(df, "columns", []):
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_LABELS)
    return df


def _ordered_methods(present, exclude=()):
    present = set(present)
    out = [m for m in ALL_METHOD_LABELS if m in present and m not in exclude]
    return out + sorted(m for m in present if m not in ALL_METHOD_LABELS and m not in exclude)


# Expanded concave (MCP/SCAD) ridge grid after endpoint diagnostics.  The
# former 1e-3..1e1 grid repeatedly selected its upper edge on small real-data
# folds, so the diagnostic grid now spans six decades.
CONCAVE_LAMBDA2_GRID = np.logspace(-6.0, 4.0, 9)

# Real-data grids are wider than the simulation grid.  The BCI output showed
# several optima at the old edges; a wider, fixed grid is preferable to
# silently reporting a boundary solution as if it were an interior optimum.


def _train_val_test_split(n, seed, train_frac=0.6, val_frac=0.2):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(train_frac * n)
    n_val = int(val_frac * n)
    return idx[:n_tr], idx[n_tr : n_tr + n_val], idx[n_tr + n_val :]


def _take_rows(X, rows):
    return X.iloc[rows].copy() if isinstance(X, pd.DataFrame) else X[rows]


def _design_pair(train, test):
    """Learn numeric imputation, levels and scaling from this training set only."""
    if isinstance(train, pd.DataFrame):
        tr, te = train.copy(), test.copy()
        for column in tr:
            if pd.api.types.is_numeric_dtype(tr[column]):
                fill = tr[column].median()
                fill = 0.0 if pd.isna(fill) else fill
                tr[column] = tr[column].fillna(fill)
                te[column] = te[column].fillna(fill)
            else:
                levels = sorted(tr[column].dropna().astype(str).unique())
                tr[column] = pd.Categorical(tr[column].astype('string'),categories=levels)
                te[column] = pd.Categorical(te[column].astype('string'),categories=levels)
        tr = pd.get_dummies(tr,drop_first=True,dtype=float)
        te = pd.get_dummies(te,drop_first=True,dtype=float).reindex(columns=tr.columns,fill_value=0.0)
        names = list(tr.columns)
        x, z = tr.to_numpy(float), te.to_numpy(float)
    else:
        x, z = np.asarray(train,float).copy(), np.asarray(test,float).copy()
        names = [f'x{j}' for j in range(x.shape[1])]
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('nonfinite design after training-only preprocessing')
    center=x.mean(axis=0); scale=x.std(axis=0); scale[scale==0]=1.0
    return (x-center)/scale, (z-center)/scale, center, scale, names


def _fold_design(X, train_idx, val_idx):
    return _design_pair(_take_rows(X,train_idx),_take_rows(X,val_idx))[:2]


def tuning_endpoint_check(result,lambda1_grid,lambda2_grid,alpha_grid,concave_grid=None):
    endpoints=[]
    grids=[]
    concave_grid = CONCAVE_LAMBDA2_GRID if concave_grid is None else concave_grid
    if result.penalty != 'ridge': grids.append(('lambda1',result.lambda1,lambda1_grid))
    if result.penalty != 'lasso':
        grid=concave_grid if result.penalty in ('mcp','scad') else lambda2_grid
        grids.append(('lambda2',result.lambda2,grid))
    if result.penalty == 'bridge': grids.append(('alpha',result.alpha,alpha_grid))
    for name,value,grid in grids:
        values=np.unique(np.asarray(grid,float))
        if len(values)<2: continue
        for side,edge in [('low',values.min()),('high',values.max())]:
            if np.isclose(value,edge,rtol=1e-8,atol=1e-12): endpoints.append(name+':'+side)
    return endpoints


def _fit_and_score(family, penalty, label, Xtr, ytr, Xte, yte, beta_true, phi_true,
                   lambda1_grid, lambda2_grid, alpha_grid, cv, seed, common_phi=None,
                   offset_tr=None, offset_te=None, prediction_sink=None,
                   split_id=None, test_index=None, fit_kwargs=None,
                   design_cache=None, cv_folds=None):
    # The real-data stage may use a bounded solver budget; diagnostic and
    # Monte Carlo calls leave these options empty and retain strict defaults.
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    prediction_cap_factor = float(fit_kwargs.pop(
        "prediction_cap_factor", DEFAULT_PREDICTION_CAP_FACTOR))
    weight_delta = float(fit_kwargs.pop("bridge_weight_delta", fit_kwargs.pop("weight_delta", 1e-3)))
    weight_gamma = float(fit_kwargs.pop("bridge_weight_gamma", fit_kwargs.pop("weight_gamma", 1.0)))
    concave_grid = np.asarray(fit_kwargs.pop("concave_lambda2_grid", CONCAVE_LAMBDA2_GRID), float)
    # DA-CBR variants: penalty None = proposed estimator; "alpha1" = ablation with
    # alpha fixed at 1 (adaptive lasso + ridge); "unweighted" = ablation with w_j = 1.
    variant = penalty if family == "dacbr" else None
    weight_mode = "unweighted" if variant == "unweighted" else "adaptive"
    if variant == "alpha1":
        alpha_grid = [1.0]
    t0 = time.perf_counter()
    Xtrain_raw = Xtr
    if design_cache is None:
        Xtr, Xte, center, scale, names = _design_pair(Xtr, Xte)
    else:
        Xtr, Xte, center, scale, names = design_cache

    if family == "dacbr":
        # Deployed estimator: pivot on the full training set, then the tuned fit.
        pivot_kwargs = {k: fit_kwargs[k] for k in ("max_outer", "tol", "phi_min", "phi_max")
                        if k in fit_kwargs}
        pivot = fit_nb_ridge_pivot(Xtr, ytr, lambda2_ridge=1.0, offset=offset_tr,
                                   record_trace=False, **pivot_kwargs)
        weights = (np.ones_like(pivot.coef) if weight_mode == "unweighted"
                   else adaptive_weights(pivot.coef, delta=weight_delta, gamma=weight_gamma))
        # CV refits its own pivot/weights inside each fold (no leakage) and
        # initialises every candidate from that fold pivot, matching this fit.
        best, _ = cross_validate_dacbr(
            Xtrain_raw, ytr, alpha_grid=alpha_grid, lambda1_grid=lambda1_grid,
            lambda2_grid=lambda2_grid, k=cv, seed=seed, n_jobs=1,
            pivot_lambda2=1.0, weight_delta=weight_delta, weight_gamma=weight_gamma,
            offset=offset_tr,
            prediction_cap_factor=prediction_cap_factor,
            folds=cv_folds, weight_mode=weight_mode,
            **fit_kwargs,
        )
        # Initialisation actually used for every DA-CBR fit (CV candidates and the
        # final fit): the NB2 ridge pivot (intercept, coefficients, dispersion).
        # Coefficients therefore never start at zero.
        res = fit_dacbr(Xtr, ytr, best["alpha"], best["lambda1"], best["lambda2"], weights,
                        beta0_init=pivot.intercept, beta_init=pivot.coef, phi_init=pivot.phi,
                        offset=offset_tr, **fit_kwargs)
        phi_hat, coef, n_iter, converged = res.phi, res.coef, res.n_iter, res.converged
        eta_te = res.intercept + Xte @ res.coef + (0.0 if offset_te is None else offset_te)
    elif penalty in ("mcp", "scad"):
        # expanded ridge grid for the concave comparators
        best, _ = cross_validate_concave(
            Xtrain_raw, ytr, family, penalty, gamma=3.0 if penalty == "mcp" else 3.7,
            lambda1_grid=lambda1_grid, lambda2_grid=concave_grid,
            k=cv, seed=seed, n_jobs=1, offset=offset_tr,
            prediction_cap_factor=prediction_cap_factor,
            folds=cv_folds,
            **fit_kwargs)
        res = fit_concave_glm(Xtr, ytr, family, penalty, best["lambda1"], best["lambda2"],
                              gamma=3.0 if penalty == "mcp" else 3.7, offset=offset_tr,
                              **fit_kwargs)
        phi_hat = res.phi if family == "nb2" else 0.0
        coef, n_iter, converged = res.coef, res.n_iter, res.converged
        eta_te = res.intercept + Xte @ res.coef + (0.0 if offset_te is None else offset_te)
    else:
        best, _ = cross_validate_glm(
            Xtrain_raw, ytr, family, penalty, lambda1_grid=lambda1_grid, lambda2_grid=lambda2_grid,
            k=cv, seed=seed, n_jobs=1,
            offset=offset_tr,
            prediction_cap_factor=prediction_cap_factor,
            folds=cv_folds,
            **fit_kwargs,
        )
        res = fit_penalized_glm(Xtr, ytr, family, penalty, best["lambda1"], best["lambda2"],
                                offset=offset_tr, **fit_kwargs)
        phi_hat = res.phi if family == "nb2" else 0.0
        coef, n_iter, converged = res.coef, res.n_iter, res.converged
        eta_te = res.intercept + Xte @ res.coef + (0.0 if offset_te is None else offset_te)

    dt = time.perf_counter() - t0
    mu_te = mu_from_eta(eta_te)
    row = summarize_fit(yte, mu_te, phi_hat, coef/scale if beta_true is not None else coef, beta_true=beta_true, phi_true=phi_true,
                        runtime_s=dt, n_iter=n_iter, converged=converged)
    prediction_cap = max(10.0, prediction_cap_factor * float(np.max(ytr))) if len(ytr) else 10.0
    row["prediction_cap"] = float(prediction_cap)
    row["prediction_guard_violation"] = bool(float(np.max(mu_te)) > prediction_cap)
    row["method"] = label
    phi_eval = phi_true if common_phi is None else common_phi
    if phi_eval is not None:
        row["nb_nll_common_phi"] = nb_negloglik(yte, mu_te, phi_eval)
        row["common_phi"] = float(phi_eval)
        row["common_phi_source"] = (
            "training_offset_only_model" if common_phi is not None
            else "scenario_target_or_pseudotrue_target"
        )
    row["curvature_margin"] = float(getattr(res, "curvature_margin", np.nan))
    row["stationarity_residual"] = float(getattr(res, "stationarity_residual", np.nan))
    row["curvature_reason"] = res.curvature_reason
    res.tuning_endpoints = tuning_endpoint_check(res,lambda1_grid,lambda2_grid,alpha_grid,concave_grid)
    res.tuning_at_endpoint = bool(res.tuning_endpoints)
    row.update(tuning_at_endpoint=res.tuning_at_endpoint,
               tuning_endpoints=json.dumps(res.tuning_endpoints),
               selected_lambda1=res.lambda1,selected_lambda2=res.lambda2,
               selected_alpha=res.alpha if family == "dacbr" else np.nan)
    diagnostic_start = time.perf_counter()
    if family == "dacbr":
        # Conditional diagnostic (intercept frozen), kept for continuity with DACBR32.
        schur = schur_complement_check(Xtr, ytr, res, weights, offset=offset_tr)
        res.schur_margin = schur["schur_margin"]
        res.hbb_margin = schur["hbb_margin"]
        res.schur_testable = schur["testable"]
        res.schur_reason = schur["reason"]
        # Full certificate of the paper's local-minimality proposition:
        # Hessian in (intercept, beta_A, log phi), strict KKT on inactive
        # coordinates, stationarity, interior phi.
        cert = full_certificate_check(Xtr, ytr, res, weights, offset=offset_tr)
        row.update({f"cert_{k}": v for k, v in cert.items()})
        row["initialization"] = "nb2_ridge_pivot"
        row["dacbr_variant"] = variant or "proposed"
    row.update(schur_margin=res.schur_margin, hbb_margin=res.hbb_margin,
               schur_testable=res.schur_testable, schur_reason=res.schur_reason,
               diagnostic_runtime_s=time.perf_counter()-diagnostic_start)
    if prediction_sink is not None:
        # Keep the selected OTU names with real-data rows so recurrence can be
        # inspected across repeated splits without refitting the models.
        support = [str(names[j]) for j in np.flatnonzero(np.asarray(coef) != 0.0)]
        row["selected_support"] = json.dumps(support)
        idx = np.arange(len(yte), dtype=int) if test_index is None else np.asarray(test_index, dtype=int)
        prediction_sink.append(pd.DataFrame({
            "split": int(split_id) if split_id is not None else -1,
            "test_index": idx,
            "method": label,
            "y_true": np.asarray(yte, dtype=float),
            "mu_pred": np.asarray(mu_te, dtype=float),
            "phi_hat": float(phi_hat),
            "offset": np.nan if offset_te is None else np.asarray(offset_te, dtype=float),
            "n_active": int(np.sum(np.asarray(coef) != 0.0)),
            "converged": bool(converged),
            "tuning_at_endpoint": bool(row.get("tuning_at_endpoint", False)),
        }))
    return row


def _one_replication(rep, n, p, rho, generator, phi, methods,
                     lambda1_grid, lambda2_grid, alpha_grid, cv, master_seed=20260729, arm_id=0,
                     signal_scale=1.0):
    generator_id = list(GENERATORS).index(generator)
    seeds = np.random.SeedSequence([master_seed,arm_id,generator_id,rep]).generate_state(3)
    data = simulate_replication(n=n,p=p,rho=rho,generator=generator,
                                phi=phi,phi_base=phi,seed=int(seeds[0]),
                                signal_scale=signal_scale)
    tr,val,te = _train_val_test_split(n,seed=int(seeds[1]))
    # All methods use the same precomputed CV folds and train/test scaling in
    # this replication. This removes repeated bookkeeping without changing the
    # fold assignments or the estimator fitted on any candidate.
    cv_folds = _make_folds(len(tr), cv, np.random.default_rng(int(seeds[2])))
    design_cache = _design_pair(data.X[tr], data.X[te])
    # A scalar dispersion estimand is defined only for the correctly specified
    # NB2 arm. Poisson is a boundary case and the remaining generators have
    # observation-specific or misspecified dispersion.
    if generator == "nb2":
        phi_target = float(phi)
        phi_target_type = "true_nb2_phi"
    elif generator == "poisson":
        phi_target = None
        phi_target_type = "poisson_boundary_no_scalar_error"
    else:
        phi_target = None
        phi_target_type = "undefined_scalar_under_misspecification"
    zero_mse = float(np.mean(data.beta ** 2))
    rows=[]
    for family,penalty,label in methods:
        row=_fit_and_score(family,penalty,label,data.X[tr],data.y[tr],data.X[te],data.y[te],
                           data.beta,phi_target,lambda1_grid,lambda2_grid,alpha_grid,cv,int(seeds[2]),
                           design_cache=design_cache, cv_folds=cv_folds)
        row.update(rep=rep,generator=generator,n=n,p=p,rho_arm=rho,
                   phi_arm=0.0 if generator=='poisson' else phi,n_train=len(tr),n_test=len(te),
                   n_unused=len(val),data_seed=int(seeds[0]),split_seed=int(seeds[1]),
                   cv_seed=int(seeds[2]),phi_target=phi_target,
                   phi_target_type=phi_target_type, signal_scale=float(signal_scale),
                   arm_id=int(arm_id),
                   coefficient_mse_rel_zero=(row["coefficient_mse"] / zero_mse
                                             if zero_mse > 0 else np.nan))
        rows.append(row)
    return rows


TASK_KEY_COLS = ("rho_arm", "generator", "phi_arm", "signal_scale", "rep")


def _task_key(rho_arm, generator, phi_arm, signal_scale, rep):
    return (round(float(rho_arm), 6), str(generator), round(float(phi_arm), 6),
            round(float(signal_scale), 6), int(rep))


def completed_task_keys(raw, n_methods):
    """Keys of (cell, rep) tasks whose rows are complete for every method."""
    if raw is None or raw.empty:
        return set()
    counts = raw.groupby(list(TASK_KEY_COLS), dropna=False)["method"].nunique()
    return {_task_key(*k) for k, v in counts.items() if int(v) >= int(n_methods)}


def build_simulation_tasks(rho, phi, generators, n_reps, extra_reps, rho_arms, phi_arms,
                           high_signal=None):
    """Task list (rep, rho, generator, phi, arm_id, signal_scale).

    Base-scale arms keep the DACBR31 enumeration of arm_id, so their seeds
    are unchanged. High-signal arms use arm_id = 1000 + k.
    """
    rho_values = (rho,) if rho_arms is None else tuple(rho_arms)
    phi_values = (phi,) if phi_arms is None else tuple(phi_arms)
    base_arms = [(r, g, ph) for r in rho_values for g in generators
                 for ph in ((0.0,) if g == 'poisson' else phi_values)]
    tasks = []
    for arm_id, (r, g, ph) in enumerate(base_arms):
        core = np.isclose(r, rho) and (g == 'poisson' or np.isclose(ph, phi))
        reps = n_reps if core else extra_reps
        tasks.extend((rep, r, g, ph, arm_id, 1.0) for rep in range(reps))
    if high_signal:
        scale = float(high_signal.get("scale", 2.0))
        hs_gens = [g for g in generators if g in set(high_signal.get("generators", ("poisson", "nb2")))]
        hs_arms = [(r, g, ph) for r in rho_values for g in hs_gens
                   for ph in ((0.0,) if g == 'poisson' else phi_values)]
        for k, (r, g, ph) in enumerate(hs_arms):
            tasks.extend((rep, r, g, ph, 1000 + k, scale)
                         for rep in range(int(high_signal.get("reps", n_reps))))
    return tasks


def _simulation_fingerprint(n, p, rho, phi, generators, methods, n_reps, extra_reps,
                            cv, lambda1_n, lambda2_n, alpha_grid, rho_arms, phi_arms,
                            seed, high_signal=None, pending_keys=None):
    """Stable key preventing a checkpoint from another design being reused."""
    payload = {
        "pipeline": "DACBR33",
        "n": int(n), "p": int(p), "rho": float(rho), "phi": float(phi),
        "generators": list(generators),
        "methods": [list(m) for m in methods],
        "n_reps": int(n_reps), "extra_reps": int(extra_reps), "cv": int(cv),
        "lambda1_n": int(lambda1_n), "lambda2_n": int(lambda2_n),
        "alpha_grid": [float(a) for a in alpha_grid],
        "rho_arms": None if rho_arms is None else [float(x) for x in rho_arms],
        "phi_arms": None if phi_arms is None else [float(x) for x in phi_arms],
        "seed": int(seed),
        "high_signal": high_signal,
        "pending": None if pending_keys is None else [list(k) for k in pending_keys],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _atomic_pickle_write(path, obj):
    """Write a checkpoint atomically so an interrupted job cannot corrupt it."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _read_simulation_checkpoint(path, fingerprint, task_indices):
    try:
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if obj.get("fingerprint") != fingerprint:
            return None
        if list(obj.get("task_indices", [])) != list(task_indices):
            return None
        rows = obj.get("rows")
        return rows if isinstance(rows, list) else None
    except Exception:
        return None


def _one_replication_indexed(task_index, task, n, p, methods, lambda1_grid,
                            lambda2_grid, alpha_grid, cv, master_seed):
    """Return a task id with its rows so unordered progress remains reproducible."""
    rep, rho_arm, generator, phi_arm, arm_id, signal_scale = task
    rows = _one_replication(rep, n, p, rho_arm, generator, phi_arm, methods,
                            lambda1_grid, lambda2_grid, alpha_grid, cv,
                            master_seed, arm_id, signal_scale)
    return int(task_index), rows


def _format_elapsed(seconds):
    if seconds != seconds or seconds == float("inf"):
        return "unknown"
    if seconds < 60:
        return f"{seconds:5.1f}s"
    return f"{seconds / 60.0:5.1f}min"


def _split_rows_by_task(flat_rows, n_tasks, method_count):
    """Recover task groups from a checkpoint written in task order."""
    if n_tasks == 0:
        return []
    width = int(method_count)
    if width <= 0:
        return [[] for _ in range(n_tasks)]
    return [flat_rows[i * width:(i + 1) * width] for i in range(n_tasks)]


def run_simulation_study(n=150, p=300, rho=.5, phi=.8, generators=tuple(GENERATORS),
                         methods=None, n_reps=200, cv=5, lambda1_n=8, lambda2_n=4,
                         alpha_grid=(.3,.5,.7,.9), n_jobs=-1, backend='loky', verbose=0,
                         rho_arms=(.5,.9), phi_arms=(.2,.8,2.0), extra_reps=100,
                         seed=20260729, joblib_batch_size=1, pre_dispatch="2*n_jobs",
                         progress_interval=1, checkpoint_dir=None,
                         checkpoint_batch_size=32, resume_checkpoints=True,
                         high_signal=None, skip_keys=None):
    """Run the full simulation with live progress, low-overhead scheduling, and safe resume.

    The estimator and candidate grids are unchanged. Each heavy replication is a
    scheduler unit, so completed replications are reported as soon as they return.
    Checkpoints are atomic and fingerprinted by the complete simulation design.
    """
    methods = tuple(DEFAULT_METHODS if methods is None else methods)
    l1 = np.logspace(.3, -2.5, lambda1_n)
    l2 = np.logspace(-4, 2, lambda2_n)
    alpha_values = tuple(float(a) for a in alpha_grid)
    all_tasks = build_simulation_tasks(rho, phi, generators, n_reps, extra_reps,
                                       rho_arms, phi_arms, high_signal)
    skip_keys = set() if skip_keys is None else set(skip_keys)
    # Extension mode: only tasks absent from the reused table are run.
    tasks = [t for t in all_tasks
             if _task_key(t[1], t[2], t[3], t[5], t[0]) not in skip_keys]
    print(f"[simulation] design has {len(all_tasks)} generator-replication tasks; "
          f"{len(all_tasks) - len(tasks)} reused, {len(tasks)} to run.")
    if not tasks:
        return pd.DataFrame()

    fingerprint = _simulation_fingerprint(
        n, p, rho, phi, generators, methods, n_reps, extra_reps, cv,
        lambda1_n, lambda2_n, alpha_values, rho_arms, phi_arms, seed,
        high_signal=high_signal,
        pending_keys=[_task_key(t[1], t[2], t[3], t[5], t[0]) for t in tasks])
    cp_size = max(1, int(checkpoint_batch_size))
    batches = [tasks[i:i + cp_size] for i in range(0, len(tasks), cp_size)]
    checkpoint_root = None if checkpoint_dir is None else Path(checkpoint_dir)
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)

    # Restore complete checkpoint batches. The flattened rows are unflattened
    # because each generated task returns one row per method.
    task_to_rows = {}
    completed_batch_ids = set()
    for batch_id, batch in enumerate(batches):
        if checkpoint_root is None or not resume_checkpoints:
            continue
        path = checkpoint_root / f"simulation_{fingerprint}_batch_{batch_id:05d}.pkl"
        if not path.exists():
            continue
        first = batch_id * cp_size
        flat_rows = _read_simulation_checkpoint(path, fingerprint,
                                                list(range(first, first + len(batch))))
        if flat_rows is None:
            continue
        for task_index, rows_for_task in zip(range(first, first + len(batch)),
                                             _split_rows_by_task(flat_rows, len(batch), len(methods))):
            task_to_rows[task_index] = rows_for_task
        completed_batch_ids.add(batch_id)

    pending = [(i, task) for i, task in enumerate(tasks) if i not in task_to_rows]
    workers = effective_n_jobs(n_jobs)
    backend_label = "LokyBackend" if backend == "loky" else f"{str(backend).title()}Backend"
    print(f"[Parallel(n_jobs={n_jobs})]: Using backend {backend_label} with {workers} concurrent workers.")
    total_tasks = len(tasks)
    done_tasks = len(task_to_rows)
    progress_step = max(1, int(progress_interval))
    started = time.time()
    last_report = done_tasks
    if done_tasks:
        print(f"[Parallel(n_jobs={n_jobs})]: Resuming {done_tasks} completed tasks; {len(pending)} remain.")

    if pending:
        parallel_kwargs = dict(n_jobs=n_jobs, backend=backend, verbose=0,
                               batch_size=joblib_batch_size, pre_dispatch=pre_dispatch,
                               return_as="generator_unordered")
        thread_context = threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()
        with thread_context:
            with Parallel(**parallel_kwargs) as pool:
                calls = (
                    delayed(_one_replication_indexed)(
                        task_index, task, n, p, methods, l1, l2, list(alpha_values),
                        cv, seed
                    )
                    for task_index, task in pending
                )
                for task_index, rows_for_task in pool(calls):
                    task_index = int(task_index)
                    task_to_rows[task_index] = rows_for_task
                    done_tasks += 1
                    if done_tasks == total_tasks or done_tasks - last_report >= progress_step:
                        elapsed = time.time() - started
                        rate = done_tasks / elapsed if elapsed > 0 else 0.0
                        eta = (total_tasks - done_tasks) / rate if rate > 0 else float("nan")
                        print(f"[Parallel(n_jobs={n_jobs})]: Done {done_tasks} tasks"
                              f"      | elapsed: {_format_elapsed(elapsed)}"
                              f" | ETA: {_format_elapsed(eta)}")
                        last_report = done_tasks

                    # Save a checkpoint once every task in its group has returned.
                    batch_id = task_index // cp_size
                    batch = batches[batch_id]
                    first = batch_id * cp_size
                    batch_ids = range(first, first + len(batch))
                    if checkpoint_root is not None and batch_id not in completed_batch_ids \
                            and all(i in task_to_rows for i in batch_ids):
                        batch_rows = []
                        for i in batch_ids:
                            batch_rows.extend(task_to_rows[i])
                        path = checkpoint_root / f"simulation_{fingerprint}_batch_{batch_id:05d}.pkl"
                        _atomic_pickle_write(path, {
                            "fingerprint": fingerprint,
                            "task_indices": list(batch_ids),
                            "rows": batch_rows,
                        })
                        completed_batch_ids.add(batch_id)
                        progress = {
                            "fingerprint": fingerprint,
                            "completed_batches": int(len(completed_batch_ids)),
                            "total_batches": int(len(batches)),
                            "completed_generator_tasks": int(done_tasks),
                            "total_generator_tasks": int(total_tasks),
                            "method_count": int(len(methods)),
                            "method_level_rows_completed": int(done_tasks * len(methods)),
                        }
                        (checkpoint_root / f"simulation_{fingerprint}_progress.json").write_text(
                            json.dumps(progress, indent=2))
    else:
        elapsed = time.time() - started
        print(f"[Parallel(n_jobs={n_jobs})]: Done {done_tasks} tasks"
              f"      | elapsed: {_format_elapsed(elapsed)} | ETA: 0.0s")

    rows = []
    for task_index in range(total_tasks):
        rows.extend(task_to_rows[task_index])
    return pd.DataFrame(rows)

SUMMARY_METRICS = ["nb_nll", "nb_nll_common_phi", "poisson_deviance", "mae", "rmse", "msle",
                   "median_abs_log_error", "max_prediction", "prediction_guard_violation",
                   "calibration_slope", "calibration_intercept", "prediction_spread_log1p", "coefficient_mse",
                   "coefficient_mse_rel_zero", "selection_f1", "selection_recall",
                   "selection_precision", "hamming_distance", "hamming_fraction", "dispersion_error",
                   "phi_hat", "n_active", "curvature_margin", "schur_margin", "hbb_margin",
                   "stationarity_residual", "runtime_s", "diagnostic_runtime_s", "converged",
                   "tuning_at_endpoint"]


def _summarize_records(df, keys, count_name, metric_cols=None, robust=False):
    metrics = SUMMARY_METRICS if metric_cols is None else metric_cols
    rows = []
    for key, sub in df.groupby(keys, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(keys, key)); rec[count_name] = len(sub)
        for metric in metrics:
            if metric not in sub:
                continue
            x = pd.to_numeric(sub[metric], errors='coerce').astype(float)
            x = x[np.isfinite(x)]
            rec[metric+'_n'] = len(x)
            rec[metric+'_mean'] = float(x.mean()) if len(x) else np.nan
            rec[metric+'_se'] = float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else np.nan
            if robust:
                rec[metric+'_median'] = float(x.median()) if len(x) else np.nan
                rec[metric+'_q25'] = float(x.quantile(0.25)) if len(x) else np.nan
                rec[metric+'_q75'] = float(x.quantile(0.75)) if len(x) else np.nan
        for prefix, column in [('curvature', 'curvature_margin'), ('schur', 'schur_margin')]:
            if column not in sub:
                continue
            vals = pd.to_numeric(sub[column], errors='coerce')
            valid = np.isfinite(vals)
            if prefix == 'schur':
                valid &= sub['schur_testable'].eq(True)
            indicators = (vals[valid] > 0).astype(float)
            rec[prefix+'_testable_n'] = int(valid.sum())
            rec[prefix+'_nan_n'] = int((~valid).sum())
            rec[prefix+'_positive_n'] = int(indicators.sum())
            rec[prefix+'_pos_frac'] = float(indicators.mean()) if len(indicators) else np.nan
            rec[prefix+'_pos_frac_se'] = (float(indicators.std(ddof=1)/np.sqrt(len(indicators)))
                                          if len(indicators)>1 else np.nan)
            reason = prefix+'_reason'
            if reason in sub:
                rec[prefix+'_excluded_reasons'] = json.dumps(
                    sub.loc[~valid, reason].value_counts().to_dict(), sort_keys=True)
        rec['converged_rate'] = rec.get('converged_mean', np.nan)
        rec['converged_rate_se'] = rec.get('converged_se', np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_simulation(df, metric_cols=None) -> pd.DataFrame:
    keys = [c for c in ("n", "p", "signal_scale", "rho_arm", "phi_arm", "generator", "method") if c in df]
    return _summarize_records(df, keys, "n_reps", metric_cols)


def summarize_simulation_balanced(df, metric_cols=None) -> pd.DataFrame:
    """Equal-weight scenario summary, alongside pooled replication averages."""
    cell_cols = [c for c in ("n", "p", "rho_arm", "phi_arm", "generator") if c in df]
    metrics = SUMMARY_METRICS if metric_cols is None else metric_cols
    metrics = [m for m in metrics if m in df.columns]
    rows = []
    by = ["signal_scale", "method"] if "signal_scale" in df else ["method"]
    for key, sub in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, key))
        rec["n_scenarios"] = int(sub.groupby(cell_cols).ngroups)
        cell_means = sub.groupby(cell_cols, dropna=False)[metrics].mean(numeric_only=True)
        for metric in metrics:
            if metric in cell_means:
                values = pd.to_numeric(cell_means[metric], errors="coerce").dropna()
                rec[f"{metric}_balanced_mean"] = float(values.mean()) if len(values) else np.nan
                rec[f"{metric}_balanced_se"] = (
                    float(values.std(ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1 else np.nan
                )
        rows.append(rec)
    return pd.DataFrame(rows)


def simulation_cell_manifest(df) -> pd.DataFrame:
    """Cell-level replication manifest used to audit reported totals."""
    keys = [c for c in ("n", "p", "signal_scale", "rho_arm", "phi_arm", "generator") if c in df]
    return (df.groupby(keys, dropna=False)
              .agg(n_reps=("rep", "nunique"), n_fits=("method", "size"),
                   n_methods=("method", "nunique"))
              .reset_index())


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_artifact_manifest(outdir, names):
    records = []
    for name in names:
        path = Path(outdir) / name
        if path.exists() and path.is_file():
            records.append({"file": name, "bytes": path.stat().st_size,
                            "sha256": _sha256_file(path)})
    Path(outdir, "artifact_manifest.json").write_text(json.dumps({
        "pipeline": "dacbr31", "files": records
    }, indent=2))
    return records


def estimate_common_phi(y, offset=None, phi_min=1e-3, phi_max=50.0):
    """Estimate shared evaluation dispersion from an offset-only null model."""
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("y must contain finite nonnegative counts")
    if offset is None:
        mu = np.full(y.size, max(float(y.mean()), _MU_MIN), dtype=np.float64)
    else:
        off = np.asarray(offset, dtype=np.float64)
        if off.shape != y.shape or not np.isfinite(off).all():
            raise ValueError("offset must be finite and match y")
        exposure = float(np.exp(np.clip(off, -_ETA_MAX, _ETA_MAX)).sum())
        total = float(y.sum())
        b0 = math.log(total) - math.log(exposure) if total > 0 and exposure > 0 else math.log(_MU_MIN)
        mu = mu_from_eta(np.clip(off + b0, -_ETA_MAX, _ETA_MAX))
    return float(profile_phi(y, mu, phi_min, phi_max))


def _split_indices(n, split_seed, test_frac):
    perm = np.random.default_rng(split_seed).permutation(n)
    nte = max(1, int(round(test_frac * n)))
    return perm[nte:], perm[:nte]          # train, test


def _expand_axis(values, side, decades, log_scale=True, bounds=None):
    """Add grid points beyond one edge of a tuning axis (same log spacing)."""
    v = np.unique(np.asarray(values, float))
    if log_scale:
        lv = np.log10(v)
        step = float(np.median(np.diff(lv))) if len(lv) > 1 else 1.0
        n_add = max(1, int(round(decades / step)))
        extra = (lv.max() + step * np.arange(1, n_add + 1) if side == "high"
                 else lv.min() - step * np.arange(1, n_add + 1))
        return np.unique(np.r_[v, 10.0 ** extra])
    cand = bounds["high"] if side == "high" else bounds["low"]
    keep = [c for c in cand if (c > v.max() if side == "high" else c < v.min())]
    return np.unique(np.r_[v, keep])


def _expanded_grids(grids, endpoints, penalty, decades):
    new = {k: np.asarray(v, float).copy() for k, v in grids.items()}
    for flag in endpoints:
        axis, side = flag.split(":")
        if axis == "lambda1":
            new["lambda1"] = _expand_axis(new["lambda1"], side, decades)[::-1]   # keep descending
        elif axis == "lambda2":
            key = "concave_lambda2" if penalty in ("mcp", "scad") else "lambda2"
            new[key] = _expand_axis(new[key], side, decades)
        elif axis == "alpha":
            new["alpha"] = _expand_axis(new["alpha"], side, 0, log_scale=False,
                                        bounds={"low": [0.05, 0.01], "high": [0.999]})
    changed = any(len(new[k]) != len(np.asarray(grids[k])) for k in grids)
    return new, changed


def _real_split_method_task(split_seed, method, X_raw, y, offset, lambda1_grid,
                            lambda2_grid, alpha_grid, cv, test_frac, fit_kwargs=None,
                            protocol="nested_adaptive", max_rounds=2, expand_decades=2.0):
    """One method on one repeated split.

    protocol='nested_adaptive' (primary): the method is tuned by inner CV on the
    pre-specified grid; if the selected value lies on a grid edge, that axis is
    extended beyond the edge and inner CV is rerun on the enlarged grid (at most
    `max_rounds` times). Only the outer TRAINING sample is used, so the outer
    test set never informs the grid. The first-round fit on the pre-specified
    grid is returned as well ('fixed_initial_grid') for the sensitivity analysis.
    protocol='fixed': pre-specified grid only.
    """
    family, penalty, label = method
    tr, te = _split_indices(len(y), split_seed, test_frac)
    Xtr, Xte = _take_rows(X_raw, tr), _take_rows(X_raw, te)
    offtr = None if offset is None else np.asarray(offset)[tr]
    offte = None if offset is None else np.asarray(offset)[te]
    common_phi = estimate_common_phi(y[tr], offtr)
    base_fk = dict(fit_kwargs or {})
    grids = {"lambda1": np.asarray(lambda1_grid, float), "lambda2": np.asarray(lambda2_grid, float),
             "alpha": np.asarray(alpha_grid, float),
             "concave_lambda2": np.asarray(base_fk.pop("concave_lambda2_grid", CONCAVE_LAMBDA2_GRID), float)}

    def _one(g):
        sink = []
        fk = dict(base_fk); fk["concave_lambda2_grid"] = g["concave_lambda2"]
        row = _fit_and_score(family, penalty, label, Xtr, y[tr], Xte, y[te], None, None,
                             g["lambda1"], g["lambda2"], list(g["alpha"]), cv, split_seed,
                             common_phi=common_phi, offset_tr=offtr, offset_te=offte,
                             prediction_sink=sink, split_id=split_seed,
                             test_index=te, fit_kwargs=fk)
        row.update(split=int(split_seed), n_train=len(tr), n_test=len(te))
        pr = pd.concat(sink, ignore_index=True) if sink else pd.DataFrame()
        pr["common_phi"] = common_phi
        return row, pr

    def _grid_json(g):
        return json.dumps({k: [float(x) for x in np.asarray(v)] for k, v in g.items()})

    row0, pr0 = _one(grids)
    row0.update(grid_protocol="fixed_initial_grid", grid_expansion_rounds=0, final_grid=_grid_json(grids))
    pr0["grid_protocol"] = "fixed_initial_grid"
    if protocol != "nested_adaptive":
        return int(split_seed), label, [row0], [pr0]
    row, pr, g, rounds = row0, pr0, grids, 0
    while rounds < int(max_rounds):
        ends = json.loads(row.get("tuning_endpoints", "[]") or "[]")
        if int(row.get("n_active", 1)) == 0:
            # An empty model is unchanged by more penalty, and lambda2/alpha are
            # irrelevant for it; only a lower lambda1 edge can matter.
            ends = [e for e in ends if e == "lambda1:low"]
        if not ends:
            break
        g_new, changed = _expanded_grids(g, ends, penalty, expand_decades)
        if not changed:
            break
        g, rounds = g_new, rounds + 1
        row, pr = _one(g)
    row = dict(row)
    row.update(grid_protocol="nested_adaptive", grid_expansion_rounds=rounds, final_grid=_grid_json(g),
               endpoint_after_expansion=bool(json.loads(row.get("tuning_endpoints", "[]") or "[]")))
    pr = pr.copy(); pr["grid_protocol"] = "nested_adaptive"
    return int(split_seed), label, [row0, row], [pr0, pr]


def _slug(text):
    return "".join(ch if ch.isalnum() else "_" for ch in str(text))


def _real_fingerprint(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def run_real_data_application(csv_path, response_col, predictor_cols=None,
                              n_splits=25, test_frac=0.25, seed=20260729, methods=None,
                              lambda1_n=15, lambda2_n=8, alpha_grid=(0.3, 0.5, 0.7, 0.9),
                              cv=5, n_jobs=-1, backend="loky", offset_col=None,
                              fit_kwargs=None,
                              feature_transform="log1p",
                              lambda1_log10_range=REAL_LAMBDA1_LOG10_RANGE,
                              lambda2_log10_range=REAL_LAMBDA2_LOG10_RANGE,
                              checkpoint_dir=None, stage="nested_adaptive",
                              progress_interval=1, protocol="nested_adaptive",
                              max_rounds=2, expand_decades=2.0) -> Dict[str, pd.DataFrame]:
    """Repeated random-split evaluation with (split x method) parallelism and
    per-task checkpoints. See DACBR32 for the statistical protocol; fits are
    identical, only scheduling and resumability changed."""
    methods = DEFAULT_METHODS if methods is None else methods
    df = pd.read_csv(csv_path)
    if response_col not in df.columns:
        raise KeyError(f"response column {response_col!r} not in the data")
    y = df[response_col].to_numpy(dtype=np.float64)
    offset = None
    if offset_col is not None:
        if offset_col not in df.columns:
            raise KeyError(f"offset column {offset_col!r} not in the data")
        offset = df[offset_col].to_numpy(dtype=np.float64)
        if not np.isfinite(offset).all():
            raise ValueError("offset must contain finite values")
    if predictor_cols is None:
        predictor_cols = [c for c in df.columns if c not in {response_col, offset_col}]
    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y != np.floor(y)):
        raise ValueError("response must contain finite nonnegative integer counts")
    X_raw = df[predictor_cols].apply(pd.to_numeric, errors="raise").copy()
    if feature_transform in (None, "none", "identity"):
        pass
    elif feature_transform == "log1p":
        if (X_raw.to_numpy(dtype=float) < 0).any():
            raise ValueError("log1p feature transform requires nonnegative predictors")
        X_raw = np.log1p(X_raw.astype(np.float64))
    else:
        raise ValueError("feature_transform must be one of None, 'identity', or 'log1p'")
    n = len(y)
    response_summary = {
        "n": n, "mean": float(y.mean()), "variance": float(y.var(ddof=1)),
        "variance_to_mean_ratio": float(y.var(ddof=1) / y.mean()),
        "zero_proportion": float(np.mean(y == 0)),
    }
    l1_hi, l1_lo = map(float, lambda1_log10_range)
    l2_lo, l2_hi = map(float, lambda2_log10_range)
    if l1_hi <= l1_lo or l2_hi <= l2_lo:
        raise ValueError("lambda1 range must be high-to-low and lambda2 range low-to-high")
    lambda1_grid = np.logspace(l1_hi, l1_lo, lambda1_n)
    lambda2_grid = np.logspace(l2_lo, l2_hi, lambda2_n)
    split_seeds = [int(seed + 7919 * k) for k in range(n_splits)]

    fp = _real_fingerprint({
        "pipeline": "DACBR33", "stage": stage, "data_sha256": _sha256_file(Path(csv_path)),
        "response": response_col, "predictors": list(predictor_cols), "offset": offset_col,
        "transform": feature_transform, "splits": split_seeds, "test_frac": test_frac, "cv": cv,
        "lambda1": lambda1_grid.tolist(), "lambda2": lambda2_grid.tolist(),
        "alpha": [float(a) for a in alpha_grid], "methods": [list(m) for m in methods],
        "fit_kwargs": fit_kwargs, "protocol": protocol, "max_rounds": max_rounds,
        "expand_decades": expand_decades})
    cp_root = None
    if checkpoint_dir is not None:
        cp_root = Path(checkpoint_dir) / f"{stage}_{fp}"
        cp_root.mkdir(parents=True, exist_ok=True)

    tasks = [(s, m) for s in split_seeds for m in methods]
    results = {}
    if cp_root is not None:
        for s, m in tasks:
            path = cp_root / f"split_{s}_{_slug(m[2])}.pkl"
            if path.exists():
                try:
                    with path.open("rb") as fh:
                        obj = pickle.load(fh)
                    if obj.get("fingerprint") == fp:
                        results[(s, m[2])] = (obj["rows"], obj["predictions"])
                except Exception:
                    pass
    pending = [(s, m) for s, m in tasks if (s, m[2]) not in results]
    print(f"[real:{stage}] {len(tasks)} split-by-method fits; {len(results)} restored from "
          f"checkpoints, {len(pending)} to run.")

    def _store(split_seed, label, rows_, preds_):
        results[(split_seed, label)] = (rows_, preds_)
        if cp_root is not None:
            _atomic_pickle_write(cp_root / f"split_{split_seed}_{_slug(label)}.pkl",
                                 {"fingerprint": fp, "rows": rows_, "predictions": preds_})

    if pending:
        started, done, total = time.time(), len(results), len(tasks)
        step = max(1, int(progress_interval))
        call_args = (X_raw, y, offset, lambda1_grid, lambda2_grid, alpha_grid, cv, test_frac, fit_kwargs,
                     protocol, max_rounds, expand_decades)

        def _report():
            elapsed = time.time() - started
            new = done - (total - len(pending))
            rate = new / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else float("nan")
            print(f"[real:{stage}] Done {done}/{total} fits | elapsed: {_format_elapsed(elapsed)}"
                  f" | ETA: {_format_elapsed(eta)}")

        if n_jobs == 1:
            for s, m in pending:
                _store(*_real_split_method_task(s, m, *call_args))
                done += 1
                if done % step == 0 or done == total:
                    _report()
        else:
            def _parallel(kw):
                nonlocal done
                thread_context = threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()
                with thread_context:
                    with Parallel(return_as="generator_unordered", **kw) as pool:
                        todo = [(s, m) for s, m in pending if (s, m[2]) not in results]
                        for out in pool(delayed(_real_split_method_task)(s, m, *call_args) for s, m in todo):
                            _store(*out)
                            done += 1
                            if done % step == 0 or done == total:
                                _report()
            try:
                _parallel(dict(n_jobs=n_jobs, backend=backend))
            except (pickle.PicklingError, BrokenProcessPool) as exc:
                print(f"loky real-data backend failed ({type(exc).__name__}); continuing with threads")
                _parallel(dict(n_jobs=n_jobs, prefer="threads"))

    rows, preds = [], []
    for s, m in tasks:                       # deterministic order: split, then method
        rws, prs = results[(s, m[2])]
        rows.extend(rws)
        preds.extend([p for p in prs if p is not None and not p.empty])
    all_raw = pd.DataFrame(rows)
    all_pred = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    primary = "nested_adaptive" if protocol == "nested_adaptive" else "fixed_initial_grid"
    raw = all_raw[all_raw["grid_protocol"].eq(primary)].reset_index(drop=True)
    predictions = all_pred[all_pred["grid_protocol"].eq(primary)].reset_index(drop=True)
    initial_raw = all_raw[all_raw["grid_protocol"].eq("fixed_initial_grid")].reset_index(drop=True)
    initial_pred = all_pred[all_pred["grid_protocol"].eq("fixed_initial_grid")].reset_index(drop=True)
    summary = _summarize_records(raw, ["method"], "n_splits")
    return {
        "initial_raw": initial_raw, "initial_predictions": initial_pred,
        "raw": raw,
        "summary": summary,
        "response_summary": pd.DataFrame([response_summary]),
        "predictor_names": list(predictor_cols),
        "feature_transform": feature_transform or "identity",
        "lambda1_grid": lambda1_grid,
        "lambda2_grid": lambda2_grid,
        "predictions": predictions,
        "fingerprint": fp,
    }


def preprocess_bci_counts(csv_path, response_col, outdir, id_candidates=("plot_id", "plot", "site", "Plot"),
                          min_plots_present=1):
    """Re-process the user's BCI count table before any split.

    Steps (all response-free and split-free, so no information leaks):
      1. read the table; identify the plot identifier column and normalise it to
         strings 'plot_001', ...; unnamed index columns are dropped;
      2. every other column must be a finite, non-negative integer count;
      3. the response column must exist; it is excluded from the predictors;
      4. species with zero total abundance, constant species, and species
         present in fewer than `min_plots_present` plots are dropped
         (default 1, i.e. only all-zero columns);
      5. the cleaned table (plot_id, response, predictors, raw counts) is written
         to outdir/bci_counts_reprocessed.csv with a JSON report.
    The log1p transform and the training-split-only centring/scaling are applied
    later, inside the split loop.
    """
    df = pd.read_csv(csv_path)
    report = {"source": str(Path(csv_path).resolve()), "source_sha256": _sha256_file(Path(csv_path)),
              "n_rows_read": int(len(df)), "n_columns_read": int(df.shape[1])}
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    df = df.drop(columns=unnamed)
    id_col = next((c for c in id_candidates if c in df.columns), None)
    if id_col is None:
        df.insert(0, "plot_id", [f"plot_{i + 1:03d}" for i in range(len(df))])
        id_col = "plot_id"
        report["plot_id"] = "created from row order"
    else:
        ids = df[id_col]
        if pd.api.types.is_numeric_dtype(ids):
            df[id_col] = [f"plot_{int(v):03d}" for v in ids]
        else:
            df[id_col] = ids.astype(str).str.strip()
        if id_col != "plot_id":
            df = df.rename(columns={id_col: "plot_id"})
        report["plot_id"] = f"normalised from column {id_col!r}"
    if not df["plot_id"].is_unique:
        raise ValueError("plot identifiers are not unique")
    if response_col not in df.columns:
        raise KeyError(f"response column {response_col!r} not found in {csv_path}")
    counts = df.drop(columns=["plot_id"]).apply(pd.to_numeric, errors="coerce")
    bad = [c for c in counts if counts[c].isna().any()]
    if bad:
        raise ValueError(f"missing or non-numeric values in columns {bad[:10]}")
    arr = counts.to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr != np.floor(arr)).any():
        raise ValueError("all species columns must hold finite non-negative integer counts")
    y = counts[response_col]
    preds = counts.drop(columns=[response_col])
    present = (preds > 0).sum(axis=0)
    drop_zero = [c for c in preds if float(preds[c].sum()) == 0.0]
    drop_const = [c for c in preds if c not in drop_zero and float(preds[c].std()) == 0.0]
    drop_rare = [c for c in preds if c not in drop_zero + drop_const and int(present[c]) < int(min_plots_present)]
    keep = [c for c in preds if c not in set(drop_zero + drop_const + drop_rare)]
    out = pd.concat([df[["plot_id"]].reset_index(drop=True), y.astype(int).reset_index(drop=True),
                     preds[keep].astype(int).reset_index(drop=True)], axis=1)
    path = Path(outdir) / "bci_counts_reprocessed.csv"
    out.to_csv(path, index=False)
    report.update({
        "response_col": response_col, "n_plots": int(len(out)), "n_predictors": int(len(keep)),
        "dropped_all_zero": drop_zero, "dropped_constant": drop_const,
        "dropped_rare": drop_rare, "min_plots_present": int(min_plots_present),
        "response_mean": float(y.mean()), "response_variance": float(y.var(ddof=1)),
        "response_vmr": float(y.var(ddof=1) / y.mean()), "response_min": int(y.min()),
        "response_max": int(y.max()), "response_zero_fraction": float((y == 0).mean()),
        "predictor_prevalence_min": int(present[keep].min()) if keep else None,
        "predictor_prevalence_median": float(present[keep].median()) if keep else None,
        "feature_transform": "log1p(count), then centring/scaling learned on each training split",
        "output": str(path.resolve()),
    })
    (Path(outdir) / "bci_preprocessing_report.json").write_text(json.dumps(report, indent=2))
    return path, keep, report


SIM_TEST_METRICS = ["coefficient_mse", "selection_f1", "selection_recall", "hamming_distance",
                    "dispersion_error", "poisson_deviance", "nb_nll", "nb_nll_common_phi",
                    "mae", "rmse", "msle", "n_active"]


def _holm_table(rows, alpha=0.05):
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    p = pd.to_numeric(out['p_raw'], errors='coerce').to_numpy(float)
    good = np.isfinite(p)
    safe = np.where(good, p, 1.0)
    order = np.argsort(safe, kind='stable')
    adjusted = np.minimum(1.0, np.maximum.accumulate(safe[order]*(len(p)-np.arange(len(p)))))
    inv = np.empty(len(p), float); inv[order] = adjusted
    out['p_holm'] = np.where(good, inv, np.nan)
    out['family_size'] = len(p)
    out['significant_holm'] = out['p_holm'].lt(alpha)
    return out


def tost_paired(a, b, margin=None, alpha=0.05, resample_ratio=None):
    """Paired t-TOST for mean(a-b); intersection-union p=max(pL,pU).

    Tests a mean NLL difference, unlike the Wilcoxon signed-rank target.
    Split-level inference is conditional on this fixed dataset; it does not
    treat repeated overlapping splits as independent sampled patients.
    """
    if margin is None or not np.isfinite(float(margin)) or float(margin) <= 0:
        raise ValueError('a positive, externally fixed TOST margin is required')
    margin = float(margin)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError('paired arrays must have the same shape')
    valid = np.isfinite(a) & np.isfinite(b)
    d = a[valid]-b[valid]; n = len(d)
    out = dict(n_pairs=n, mean_difference=np.nan, difference_se=np.nan,
               ci90_low=np.nan, ci90_high=np.nan, p_lower=np.nan, p_upper=np.nan,
               p_raw=np.nan, equivalent_raw=False, margin=margin)
    if n < 2:
        return out
    mean, se = float(d.mean()), float(d.std(ddof=1)/np.sqrt(n))
    if resample_ratio is not None:
        se = float(d.std(ddof=1) * math.sqrt(1.0 / n + float(resample_ratio)))
    if se == 0:
        pl, pu = float(mean <= -margin), float(mean >= margin)
        half = 0.0
    else:
        pl = float(stats.t.sf((mean+margin)/se, n-1))
        pu = float(stats.t.cdf((mean-margin)/se, n-1))
        half = float(stats.t.ppf(1-alpha, n-1)*se)
    out.update(mean_difference=mean, difference_se=se, ci90_low=mean-half,
               ci90_high=mean+half, p_lower=pl, p_upper=pu, p_raw=max(pl,pu),
               equivalent_raw=max(pl,pu)<alpha)
    return out


def corrected_resampled_t(d, n_train, n_test):
    """Nadeau-Bengio corrected resampled t for J overlapping train/test splits.

    Var(mean d) is estimated by (1/J + n_test/n_train) * s_d^2; two-sided p on
    J - 1 degrees of freedom.
    """
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    J = len(d)
    if J < 2 or not n_train:
        return np.nan, np.nan, np.nan
    var = float(d.var(ddof=1))
    mean = float(d.mean())
    if var == 0.0:
        return (0.0 if mean == 0.0 else np.inf), float(mean == 0.0), 0.0
    se = math.sqrt((1.0 / J + float(n_test) / float(n_train)) * var)
    t = mean / se
    return float(t), float(2.0 * stats.t.sf(abs(t), J - 1)), float(se)


def _paired_rows(df, context, id_col, metrics, reference, equivalence=False,
                 tost_margin=None, tost_margin_rule=None, test="wilcoxon"):
    """Paired comparisons of ``reference`` against every other method present.

    test='wilcoxon': independent Monte Carlo replications.
    test='corrected_t': overlapping repeated splits (Nadeau-Bengio); the
    uncorrected Wilcoxon p-value is kept as a secondary column only.
    """
    rows = []
    groups = df.groupby(context, dropna=False) if context else [((), df)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        tags = dict(zip(context, key))
        n_tr = float(pd.to_numeric(group["n_train"], errors="coerce").median()) if "n_train" in group else np.nan
        n_te = float(pd.to_numeric(group["n_test"], errors="coerce").median()) if "n_test" in group else np.nan
        expected = _ordered_methods(group.method.dropna().unique(), exclude=(reference,))
        for metric in metrics:
            ref = group.loc[group.method.eq(reference), [id_col]+([metric] if metric in group else [])]
            if metric not in ref: ref = ref.assign(**{metric: np.nan})
            for method in expected:
                other = group.loc[group.method.eq(method), [id_col]+([metric] if metric in group else [])]
                if metric not in other: other = other.assign(**{metric: np.nan})
                pair = ref.merge(other, on=id_col, how='outer', suffixes=('_ref','_other'), validate='one_to_one')
                a = pd.to_numeric(pair[metric+'_ref'], errors='coerce').to_numpy(float)
                b = pd.to_numeric(pair[metric+'_other'], errors='coerce').to_numpy(float)
                ok = np.isfinite(a)&np.isfinite(b)
                d = a[ok]-b[ok]
                rec = dict(tags, metric=metric, reference=reference, method=method,
                           n_pairs=int(ok.sum()), n_missing_pairs=int((~ok).sum()),
                           ref_mean=float(a[ok].mean()) if ok.any() else np.nan,
                           other_mean=float(b[ok].mean()) if ok.any() else np.nan,
                           mean_difference=float(d.mean()) if len(d) else np.nan,
                           median_difference=float(np.median(d)) if len(d) else np.nan,
                           difference_se=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else np.nan)
                if equivalence:
                    if tost_margin is None:
                        raise ValueError('TOST requires an externally fixed margin')
                    ratio = (n_te / n_tr) if (test == "corrected_t" and n_tr > 0) else None
                    rec.update(tost_paired(a, b, margin=float(tost_margin), resample_ratio=ratio))
                    if tost_margin_rule is not None:
                        rec['margin_rule'] = tost_margin_rule
                    rec['test'] = 'paired_t_TOST' + ('_corrected' if ratio is not None else '')
                else:
                    p_w = np.nan
                    if len(d) >= 5:
                        p_w = 1.0 if np.all(d == 0.0) else float(stats.wilcoxon(
                            d, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
                    if test == "corrected_t":
                        t_stat, p, se_c = corrected_resampled_t(d, n_tr, n_te)
                        q = float(stats.t.ppf(0.975, len(d) - 1)) if len(d) > 1 else np.nan
                        rec.update(p_raw=p, t_corrected=t_stat, difference_se_corrected=se_c,
                                   ci95_low=rec['mean_difference'] - q * se_c,
                                   ci95_high=rec['mean_difference'] + q * se_c,
                                   p_wilcoxon_uncorrected=p_w,
                                   test='Nadeau-Bengio corrected resampled t (approximate)')
                    else:
                        q = float(stats.t.ppf(0.975, len(d) - 1)) if len(d) > 1 else np.nan
                        se = rec['difference_se']
                        rec.update(p_raw=p_w, test='paired_Wilcoxon',
                                   ci95_low=rec['mean_difference'] - q * se,
                                   ci95_high=rec['mean_difference'] + q * se)
                    high = metric in ('selection_f1','selection_recall','selection_precision')
                    mean = rec['mean_difference']
                    rec['direction'] = (
                        'unavailable' if not np.isfinite(mean) else 'tie' if mean == 0 else
                        'reference better' if ((mean>0) == high) else 'reference worse')
                rows.append(rec)
    return rows


def _sim_context(df):
    return [c for c in ('n','p','signal_scale','rho_arm','phi_arm','generator') if c in df]


def paired_tests(df, reference='DA-CBR', metrics=None, lower_is_better=None):
    return _holm_table(_paired_rows(df, _sim_context(df), 'rep',
                                    SIM_TEST_METRICS if metrics is None else metrics, reference))


def _tost_not_run():
    return pd.DataFrame([{"status": "not_run",
                          "reason": "no externally pre-specified margin (CONFIG['tost_margin_nll'] is None); "
                                    "the data-derived 0.5 x SD margin is no longer used"}])


def equivalence_tests_simulation(df, reference='DA-CBR', margin=None):
    """TOST on held-out NB NLL against an externally fixed margin only."""
    if margin is None:
        return _tost_not_run()
    rule = f'fixed external margin {float(margin):g} nats per held-out observation'
    out = _holm_table(_paired_rows(df, _sim_context(df), 'rep', ['nb_nll'], reference, True,
                                    tost_margin=float(margin), tost_margin_rule=rule))
    if not out.empty:
        out['equivalent_holm'] = out['significant_holm']
    return out


def paired_tests_real(df, reference='DA-CBR', metrics=None):
    context = ['dataset'] if 'dataset' in df else []
    metrics = (['nb_nll', 'mae', 'poisson_deviance', 'nb_nll_common_phi', 'n_active']
               if metrics is None else metrics)
    return _holm_table(_paired_rows(df, context, 'split', metrics, reference, test="corrected_t"))


def equivalence_tests_real(df, reference='DA-CBR', margin=None):
    if margin is None:
        return _tost_not_run()
    context = ['dataset'] if 'dataset' in df else []
    rule = f'fixed external margin {float(margin):g} nats per held-out observation; corrected resampled SE'
    out = _holm_table(_paired_rows(df, context, 'split', ['nb_nll'], reference, True,
                                    tost_margin=float(margin), tost_margin_rule=rule,
                                    test="corrected_t"))
    if not out.empty:
        out['equivalent_holm'] = out['significant_holm']
    return out


# =======================================================================
# SECTION 9 -- Plotting
# =======================================================================
_METHOD_COLORS = {
    "DA-CBR": "#1b9e77", "NB Lasso": "#7570b3", "NB Elastic Net": "#e7298a",
    "NB Ridge": "#66a61e",
    "NB MCP+ridge": "#1f78b4", "NB SCAD+ridge": "#a6761d",
    REFIT_LABEL: "#66c2a5", NULL_LABEL: "#999999",
}


def _color_for(method: str) -> str:
    return _METHOD_COLORS.get(method, "#333333")


def plot_metric_by_generator(df, metric, ylabel, outpath, log_y=False):
    generators = sorted(df["generator"].unique())
    n = len(generators)
    ncols = int(np.ceil(n / 2)) if n > 1 else 1
    nrows = 2 if n > 1 else 1
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.6 * ncols, 3.7 * nrows),
                             squeeze=False)
    for idx, gen in enumerate(generators):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        sub = df[df["generator"] == gen].sort_values("method")
        methods = sub["method"].tolist()
        means = sub[f"{metric}_mean"].to_numpy()
        ses = sub[f"{metric}_se"].to_numpy()
        colors = [_color_for(m) for m in methods]
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=ses, capsize=3, color=colors,
               edgecolor="white", linewidth=0.8,
               error_kw=dict(ecolor="#333333", elinewidth=0.9, capthick=0.9))
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=35, ha="right")
        ax.set_title(gen.replace("_", " "))
        ax.set_ylabel(ylabel if c == 0 else "")
        ax.margins(x=0.02)
        if log_y:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)
    # hide unused panels (e.g. the 6th slot when there are 5 generators)
    for k in range(n, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r][c].set_visible(False)
    fig.suptitle(ylabel, fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath)
    plt.close(fig)


def compute_objective_traces(X, y, weights, pivot, alpha=0.5, lambda1=0.02, lambda2=0.5,
                             gamma_mcp=3.0, gamma_scad=3.7):
    """Fit every method once on the diagnostic data and return {label: objective_trace}.

    Each trace is that method's own penalized IRLS objective across outer iterations.
    Objectives differ across methods. Neither absolute objectives nor gaps are
    comparable loss scales. The gap is to the returned value, not a global optimum.
    """
    traces, phi_traces = {}, {}
    for family, penalty, label in DEFAULT_METHODS:
        if family == "dacbr":
            res = fit_dacbr(X, y, alpha, lambda1, lambda2, weights,
                            beta0_init=pivot.intercept, beta_init=pivot.coef, phi_init=pivot.phi)
        elif penalty in ("mcp", "scad"):
            res = fit_concave_glm(X, y, family, penalty, lambda1, lambda2,
                                  gamma=gamma_mcp if penalty == "mcp" else gamma_scad)
        else:
            res = fit_penalized_glm(X, y, family, penalty, lambda1, lambda2)
        traces[label] = list(res.objective_trace)
        phi_traces[label] = list(res.phi_trace)
    return traces, phi_traces


def _lambda1_path(X, y, family, penalty, lambda1_grid, lambda2, weights=None,
                  alpha=None, gamma=None, pivot=None):
    """Coefficient path over descending lambda1 at fixed lambda2 (and alpha/gamma),
    warm-started down the path exactly as the deployed fits and CV are."""
    lambdas = np.sort(lambda1_grid)[::-1]
    if family == "dacbr":
        results = _dacbr_lambda1_slice(X, y, alpha, lambdas, lambda2, weights, 1e-3, 50.0, {},
                                       pivot.intercept, pivot.coef, pivot.phi)
        coefs = np.array([r.coef for r in results])
    else:
        coefs = []
        b0, bi = 0.0, None
        for lam1 in lambdas:
            if penalty in ("mcp", "scad"):
                res = fit_concave_glm(X, y, family, penalty, lam1, lambda2, gamma=gamma,
                                      beta0_init=b0, beta_init=bi)
            else:
                res = fit_penalized_glm(X, y, family, penalty, lam1, lambda2,
                                        beta0_init=b0, beta_init=bi)
            coefs.append(res.coef.copy())
            if res.n_active > 0:
                b0, bi = res.intercept, res.coef
        coefs = np.array(coefs)
    return lambdas, coefs


def plot_objective_descent_all(traces, phi_traces, outpath):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for label, trace in traces.items():
        q = np.asarray(trace, float)
        if len(q) < 2 or not np.isfinite(q).all():
            continue
        if np.any(np.diff(q) > 1e-8):
            raise ValueError(f'{label}: accepted objective increased; inspect raw trace')
        gap = q-q[-1]
        if np.any(gap < -1e-8):
            raise ValueError(f'{label}: returned value exceeds an earlier objective')
        ax.plot(np.arange(len(q)), np.maximum(gap,1e-12), marker='o', ms=3,
                lw=1.4, color=_color_for(label), label=label)
    ax.set_yscale('log')
    ax.set(xlabel='outer IRLS iteration', ylabel='gap to returned objective (log scale)')
    ax.set_title('Accepted descent of each penalized criterion', fontsize=13, fontweight='semibold')
    ax.grid(alpha=.3, which='both')
    ax.legend(ncol=1, fontsize=8, loc='upper left', bbox_to_anchor=(1.02,1))
    inset = ax.inset_axes([1.08,.05,.42,.32])
    ph = np.asarray(phi_traces.get('DA-CBR',[]),float)
    if len(ph):
        inset.plot(np.arange(len(ph)),ph,color=_color_for('DA-CBR'),lw=1.2)
    inset.set(xlabel='iteration',ylabel=r'$\phi$')
    inset.set_title('DA-CBR dispersion',fontsize=9)
    inset.grid(alpha=.3)
    fig.text(.12,.015,'Each method uses its own objective; gap levels are not comparable. '
             'Zero gaps are displayed at 1e-12.',fontsize=8)
    fig.tight_layout(rect=(0,.055,.72,1))
    fig.savefig(outpath,dpi=200); plt.close(fig)


def plot_regularization_paths_all(X, y, weights, pivot, beta_true, outpath,
                                  lambda1_grid=None, alpha=0.5, lambda2=0.5):
    """Grid of lambda1 regularization paths, one panel per method. Coefficients in
    the true support are drawn in the method's colour; truly-zero coefficients in
    faint grey. NB Ridge is omitted (dense; no lambda1 selection path)."""
    from matplotlib.lines import Line2D
    lambda1_grid = default_lambda1_grid(n=40) if lambda1_grid is None else lambda1_grid
    path_methods = [(f, p, l) for (f, p, l) in DEFAULT_METHODS if p != "ridge"]
    true_active = set(np.where(beta_true != 0.0)[0].tolist())

    n = len(path_methods)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.2 * nrows), squeeze=False)
    for idx, (family, penalty, label) in enumerate(path_methods):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        if family == "dacbr":
            lambdas, coefs = _lambda1_path(X, y, "dacbr", None, lambda1_grid, lambda2,
                                           weights=weights, alpha=alpha, pivot=pivot)
        elif penalty in ("mcp", "scad"):
            lambdas, coefs = _lambda1_path(X, y, family, penalty, lambda1_grid, lambda2,
                                           gamma=3.0 if penalty == "mcp" else 3.7)
        else:
            lambdas, coefs = _lambda1_path(X, y, family, penalty, lambda1_grid, lambda2)
        for j in range(coefs.shape[1]):
            if j in true_active:
                ax.plot(lambdas, coefs[:, j], color=_color_for(label), linewidth=1.6, alpha=0.95)
            else:
                ax.plot(lambdas, coefs[:, j], color="0.75", linewidth=0.5, alpha=0.35)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.set_title(label)
        ax.grid(alpha=0.3, which="both")
        if c == 0:
            ax.set_ylabel(r"$\hat\beta_j$")
        if r == nrows - 1:
            ax.set_xlabel(r"$\lambda_1$ (log, decreasing $\rightarrow$)")
    for k in range(n, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r][c].set_visible(False)

    handles = [Line2D([0], [0], color="#333333", linewidth=1.8, label="coefficient in the true support (panel colour)"),
               Line2D([0], [0], color="0.75", linewidth=1.0, label="truly-zero coefficient")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle(r"Thresholding versus persistent shrinkage along the $\lambda_1$ path"
                 "\n" + r"Illustrative off-grid $\lambda_2=%.2g$ (Lasso uses $\lambda_2=10^{-8}$); $\alpha=%.1f$"
                 % (lambda2, alpha), fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    fig.savefig(outpath, dpi=200)
    plt.close(fig)



def plot_objective_trace(trace, outpath, title="DA-CBR objective descent"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(trace)), trace, marker="o", markersize=3, linewidth=1.2, color="#1b9e77")
    ax.set_xlabel("outer iteration")
    ax.set_ylabel("objective $Q_n(\\beta_0,\\beta,\\phi)$")
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_regularization_path(X, y, weights, alpha, lambda2, outpath,
                             beta0_init, beta_init, phi_init,
                             lambda1_grid=None, max_coefs_labeled=8):
    lambda1_grid = default_lambda1_grid(n=40) if lambda1_grid is None else lambda1_grid
    lambda1_desc = np.sort(lambda1_grid)[::-1]
    results = _dacbr_lambda1_slice(X, y, alpha, lambda1_desc, lambda2, weights, 1e-3, 50.0, {},
                                   beta0_init, beta_init, phi_init)
    coefs = np.array([r.coef for r in results])
    lambdas = np.array([r.lambda1 for r in results])
    ever_active = np.where(np.any(coefs != 0.0, axis=0))[0]
    if len(ever_active) > max_coefs_labeled:
        magnitude = np.max(np.abs(coefs[:, ever_active]), axis=0)
        ever_active = ever_active[np.argsort(-magnitude)[:max_coefs_labeled]]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for j in range(coefs.shape[1]):
        style = dict(linewidth=1.6, alpha=0.9) if j in ever_active else dict(linewidth=0.5, alpha=0.25, color="grey")
        ax.plot(lambdas, coefs[:, j], **style)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"$\lambda_1$ (log scale, decreasing $\rightarrow$)")
    ax.set_ylabel(r"$\hat\beta_j$")
    ax.set_title(f"DA-CBR regularization path ($\\alpha$={alpha}, $\\lambda_2$={lambda2:.3g})", fontsize=13)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_poisson_limit(gap_report, outpath):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(gap_report["phi_maxes"], gap_report["gaps"], marker="o", color="#d95f02")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"upper dispersion bound $\phi_{\max}$ (log scale, decreasing $\rightarrow$)")
    ax.set_ylabel(r"$|Q_n - Q_n^{\mathrm{Poisson}}|$")
    ax.set_title("Criterion-level convergence to the Poisson limit (Proposition 4)", fontsize=13)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_runtime_pareto(df, outpath):
    """Mean own-phi NLL against tuning+fit runtime, stratified by generator."""
    generators = list(df.generator.unique()) if 'generator' in df else [None]
    nc = min(3,len(generators)); nr = int(np.ceil(len(generators)/nc))
    fig,axes = plt.subplots(nr,nc,figsize=(4.4*nc,3.4*nr),squeeze=False)
    for ax,gen in zip(axes.flat,generators):
        sub = df if gen is None else df[df.generator.eq(gen)]
        points=[]
        for method,g in sub.groupby('method'):
            xy=g[['runtime_s','nb_nll']].apply(pd.to_numeric,errors='coerce').dropna()
            if xy.empty: continue
            avg=xy.mean(); se=xy.std(ddof=1)/np.sqrt(len(xy))
            points.append((avg.runtime_s,avg.nb_nll))
            ax.errorbar(avg.runtime_s,avg.nb_nll,xerr=se.runtime_s,yerr=se.nb_nll,
                        fmt='o',color=_color_for(method),label=method,capsize=2,ms=4)
        frontier=[]; best=np.inf
        for cost,loss in sorted(points):
            if loss < best: frontier.append((cost,loss)); best=loss
        if frontier:
            arr=np.asarray(frontier); ax.plot(arr[:,0],arr[:,1],':',color='0.5',lw=.8)
        ax.set_xscale('log'); ax.grid(which='both',alpha=.3)
        ax.set(xlabel='tuning + fit time (s)',ylabel='held-out NLL (own dispersion)',title=gen or 'real data')
    for ax in list(axes.flat)[len(generators):]: ax.set_visible(False)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='lower center',fontsize=8)
    fig.suptitle('Accuracy–cost trade-off across estimators',fontsize=13,fontweight='semibold')
    fig.tight_layout(rect=(0,.13,1,.94)); fig.savefig(outpath,dpi=200); plt.close(fig)


def plot_active_set_sizes(df, outpath):
    generators=list(df.generator.unique()) if 'generator' in df else [None]
    nc=min(3,len(generators)); nr=int(np.ceil(len(generators)/nc))
    fig,axes=plt.subplots(nr,nc,figsize=(4.4*nc,3.4*nr),squeeze=False)
    for ax,gen in zip(axes.flat,generators):
        sub=df if gen is None else df[df.generator.eq(gen)]
        methods=_ordered_methods(sub.method)
        data=[sub.loc[sub.method.eq(m),'n_active'].dropna().to_numpy() for m in methods]
        bp=ax.boxplot(data,patch_artist=True,tick_labels=methods,showfliers=False)
        for box,m in zip(bp['boxes'],methods): box.set_facecolor(_color_for(m)); box.set_alpha(.7)
        ax.tick_params(axis='x',rotation=45,labelsize=7)
        ax.set(ylabel='number of active predictors',title=gen or 'real data'); ax.grid(axis='y',alpha=.3)
    for ax in list(axes.flat)[len(generators):]: ax.set_visible(False)
    fig.suptitle('Model size across estimators',fontsize=13,fontweight='semibold')
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(outpath,dpi=200); plt.close(fig)


def plot_runtime(df, outpath):
    agg = df.groupby("method")["runtime_s"].agg(["mean", "std", "count"]).reset_index()
    agg["se"] = agg["std"] / np.sqrt(agg["count"])
    agg = agg.sort_values("mean")
    colors = [_color_for(m) for m in agg["method"]]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(agg))
    ax.bar(x, agg["mean"], yerr=agg["se"], capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(agg["method"], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("fit + CV runtime (s)")
    ax.set_title("Runtime by method", fontsize=13, fontweight="semibold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_real_data_comparison(summary, outpath, dataset_label="BCI ecological tree counts",
                              calibration=None, scheme_label="random"):
    """Held-out metric comparison on linear axes.

    Bars are means +/- split-level SE, diamonds are medians, and all panels
    share one method order (ascending median NB NLL). The last panel is the
    pooled observed-on-predicted calibration slope on the log1p scale
    (ideal 1); it is NA when a method's predictions are constant.
    """
    metrics_to_plot = ["nb_nll", "nb_nll_common_phi", "poisson_deviance", "mae", "rmse"]
    titles = {
        "nb_nll": "held-out NB NLL (own φ̂)",
        "nb_nll_common_phi": "held-out NB NLL (common φ)",
        "poisson_deviance": "Poisson deviance",
        "mae": "MAE",
        "rmse": "RMSE",
    }
    sub = summary.copy()
    order_col = "nb_nll_median" if "nb_nll_median" in sub else "nb_nll_mean"
    sub = sub.sort_values(order_col, na_position="last").reset_index(drop=True)
    methods = sub["method"].tolist()
    x = np.arange(len(methods))
    colors = [_color_for(m) for m in methods]
    fig, axes = plt.subplots(2, 3, figsize=(max(14, 1.25 * len(methods) + 4), 9.2), squeeze=False)
    for ax, metric in zip(axes.flat, metrics_to_plot):
        means = pd.to_numeric(sub[f"{metric}_mean"], errors="coerce").to_numpy(float)
        ses = pd.to_numeric(sub.get(f"{metric}_se", pd.Series(0.0, index=sub.index)),
                            errors="coerce").fillna(0.0).to_numpy(float)
        meds = (pd.to_numeric(sub[f"{metric}_median"], errors="coerce").to_numpy(float)
                if f"{metric}_median" in sub else np.full(len(sub), np.nan))
        ax.bar(x, np.where(np.isfinite(means), means, 0.0), yerr=np.where(np.isfinite(means), ses, 0.0),
               capsize=3, color=colors, edgecolor="white", linewidth=0.8,
               error_kw=dict(ecolor="#333333", elinewidth=0.9, capthick=0.9))
        ax.scatter(x, meds, marker="D", s=22, color="black", zorder=4, label="median")
        top = np.nanmax(np.concatenate([means + ses, meds])) if np.isfinite(means).any() else 1.0
        for xi, m, e in zip(x, means, ses):
            if np.isfinite(m):
                ax.annotate(f"{m:.3g}", (xi, m + e + 0.015 * top), ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0, top * 1.14)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=40, ha="right")
        ax.set_title(titles[metric])
        ax.grid(axis="y", alpha=0.55)
        if metric == "nb_nll":
            ax.legend(loc="lower right", fontsize=7)
    ax = axes[1, 2]
    if calibration is not None and not calibration.empty:
        cal = calibration.set_index("method").reindex(methods)
        slopes = pd.to_numeric(cal["calibration_slope_log1p"], errors="coerce").to_numpy(float)
    else:
        slopes = np.full(len(methods), np.nan)
    ax.bar(x, np.where(np.isfinite(slopes), slopes, 0.0), color=colors, edgecolor="white")
    ax.axhline(1.0, color="#d62728", linewidth=1.1, linestyle="--", label="ideal = 1")
    ax.axhline(0.0, color="#777777", linewidth=0.7)
    for xi, v in zip(x, slopes):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3 if v >= 0 else -10),
                        textcoords="offset points", ha="center", fontsize=7)
        else:
            ax.annotate("NA\n(constant)", (xi, 0.02), ha="center", va="bottom", fontsize=6, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=40, ha="right")
    ax.set_title("pooled calibration slope, log1p scale")
    ax.grid(axis="y", alpha=0.55)
    ax.legend(fontsize=7)
    fig.suptitle(f"{dataset_label}: held-out performance ({scheme_label} splits)",
                 fontsize=14, fontweight="semibold")
    n_splits = int(summary["n_splits"].iloc[0]) if "n_splits" in summary.columns and len(summary) else "?"
    fig.text(0.5, 0.012,
             f"Bars: mean ± split-level SE over {n_splits} {scheme_label} plot-level splits; diamonds: medians; "
             "methods ordered by median own-φ̂ NLL. Overlapping splits make the SEs descriptive; tests use the "
             "corrected resampled t. Calibration: observed regressed on predicted, pooled over splits.",
             ha="center", fontsize=8, wrap=True)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_real_observed_predicted(predictions, outpath, dataset_label="BCI ecological tree counts"):
    """Observation-level held-out calibration panels for a real-data application."""
    if predictions is None or predictions.empty:
        return
    methods = _ordered_methods(predictions["method"])
    ncols, nrows = 3, int(np.ceil(len(methods) / 3))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 4.0 * nrows), squeeze=False)
    yy = np.log1p(predictions["y_true"].to_numpy(float)) + 1e-3
    mm = np.log1p(predictions["mu_pred"].to_numpy(float)) + 1e-3
    upper = float(max(np.nanmax(yy), np.nanmax(mm), 1.0)) * 1.05
    for idx, method in enumerate(methods):
        r, c = divmod(idx, ncols); ax = axes[r][c]
        sub = predictions[predictions.method.eq(method)]
        x = np.log1p(sub["y_true"].to_numpy(float)) + 1e-3
        y = np.log1p(sub["mu_pred"].to_numpy(float)) + 1e-3
        ax.scatter(x, y, s=16, alpha=0.55, color=_color_for(method), edgecolor="none")
        ax.plot([1e-3, upper], [1e-3, upper], ls="--", lw=1.0, color="#444444", label="ideal y=x")
        if len(x) >= 8 and np.ptp(x) > 0:
            edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, 9)))
            if len(edges) >= 3:
                bins = np.digitize(x, edges[1:-1], right=True)
                bx, by, blo, bhi = [], [], [], []
                for b in range(len(edges) - 1):
                    vals = y[bins == b]
                    obs = x[bins == b]
                    if len(vals):
                        bx.append(float(np.median(obs))); by.append(float(np.median(vals)))
                        blo.append(float(np.quantile(vals, 0.05))); bhi.append(float(np.quantile(vals, 0.95)))
                if len(bx) >= 2:
                    ax.fill_between(bx, blo, bhi, color=_color_for(method), alpha=0.14, linewidth=0,
                                    label="binned 5–95% band")
                    ax.plot(bx, by, color=_color_for(method), lw=1.4, alpha=0.95,
                            label="binned median")
        ax.set(xscale="log", yscale="log", xlim=(1e-3, upper), ylim=(1e-3, upper),
               title=method, xlabel="log1p observed count",
               ylabel="log1p predicted count" if c == 0 else "")
        ax.grid(which="both", alpha=0.3)
        med = float(np.median(np.abs(x - y))) if len(x) else np.nan
        ax.text(0.04, 0.95, f"median |log error|={med:.3f}\nn={len(x)}",
                transform=ax.transAxes, va="top", fontsize=8)
    for k in range(len(methods), nrows * ncols):
        r, c = divmod(k, ncols); axes[r][c].set_visible(False)
    fig.suptitle(f"{dataset_label}: held-out observed versus predicted counts", fontsize=14, fontweight="semibold")
    fig.text(0.5, 0.015,
             "Points are held-out observations across repeated splits; axes use log1p counts. Dashed line is ideal calibration.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)


def plot_real_split_diagnostics(raw, outpath, dataset_label="BCI ecological tree counts"):
    """Show split-level distributions so outlier and zero-model behavior is visible."""
    if raw is None or raw.empty:
        return
    methods = _ordered_methods(raw["method"])
    specs = [("nb_nll", "held-out NB NLL", False), ("poisson_deviance", "Poisson deviance", True),
             ("mae", "MAE", True), ("n_active", "active predictors", True)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), squeeze=False)
    for ax, (metric, ylabel, log_y) in zip(axes.flat, specs):
        vals = [pd.to_numeric(raw.loc[raw.method.eq(m), metric], errors="coerce").dropna().to_numpy()
                for m in methods]
        bp = ax.boxplot(vals, patch_artist=True, showfliers=True, tick_labels=methods)
        for box, method in zip(bp["boxes"], methods):
            box.set_facecolor(_color_for(method)); box.set_alpha(0.70)
        ax.set_xticklabels(methods, rotation=38, ha="right")
        if log_y and metric != "n_active":
            ax.set_yscale("log")
        ax.set_ylabel(ylabel); ax.grid(axis="y", which="both", alpha=0.3)
        if metric == "n_active":
            ax.set_ylim(bottom=0)
            ax.set_ylabel("selected predictors (count)")
    n_splits = int(raw["split"].nunique()) if "split" in raw.columns else "?"
    fig.suptitle(f"{dataset_label}: split-level performance and stability", fontsize=14, fontweight="semibold")
    fig.text(0.5, 0.015,
             f"Boxes show {n_splits} repeated plot-level 75/25 splits; log scales are used for heavy-tailed losses.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)


def plot_real_tuning_endpoints(raw, outpath, dataset_label="BCI ecological tree counts"):
    """Heatmap of the fraction of real-data fits selected at each tuning boundary."""
    if raw is None or raw.empty or "tuning_endpoints" not in raw:
        return
    methods = _ordered_methods(raw["method"])
    dims = ["lambda1:low", "lambda1:high", "lambda2:low", "lambda2:high", "alpha:low", "alpha:high"]
    matrix = np.zeros((len(methods), len(dims)), dtype=float)
    for i, method in enumerate(methods):
        sub = raw[raw.method.eq(method)]
        for j, dim in enumerate(dims):
            matrix[i, j] = np.mean(sub.tuning_endpoints.map(
                lambda s: dim in _parse_endpoint_flags(s)))
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(dims)), [d.replace(":", "\n") for d in dims])
    ax.set_yticks(np.arange(len(methods)), methods)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{100*matrix[i,j]:.0f}%", ha="center", va="center",
                    color="white" if matrix[i,j] > 0.55 else "#222222", fontsize=8)
    fig.colorbar(im, ax=ax, label="fraction of fits at boundary")
    n_fits = int(raw.shape[0])
    ax.set_title(f"{dataset_label}: adaptive tuning-grid endpoint frequency", fontsize=13, fontweight="semibold")
    fig.text(0.5, 0.015,
             f"Percentages use {n_fits} method-by-split fits; endpoint pressure is a diagnostic, not a significance test.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)


def plot_real_active_set_stability(raw, outpath, dataset_label="BCI ecological tree counts"):
    """Line plot of selected-model size across repeated real-data splits."""
    if raw is None or raw.empty:
        return
    methods = _ordered_methods(raw["method"])
    split_order = list(raw[["split"]].drop_duplicates().sort_values("split")["split"])
    fig, ax = plt.subplots(figsize=(10, 5.2)); x = np.arange(1, len(split_order) + 1)
    for method in methods:
        sub = raw[raw.method.eq(method)].set_index("split").reindex(split_order)
        ax.plot(x, sub["n_active"].to_numpy(float), marker="o", lw=1.4,
                color=_color_for(method), label=method)
    ax.set(xlabel="repeated split", ylabel="selected predictors (count)", yscale="symlog",
           ylim=(0, None))
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xticks(x); ax.grid(axis="y", which="both", alpha=0.3)
    ax.axhline(0, color="#555555", lw=0.7)
    ax.text(0.01, 0.04, "zero = empty selected model", transform=ax.transAxes, fontsize=8, color="#555555")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_title(f"{dataset_label}: active-set stability across splits", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0.10, 1, 1]); fig.savefig(outpath, dpi=220); plt.close(fig)


def plot_real_paired_differences(raw, outpath, dataset_label="Real-data"):
    """Paired split differences against DA-CBR; positive values favor DA-CBR."""
    if raw is None or raw.empty or "DA-CBR" not in set(raw.method):
        return
    methods = _ordered_methods(raw.method, exclude=("DA-CBR",))
    metrics = [
        ("nb_nll", "other − DA-CBR NB NLL", False),
        ("nb_nll_common_phi", "other − DA-CBR common-φ NLL", False),
        ("poisson_deviance", "other − DA-CBR Poisson deviance", True),
        ("mae", "other − DA-CBR MAE", True),
        ("rmse", "other − DA-CBR RMSE", True),
        ("msle", "other − DA-CBR MSLE", False),
    ]
    ref = raw[raw.method.eq("DA-CBR")][["split"] + [m[0] for m in metrics]].set_index("split")
    fig, axes = plt.subplots(2, 3, figsize=(14, 3.2 + 0.45 * len(methods)), squeeze=False)
    for ax, (metric, xlabel, heavy) in zip(axes.flat, metrics):
        rows = []
        for method in methods:
            oth = raw[raw.method.eq(method)][["split", metric]].set_index("split")
            z = oth.join(ref[[metric]], lsuffix="_other", rsuffix="_dacbr", how="inner").dropna()
            d = (z[f"{metric}_other"] - z[f"{metric}_dacbr"]).to_numpy(float)
            if len(d):
                # Nadeau-Bengio corrected SE for overlapping training sets.
                so = raw[raw.method.eq(method)]
                r_ = (float(so["n_test"].median()) / float(so["n_train"].median())
                      if {"n_test", "n_train"} <= set(so.columns) else 0.0)
                se = float(np.std(d, ddof=1) * np.sqrt(1.0 / len(d) + r_)) if len(d) > 1 else 0.0
                rows.append((method, float(np.mean(d)),
                             float(stats.t.ppf(0.975, max(len(d) - 1, 1))) * se))
        rows.reverse(); y = np.arange(len(rows))
        for yi, (method, mean, ci) in enumerate(rows):
            ax.errorbar(mean, yi, xerr=ci, fmt="o", color=_color_for(method), capsize=3, ms=5, lw=1.1)
        ax.axvline(0.0, color="#444444", ls="--", lw=0.9)
        ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=0.3)
        if heavy: ax.set_xscale("symlog", linthresh=1.0)
    fig.suptitle(f"{dataset_label} paired split differences relative to DA-CBR", fontsize=13, fontweight="semibold")
    fig.text(0.5, 0.015, "Positive values favor DA-CBR (other minus DA-CBR loss). Intervals: 95% t intervals with the Nadeau-Bengio corrected resampled SE.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=200); plt.close(fig)


def plot_real_feature_recurrence(raw, outpath, top_k=10, dataset_label="Real-data"):
    """Show which selected predictors recur across repeated real-data splits."""
    if raw is None or raw.empty or "selected_support" not in raw:
        return
    methods = _ordered_methods(raw.method)
    ncols, nrows = 3, int(np.ceil(len(methods) / 3))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows), squeeze=False)
    for i, method in enumerate(methods):
        ax = axes.flat[i]
        counts = {}
        sub = raw[raw.method.eq(method)]
        for text in sub["selected_support"].dropna():
            try:
                names = json.loads(text) if isinstance(text, str) else []
            except (TypeError, json.JSONDecodeError):
                names = []
            for name in names:
                counts[str(name)] = counts.get(str(name), 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        if not top:
            ax.text(0.5, 0.5, "no selected features", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off(); continue
        top.reverse(); labels, vals = zip(*top)
        ax.barh(np.arange(len(vals)), vals, color=_color_for(method), alpha=0.8)
        ax.set_yticks(np.arange(len(vals)), labels, fontsize=7)
        ax.set_xlim(0, max(1, int(sub.shape[0]))); ax.set_xlabel(f"splits selected (of {int(sub.shape[0])})")
        ax.set_title(method); ax.grid(axis="x", alpha=0.3)
    for j in range(len(methods), nrows * ncols): axes.flat[j].set_visible(False)
    fig.suptitle(f"{dataset_label} selected-predictor recurrence across repeated splits", fontsize=13, fontweight="semibold")
    fig.text(0.5, 0.015, "Only selected features are shown; bars count split-level recurrence and names are preserved from the BCI table; this is a method-validation diagnostic, not an ecological inference.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=200); plt.close(fig)



def _parse_endpoint_flags(value):
    """Return a normalized set of tuning-boundary labels from a raw record."""
    if isinstance(value, (list, tuple, set)):
        return {str(v) for v in value}
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return set()
    try:
        parsed = json.loads(str(value))
        return set(str(v) for v in parsed) if isinstance(parsed, (list, tuple, set)) else set()
    except (TypeError, ValueError, json.JSONDecodeError):
        return set()


def adaptive_grid_sensitivity(raw, lambda1_log10_range=REAL_LAMBDA1_LOG10_RANGE,
                              lambda2_log10_range=REAL_LAMBDA2_LOG10_RANGE,
                              alpha_grid=(0.1, 0.3, 0.5, 0.7, 0.9, 0.99)):
    """Diagnose grid truncation and propose a data-informed next grid.

    This reports endpoint pressure for a completed tuning pass.  It is
    used first on the baseline pass to construct the adaptive grid and then
    repeated on the directly refit adaptive pass. Boundary-versus-interior
    differences are descriptive because the tuning endpoint is selected on
    the same split.
    """
    if raw is None or raw.empty:
        return pd.DataFrame(), {"status": "empty"}
    dims = ["lambda1:low", "lambda1:high", "lambda2:low", "lambda2:high",
            "alpha:low", "alpha:high"]
    rows = []
    recs = {}
    l1_hi, l1_lo = map(float, lambda1_log10_range)
    l2_lo, l2_hi = map(float, lambda2_log10_range)
    alpha_values = sorted(float(a) for a in alpha_grid)
    metrics = ["nb_nll", "nb_nll_common_phi", "poisson_deviance", "mae",
               "rmse", "median_abs_log_error", "calibration_slope", "n_active"]
    for method, sub in raw.groupby("method", sort=True):
        flags = sub["tuning_endpoints"].map(_parse_endpoint_flags) if "tuning_endpoints" in sub else pd.Series([set()] * len(sub), index=sub.index)
        endpoint_any = flags.map(bool)
        rec = {"method": method, "n_fits": int(len(sub)),
               "endpoint_n": int(endpoint_any.sum()),
               "endpoint_fraction": float(endpoint_any.mean())}
        for dim in dims:
            key = dim.replace(":", "_") + "_fraction"
            rec[key] = float(flags.map(lambda x, d=dim: d in x).mean())
        for metric in metrics:
            if metric not in sub:
                continue
            vals = pd.to_numeric(sub[metric], errors="coerce")
            rec[metric + "_boundary_mean"] = float(vals[endpoint_any].mean()) if endpoint_any.any() else np.nan
            interior = ~endpoint_any
            rec[metric + "_interior_mean"] = float(vals[interior].mean()) if interior.any() else np.nan
            rec[metric + "_boundary_minus_interior"] = (
                rec[metric + "_boundary_mean"] - rec[metric + "_interior_mean"]
                if np.isfinite(rec[metric + "_boundary_mean"]) and np.isfinite(rec[metric + "_interior_mean"])
                else np.nan)
        def frac(dim):
            return rec[dim.replace(":", "_") + "_fraction"]
        # Add one log decade where a lower/upper boundary is selected often.
        rec["recommended_lambda1_log10_high"] = l1_hi + (1.0 if frac("lambda1:high") >= 0.05 else 0.0)
        rec["recommended_lambda1_log10_low"] = l1_lo - (1.0 if frac("lambda1:low") >= 0.05 else 0.0)
        rec["recommended_lambda2_log10_low"] = l2_lo - (1.0 if frac("lambda2:low") >= 0.05 else 0.0)
        rec["recommended_lambda2_log10_high"] = l2_hi + (1.0 if frac("lambda2:high") >= 0.05 else 0.0)
        rec["recommended_alpha_low"] = max(0.01, min(alpha_values) - 0.1) if frac("alpha:low") >= 0.05 else min(alpha_values)
        rec["recommended_alpha_high"] = min(0.999, max(alpha_values) + 0.01) if frac("alpha:high") >= 0.05 else max(alpha_values)
        rec["grid_expansion_recommended"] = bool(any(rec[d.replace(":", "_") + "_fraction"] >= 0.05 for d in dims))
        rows.append(rec)
        recs[str(method)] = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in rec.items() if k != "method"}
    table = pd.DataFrame(rows).sort_values("method").reset_index(drop=True)
    report = {
        "status": "complete",
        "analysis": "endpoint-pressure sensitivity for the completed tuning pass; boundary-versus-interior comparisons are descriptive",
        "boundary_threshold_fraction": 0.05,
        "base_lambda1_log10_range_high_to_low": [l1_hi, l1_lo],
        "base_lambda2_log10_range_low_to_high": [l2_lo, l2_hi],
        "base_alpha_grid": alpha_values,
        "methods": recs,
    }
    return table, report



def build_adaptive_refit_grid(adaptive_report, base_lambda1_n, base_lambda2_n,
                              base_alpha_grid, boundary_threshold=0.05):
    """Build one expanded grid from the baseline endpoint-pressure report.

    The refit uses a single common grid for all methods.  It takes the union
    of every method-specific recommendation, so no benchmark is silently left
    on a narrower range than the proposed estimator.
    """
    methods = (adaptive_report or {}).get("methods", {})
    if not methods:
        return {"lambda1_n": int(base_lambda1_n), "lambda2_n": int(base_lambda2_n),
                "alpha_grid": tuple(float(a) for a in base_alpha_grid),
                "lambda1_log10_range": REAL_LAMBDA1_LOG10_RANGE,
                "lambda2_log10_range": REAL_LAMBDA2_LOG10_RANGE,
                "expanded": False, "triggered_methods": []}
    l1_hi = max(float(v.get("recommended_lambda1_log10_high", REAL_LAMBDA1_LOG10_RANGE[0]))
                for v in methods.values())
    l1_lo = min(float(v.get("recommended_lambda1_log10_low", REAL_LAMBDA1_LOG10_RANGE[1]))
                for v in methods.values())
    l2_lo = min(float(v.get("recommended_lambda2_log10_low", REAL_LAMBDA2_LOG10_RANGE[0]))
                for v in methods.values())
    l2_hi = max(float(v.get("recommended_lambda2_log10_high", REAL_LAMBDA2_LOG10_RANGE[1]))
                for v in methods.values())
    a_low = min(float(v.get("recommended_alpha_low", min(base_alpha_grid)))
                 for v in methods.values())
    a_high = max(float(v.get("recommended_alpha_high", max(base_alpha_grid)))
                  for v in methods.values())
    alpha = sorted({round(float(a), 6) for a in base_alpha_grid} | {round(a_low, 6), round(a_high, 6)})
    triggered = [str(k) for k, v in methods.items() if bool(v.get("grid_expansion_recommended", False))]
    expanded = bool(triggered and (l1_hi > REAL_LAMBDA1_LOG10_RANGE[0] or
                                   l1_lo < REAL_LAMBDA1_LOG10_RANGE[1] or
                                   l2_lo < REAL_LAMBDA2_LOG10_RANGE[0] or
                                   l2_hi > REAL_LAMBDA2_LOG10_RANGE[1] or
                                   a_low < min(base_alpha_grid) or a_high > max(base_alpha_grid)))
    return {
        "lambda1_n": max(int(base_lambda1_n) + 2, 16) if expanded else int(base_lambda1_n),
        "lambda2_n": max(int(base_lambda2_n) + 2, 11) if expanded else int(base_lambda2_n),
        "alpha_grid": tuple(alpha),
        "lambda1_log10_range": (float(l1_hi), float(l1_lo)),
        "lambda2_log10_range": (float(l2_lo), float(l2_hi)),
        "expanded": expanded,
        "triggered_methods": triggered,
        "boundary_threshold_fraction": float(boundary_threshold),
    }


def _write_real_application_tables(app, outdir, name, prefix):
    """Write one real-data application result set with an explicit prefix."""
    app["response_summary"].to_csv(outdir / f"{prefix}_response_summary.csv", index=False)
    app["summary"].to_csv(outdir / f"{prefix}_summary.csv", index=False)
    app["raw"].to_csv(outdir / f"{prefix}_raw.csv", index=False)
    (outdir / f"{prefix}_predictors.txt").write_text(
        "\n".join(str(v) for v in app.get("predictor_names", [])) + "\n")
    if not app.get("predictions", pd.DataFrame()).empty:
        app["predictions"].to_csv(outdir / f"{prefix}_predictions.csv", index=False)


def plot_adaptive_grid_sensitivity(table, outpath, dataset_label="BCI ecological tree counts"):
    """Plot endpoint frequencies and descriptive boundary/interior NLL differences."""
    if table is None or table.empty:
        return
    dims = ["lambda1_low", "lambda1_high", "lambda2_low", "lambda2_high", "alpha_low", "alpha_high"]
    labels = ["lambda1\nlow", "lambda1\nhigh", "lambda2\nlow", "lambda2\nhigh", "alpha\nlow", "alpha\nhigh"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), gridspec_kw={"width_ratios": [1.2, 1]})
    mat = table[[d + "_fraction" for d in dims]].to_numpy(float)
    im = axes[0].imshow(mat, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axes[0].set_xticks(np.arange(len(dims)), labels)
    axes[0].set_yticks(np.arange(len(table)), table["method"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axes[0].text(j, i, f"{100*mat[i,j]:.0f}%", ha="center", va="center",
                         color="white" if mat[i,j] > 0.55 else "#222222", fontsize=8)
    axes[0].set_title("tuning-boundary frequency")
    fig.colorbar(im, ax=axes[0], label="fraction of fits")
    x = table["nb_nll_boundary_minus_interior"].to_numpy(float)
    y = np.arange(len(table))
    colors = [_color_for(m) for m in table["method"]]
    ok = np.isfinite(x)
    axes[1].axvline(0, color="#444444", ls="--", lw=0.9, label="no difference")
    axes[1].scatter(x[ok], y[ok], s=52, c=[colors[i] for i in np.flatnonzero(ok)], zorder=3)
    for xi, yi in zip(x[ok], y[ok]):
        axes[1].annotate(f"{xi:+.2f}", (xi, yi), xytext=(5, 3), textcoords="offset points", fontsize=7)
    axes[1].set_yticks(y, table["method"])
    axes[1].set_xlabel("boundary − interior NB NLL (lower is better)")
    axes[1].set_title("descriptive endpoint pressure")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle(f"{dataset_label}: adaptive tuning-grid sensitivity after direct refit",
                 fontsize=13, fontweight="semibold")
    fig.text(0.5, 0.01,
             "Direct adaptive refit completed; percentages and boundary-minus-interior differences are descriptive diagnostics.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def _poisson_deviance_values(y, mu):
    y = np.asarray(y, float); mu = np.maximum(np.asarray(mu, float), _MU_MIN)
    out = np.empty_like(y)
    positive = y > 0
    out[positive] = 2.0 * (y[positive] * np.log(y[positive] / mu[positive]) - (y[positive] - mu[positive]))
    out[~positive] = 2.0 * mu[~positive]
    return out


def calibration_tail_analysis(predictions, tail_quantile=0.90, n_bins=6):
    """Summarize calibration and upper-tail errors from held-out predictions."""
    if predictions is None or predictions.empty:
        return pd.DataFrame(), pd.DataFrame(), {"status": "empty"}
    d = predictions.copy()
    d["y_true"] = pd.to_numeric(d["y_true"], errors="coerce")
    d["mu_pred"] = pd.to_numeric(d["mu_pred"], errors="coerce").clip(lower=_MU_MIN)
    d = d[np.isfinite(d["y_true"]) & np.isfinite(d["mu_pred"])].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), {"status": "empty_after_filter"}
    d["log_y"] = np.log1p(d["y_true"])
    d["log_mu"] = np.log1p(d["mu_pred"])
    d["abs_log_error"] = np.abs(d["log_y"] - d["log_mu"])
    d["abs_error"] = np.abs(d["y_true"] - d["mu_pred"])
    d["sq_error"] = (d["y_true"] - d["mu_pred"]) ** 2
    d["poisson_deviance"] = _poisson_deviance_values(d["y_true"].to_numpy(), d["mu_pred"].to_numpy())
    threshold = float(d["y_true"].quantile(tail_quantile))
    d["tail"] = d["y_true"] >= threshold
    # Common observed-count bins are used so calibration curves are comparable.
    edges = np.unique(np.quantile(d["y_true"], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.array([d["y_true"].min(), d["y_true"].median(), d["y_true"].max() + 1e-9])
    d["calibration_bin"] = np.digitize(d["y_true"], edges[1:-1], right=True)
    summary_rows = []
    curve_rows = []
    for method, sub in d.groupby("method", sort=True):
        x = sub["log_y"].to_numpy(float); z = sub["log_mu"].to_numpy(float)
        # Calibration slope = OLS of observed on predicted (log1p scale; ideal
        # 1, intercept 0). Undefined when predictions are constant within
        # splits (e.g. the intercept-only model): pooling would then only
        # measure between-split intercept variation.
        within = (sub.groupby("split")["log_mu"].agg(np.ptp).median() if "split" in sub else np.ptp(z))
        constant_within = bool(within <= 1e-6)
        if len(sub) >= 3 and np.ptp(z) > 1e-6 and not constant_within:
            slope = float(np.polyfit(z, x, 1)[0])
            intercept = float(np.mean(x) - slope * np.mean(z))
        else:
            slope, intercept = np.nan, np.nan
        spread = float(np.polyfit(x, z, 1)[0]) if len(sub) >= 3 and np.ptp(x) > 0 else np.nan
        corr = float(np.corrcoef(x, z)[0, 1]) if np.ptp(z) > 1e-6 and np.ptp(x) > 0 else np.nan
        tail = sub[sub["tail"]]
        rec = {"method": method, "n_predictions": int(len(sub)),
               "tail_threshold_observed": threshold, "tail_n": int(len(tail)),
               "overall_mae": float(sub["abs_error"].mean()),
               "overall_rmse": float(np.sqrt(sub["sq_error"].mean())),
               "overall_median_abs_log_error": float(sub["abs_log_error"].median()),
               "overall_poisson_deviance": float(sub["poisson_deviance"].mean()),
               "calibration_slope_log1p": slope, "calibration_intercept_log1p": intercept,
               "prediction_spread_log1p": spread, "log1p_correlation": corr,
               "constant_within_split": constant_within,
               "overall_mean_observed": float(sub["y_true"].mean()),
               "overall_mean_predicted": float(sub["mu_pred"].mean()),
               "tail_mae": float(tail["abs_error"].mean()) if len(tail) else np.nan,
               "tail_rmse": float(np.sqrt(tail["sq_error"].mean())) if len(tail) else np.nan,
               "tail_median_abs_log_error": float(tail["abs_log_error"].median()) if len(tail) else np.nan,
               "tail_poisson_deviance": float(tail["poisson_deviance"].mean()) if len(tail) else np.nan,
               "tail_mean_observed": float(tail["y_true"].mean()) if len(tail) else np.nan,
               "tail_mean_predicted": float(tail["mu_pred"].mean()) if len(tail) else np.nan,
               "tail_bias_pred_minus_obs": float((tail["mu_pred"] - tail["y_true"]).mean()) if len(tail) else np.nan,
               "tail_pred_obs_ratio": float(tail["mu_pred"].mean() / tail["y_true"].mean()) if len(tail) and tail["y_true"].mean() > 0 else np.nan}
        summary_rows.append(rec)
        for b, g in sub.groupby("calibration_bin", sort=True):
            curve_rows.append({"method": method, "bin": int(b), "n": int(len(g)),
                               "observed_mean": float(g["y_true"].mean()),
                               "predicted_mean": float(g["mu_pred"].mean()),
                               "observed_median": float(g["y_true"].median()),
                               "predicted_median": float(g["mu_pred"].median()),
                               "absolute_calibration_error": float(abs(g["mu_pred"].mean() - g["y_true"].mean())),
                               "tail_bin": bool(g["tail"].any())})
    meta = {"status": "complete", "tail_quantile": float(tail_quantile),
            "tail_threshold_observed": threshold, "n_bins": int(n_bins),
            "n_predictions": int(len(d)),
            "note": "Repeated held-out predictions are used descriptively; repeated splits are not independent biological replicates."}
    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows), meta


def plot_calibration_tail_analysis(summary, curve, outpath, dataset_label="BCI ecological tree counts"):
    """Plot binned calibration and upper-tail error diagnostics."""
    if summary is None or summary.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), squeeze=False)
    ax = axes[0, 0]
    for method, g in curve.groupby("method", sort=True):
        ax.plot(g["observed_mean"], g["predicted_mean"], marker="o", ms=4,
                lw=1.3, color=_color_for(method), label=method)
    lim = float(max(curve["observed_mean"].max(), curve["predicted_mean"].max(), 1.0) * 1.05)
    ax.plot([0, lim], [0, lim], "--", color="#444444", lw=0.9, label="ideal y=x")
    ax.set(xlabel="mean observed count", ylabel="mean predicted count", title="binned calibration")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    order = summary.sort_values("tail_mae")["method"].tolist()
    x = np.arange(len(order)); indexed = summary.set_index("method")
    for ax, col, ylabel, title in [
        (axes[0, 1], "tail_mae", "tail MAE", "upper-tail absolute error"),
        (axes[1, 0], "tail_rmse", "tail RMSE", "upper-tail squared error"),
    ]:
        vals = indexed.loc[order, col].to_numpy(float)
        ax.bar(x, vals, color=[_color_for(m) for m in order], alpha=0.85)
        ax.set_xticks(x, order, rotation=35, ha="right"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.grid(axis="y", alpha=0.3)
        for xi, v in zip(x, vals):
            if np.isfinite(v): ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom", fontsize=7, rotation=90)
    ax = axes[1, 1]
    vals = indexed.loc[order, "tail_pred_obs_ratio"].to_numpy(float)
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.0, label="ideal ratio = 1")
    ax.bar(x, vals, color=[_color_for(m) for m in order], alpha=0.85)
    ax.set_xticks(x, order, rotation=35, ha="right"); ax.set_ylabel("tail mean predicted / observed")
    ax.set_title("upper-tail calibration ratio"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    for xi, v in zip(x, vals):
        if np.isfinite(v): ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom", fontsize=7, rotation=90)
    threshold = float(summary["tail_threshold_observed"].iloc[0]) if "tail_threshold_observed" in summary.columns else np.nan
    fig.suptitle(f"{dataset_label}: calibration and tail-error analysis", fontsize=14, fontweight="semibold")
    fig.text(0.5, 0.015,
             f"Upper tail = observed counts at or above the pooled 90th percentile (threshold {threshold:.3g}); repeated split predictions are descriptive.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)

def plot_simulation_effect_forest(raw, outpath):
    """Paired effect sizes pooled over rho/phi arms by generator.

    Positive values favor DA-CBR: comparator minus DA-CBR for losses, and
    DA-CBR minus comparator for F1.
    """
    if raw is None or raw.empty or "DA-CBR" not in set(raw.method):
        return
    keys = ["generator", "rho_arm", "phi_arm", "rep"]
    base = raw[raw.method.eq("DA-CBR")][keys + ["nb_nll", "selection_f1"]]
    methods = _ordered_methods(raw.method, exclude=("DA-CBR",))
    generators = sorted(raw.generator.unique())
    fig, axes = plt.subplots(2, len(generators), figsize=(3.8 * len(generators), 7.0), squeeze=False)
    for c, generator in enumerate(generators):
        for ax, metric, sign, xlabel in [
            (axes[0, c], "nb_nll", 1.0, "other − DA-CBR NB NLL"),
            (axes[1, c], "selection_f1", -1.0, "DA-CBR − other F1"),
        ]:
            rows = []
            for method in methods:
                oth = raw[(raw.method.eq(method)) & (raw.generator.eq(generator))][keys + [metric]]
                ref = base[base.generator.eq(generator)]
                z = oth.merge(ref, on=keys, suffixes=("_other", "_dacbr"))
                d = sign * (z[f"{metric}_other"] - z[f"{metric}_dacbr"])
                d = pd.to_numeric(d, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
                if len(d): rows.append((method, float(d.mean()), 1.96 * float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0))
            rows.reverse(); ypos = np.arange(len(rows))
            for y, (method, mean, ci) in enumerate(rows):
                ax.errorbar(mean, y, xerr=ci, fmt="o", color=_color_for(method), capsize=3, ms=4, lw=1.1)
            ax.axvline(0.0, color="#444444", ls="--", lw=0.9)
            ax.set_yticks(ypos, [r[0] for r in rows]); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=0.3)
            if metric == "nb_nll": ax.set_title(generator.replace("_", " "))
            if c == 0: ax.set_ylabel("comparator")
    fig.suptitle("Paired simulation effect sizes relative to DA-CBR", fontsize=13, fontweight="semibold")
    fig.text(0.5, 0.015, "Positive values favor DA-CBR; intervals are 95% normal intervals over paired replicates, pooled over rho/phi arms.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95]); fig.savefig(outpath, dpi=200); plt.close(fig)


def plot_dispersion_error(df, outpath):
    if "dispersion_error" not in df.columns:
        return
    gens = sorted(df["generator"].unique())
    n = len(gens)
    ncols = int(np.ceil(n / 2)) if n > 1 else 1
    nrows = 2 if n > 1 else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.7 * nrows), squeeze=False)
    for idx, gen in enumerate(gens):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        sub = df[df["generator"] == gen].copy()
        sub["dispersion_error"] = pd.to_numeric(sub["dispersion_error"], errors="coerce")
        sub = sub[np.isfinite(sub["dispersion_error"])]
        ax.set_title(gen.replace("_", " "))
        ax.set_ylabel(r"$|\hat\phi - \phi_{target}|$" if c == 0 else "")
        if sub.empty:
            ax.text(0.5, 0.5, "not defined for this generator",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_axis_off()
            continue
        agg = sub.groupby("method")["dispersion_error"].agg(["mean", "std", "count"])
        agg["se"] = agg["std"].fillna(0.0) / np.sqrt(agg["count"])
        agg = agg.sort_values("mean")
        x = np.arange(len(agg))
        ax.bar(x, agg["mean"], yerr=agg["se"], capsize=3,
               color=[_color_for(m) for m in agg.index],
               edgecolor="white", linewidth=0.8,
               error_kw=dict(ecolor="#333333", elinewidth=0.9, capthick=0.9))
        ax.set_xticks(x)
        ax.set_xticklabels(agg.index, rotation=35, ha="right")
        ax.margins(x=0.02)
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)
    for k in range(n, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r][c].set_visible(False)
    fig.suptitle("Dispersion estimation error", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath)
    plt.close(fig)


def plot_curvature_margin(df,outpath):
    methods=[m for m in ('DA-CBR','NB MCP+ridge','NB SCAD+ridge') if m in set(df.method)]
    fig,ax=plt.subplots(figsize=(8,5))
    summaries=[]
    for i,method in enumerate(methods,1):
        vals=pd.to_numeric(df.loc[df.method.eq(method),'curvature_margin'],errors='coerce')
        good=vals[np.isfinite(vals)]
        if len(good):
            bp=ax.boxplot([good],positions=[i],widths=.5,patch_artist=True,showfliers=True)
            bp['boxes'][0].set_facecolor(_color_for(method))
        positive=int((good>0).sum())
        rate=f'{100*positive/len(good):.1f}%' if len(good) else 'NA'
        summaries.append(f'{method}: {rate} ({positive}/{len(good)} testable); NaN={len(vals)-len(good)}')
    ax.axhline(0,color='0.4',ls='--',lw=1)
    ax.set_xticks(range(1,len(methods)+1),methods)
    ax.set_ylabel(r'observed-Hessian sufficient margin, $J_{n,A}$')
    ax.set_title('Local curvature: observed-Hessian margin by method',fontsize=13,fontweight='semibold')
    ax.grid(axis='y',alpha=.3)
    fig.text(.12,.02,'\n'.join(summaries),fontsize=8)
    fig.tight_layout(rect=(0,.14,1,1));fig.savefig(outpath,dpi=200);plt.close(fig)


def plot_selection_f1_vs_coefficient_mse(df, outpath):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for method, sub in df.groupby("method"):
        ax.scatter(sub["coefficient_mse"], sub["selection_f1"], s=18, alpha=0.55,
                   color=_color_for(method), label=method, edgecolor="none")
    ax.set_xlabel("coefficient MSE (lower is better)")
    ax.set_ylabel("selection F1 (higher is better)")
    ax.set_title("Bias/selection trade-off", fontsize=13, fontweight="semibold")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def _backup_once(outdir, backup_name="legacy_dacbr31"):
    """Copy the DACBR31 tables to a subfolder before anything is overwritten."""
    target = outdir / backup_name
    if target.exists():
        return target
    target.mkdir(parents=True)
    import shutil
    for pth in outdir.iterdir():
        if pth.is_file() and pth.suffix in (".csv", ".json", ".md", ".txt"):
            shutil.copy2(pth, target / pth.name)
    return target


def bci_reference_benchmarks(csv_path, response_col, predictor_cols, dacbr_raw, seed,
                             n_splits, test_frac, feature_transform="log1p",
                             phi_min=1e-3, phi_max=50.0, dataset=None):
    """Post hoc reference fits on the same repeated splits (no tuning).

    * DA-CBR support + NB2 refit: unpenalized NB2 on the support DA-CBR
      selected in that split (training data only). If the support is not
      smaller than n_train - 1, a 1e-4 ridge is used and recorded in fit_note.
    * NB2 intercept-only: the null model.
    Splits are regenerated from the DACBR31 seeds (seed + 7919 k).
    """
    df = pd.read_csv(csv_path)
    y = df[response_col].to_numpy(dtype=np.float64)
    X_raw = df[predictor_cols].apply(pd.to_numeric, errors="raise").astype(np.float64)
    if feature_transform == "log1p":
        X_raw = np.log1p(X_raw)
    supports = dacbr_raw.set_index("split")["selected_support"].to_dict()
    rows, preds = [], []
    for k in range(int(n_splits)):
        split_seed = int(seed + 7919 * k)
        perm = np.random.default_rng(split_seed).permutation(len(y))
        nte = max(1, int(round(test_frac * len(y))))
        te, tr = perm[:nte], perm[nte:]
        Xtr, Xte, _, _, names = _design_pair(_take_rows(X_raw, tr), _take_rows(X_raw, te))
        common_phi = estimate_common_phi(y[tr])
        sup = supports.get(split_seed, "[]")
        sup = json.loads(sup) if isinstance(sup, str) else []
        cols = [names.index(nm) for nm in sup if nm in names]
        for label, c in ((REFIT_LABEL, cols), (NULL_LABEL, [])):
            ridge, note = 0.0, ""
            design = np.column_stack([np.ones(len(tr)), Xtr[:, c]]) if c else np.ones((len(tr), 1))
            rank = int(np.linalg.matrix_rank(design))
            identifiable = bool(rank == design.shape[1] and len(c) < len(tr) - 1)
            if not identifiable:
                # Unpenalised NB2 is not identified on this support; a 1e-4 ridge is
                # used and the fit is flagged so that it can be excluded.
                ridge, note = 1e-4, "not_identifiable_ridge_1e-4"
            t0 = time.perf_counter()
            b0, cs, phi, nit, conv, _, _ = _fit_irls_ridge_direct(
                Xtr[:, c], y[tr], ridge, phi_min=phi_min, phi_max=phi_max, record_trace=False)
            coef = np.zeros(Xtr.shape[1]); coef[c] = cs
            mu = mu_from_eta(b0 + Xte @ coef)
            row = summarize_fit(y[te], mu, phi, coef, runtime_s=time.perf_counter() - t0,
                                n_iter=nit, converged=conv)
            row.update(method=label, split=split_seed, n_train=len(tr), n_test=len(te),
                       nb_nll_common_phi=nb_negloglik(y[te], mu, common_phi),
                       common_phi=float(common_phi), common_phi_source="training_offset_only_model",
                       fit_note=note, tuning_at_endpoint=False, tuning_endpoints="[]",
                       support_size=int(len(c)), design_rank=rank,
                       refit_identifiable=identifiable, refit_converged=bool(conv),
                       selected_support=json.dumps([names[j] for j in c]),
                       selected_lambda1=0.0, selected_lambda2=ridge,
                       benchmark_type="post_hoc_reference")
            if dataset is not None:
                row["dataset"] = dataset
            rows.append(row)
            preds.append(pd.DataFrame({
                "split": split_seed, "test_index": te, "method": label,
                "y_true": y[te].astype(float), "mu_pred": np.asarray(mu, float),
                "phi_hat": float(phi), "offset": np.nan, "n_active": int(len(c)),
                "converged": bool(conv), "tuning_at_endpoint": False,
                "common_phi": float(common_phi), "benchmark_type": "post_hoc_reference"}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def real_split_failure_diagnostics(raw, z_threshold=3.5, phi_floor=1e-3):
    """Per split x method flags: robust z of held-out NLL within method,
    phi at its lower bound, active set >= n_train (ridge exempt)."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    rows = []
    for method, sub in raw.groupby("method"):
        v = pd.to_numeric(sub["nb_nll"], errors="coerce")
        med = float(v.median()); mad = float(1.4826 * (v - med).abs().median())
        z = (v - med) / mad if mad > 0 else pd.Series(0.0, index=v.index)
        for i, r in sub.iterrows():
            n_act, n_tr = int(r.get("n_active", 0)), int(r.get("n_train", 0))
            rec = dict(method=method, split=int(r["split"]), nb_nll=float(v.loc[i]),
                       method_median_nb_nll=med, robust_z=float(z.loc[i]),
                       nll_outlier=bool(z.loc[i] > z_threshold),
                       phi_hat=float(r.get("phi_hat", np.nan)),
                       phi_at_floor=bool(float(r.get("phi_hat", np.nan)) <= 1.01 * phi_floor),
                       n_active=n_act, n_train=n_tr,
                       saturated_active_set=bool(method != "NB Ridge" and n_tr > 0 and n_act >= n_tr))
            rec["any_flag"] = bool(rec["nll_outlier"] or rec["phi_at_floor"] or rec["saturated_active_set"])
            rows.append(rec)
    return pd.DataFrame(rows)


def split_test_extremes(csv_path, response_col, seed, n_splits, test_frac):
    """Largest test count and largest training count for every repeated split."""
    y = pd.read_csv(csv_path)[response_col].to_numpy(float)
    out = []
    for k in range(int(n_splits)):
        s = int(seed + 7919 * k)
        perm = np.random.default_rng(s).permutation(len(y))
        nte = max(1, int(round(test_frac * len(y))))
        te, tr = perm[:nte], perm[nte:]
        out.append({"split": s, "test_y_max": float(y[te].max()), "train_y_max": float(y[tr].max()),
                    "n_test_above_train_max": int((y[te] > y[tr].max()).sum())})
    return pd.DataFrame(out)


# =======================================================================
# SECTION 10 -- Jupyter-ready configuration and runner (no argparse)
# =======================================================================
def _package_versions() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ["numpy", "scipy", "pandas", "numba", "joblib", "matplotlib"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------
#  EDIT HERE. Running this file (or this cell) runs the whole pipeline.
# ----------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
_DEFAULT_OUTPUT = str(_SCRIPT_DIR / "result_dacbr33")

def _prewarm_numba():
    """Compile every @njit kernel once in the parent process so loky workers load
    if _numba_set_num_threads is not None:
        _numba_set_num_threads(1)

    them from the shared on-disk cache (NUMBA_CACHE_DIR) rather than each
    recompiling on its first task. Pure overhead removal; changes no results."""
    X = np.ones((4, 2))
    y = np.array([1.0, 0.0, 2.0, 1.0])
    _ = soft_threshold(0.5, 0.2)
    eta = linear_predictor(0.1, np.ones(2), X)
    mu = mu_from_eta(eta)
    W, r = nb2_irls_weights(y, mu, 0.5)
    _ = nb2_negloglik(y, mu, 0.5)
    _ = nb2_negloglik(y, mu, 0.0)
    _ = score_screen(X, W, r)
    _ = weighted_cd_solver(X, W, y, np.array([0.1, 0.1]), 0.1, 0.0, np.zeros(2),
                           max_iter=2, tol=1e-6)
    # also compile the active-set screening branch (active_set_freq=1 forces the
    # score_screen path inside the solver loop, not just the precompute)
    _ = weighted_cd_solver(X, W, y, np.array([0.1, 0.1]), 0.1, 0.0, np.zeros(2),
                           max_iter=3, tol=1e-6, active_set_freq=1)
    _ = pearson_moment_phi(y, mu, 1e-3, 50.0)
    _ = profile_phi(y, mu, 1e-3, 50.0)


def _arm_tag(rho_arm, phi_arm, signal_scale=1.0):
    tag = f"rho{rho_arm:g}_phi{phi_arm:g}"
    return tag if np.isclose(signal_scale, 1.0) else f"{tag}_signal{signal_scale:g}"


def _arm_groups(raw):
    if "signal_scale" not in raw:
        raw = raw.assign(signal_scale=1.0)
    return raw.groupby(["rho_arm", "phi_arm", "signal_scale"])


def _write_simulation_plots(raw, outdir):
    """Write all simulation figures, including the cross-scenario summary plot."""
    for (rho_arm, phi_arm, sig), arm in _arm_groups(raw):
        tag = _arm_tag(rho_arm, phi_arm, sig)
        arm_summary = summarize_simulation(arm)
        for metric, ylabel in [
            ("nb_nll", "held-out own-phi NLL"),
            ("nb_nll_common_phi", "held-out common-phi NLL"),
            ("coefficient_mse", "coefficient MSE"),
            ("coefficient_mse_rel_zero", "coefficient MSE / zero-estimator MSE"),
            ("selection_f1", "selection F1"),
            ("selection_recall", "selection recall"),
            ("hamming_distance", "Hamming distance"),
        ]:
            plot_metric_by_generator(arm_summary, metric, ylabel, outdir / f"{tag}_{metric}.png")
        plot_runtime_pareto(arm, outdir / f"{tag}_runtime_pareto.png")
        plot_active_set_sizes(arm, outdir / f"{tag}_active_set_sizes.png")
        plot_dispersion_error(arm, outdir / f"{tag}_dispersion_error.png")
        plot_curvature_margin(arm, outdir / f"{tag}_observed_curvature.png")
        plot_selection_f1_vs_coefficient_mse(arm, outdir / f"{tag}_selection_frontier.png")
    base = raw[np.isclose(raw["signal_scale"], 1.0)] if "signal_scale" in raw else raw
    plot_simulation_effect_forest(base, outdir / "simulation_effect_sizes.png")
    if "signal_scale" in raw and (~np.isclose(raw["signal_scale"], 1.0)).any():
        plot_simulation_effect_forest(raw[~np.isclose(raw["signal_scale"], 1.0)],
                                      outdir / "simulation_effect_sizes_high_signal.png")


def _check_simulation_artifacts(raw, outdir):
    """Verify simulation tables and all expected per-arm figures."""
    required = ["simulation_raw.csv", "simulation_summary.csv", "paired_tests.csv",
                "tost_simulation.csv", "simulation_effect_sizes.png"]
    for (rho_arm, phi_arm, sig), _ in _arm_groups(raw):
        tag = _arm_tag(rho_arm, phi_arm, sig)
        required.extend([
            f"{tag}_{metric}.png" for metric in
            ("nb_nll", "nb_nll_common_phi", "coefficient_mse", "coefficient_mse_rel_zero",
             "selection_f1", "selection_recall", "hamming_distance", "runtime_pareto",
             "active_set_sizes", "dispersion_error", "observed_curvature", "selection_frontier")
        ])
    missing = [name for name in required if not (outdir / name).exists()]
    check = {"raw_rows": int(len(raw)),
             "summary_rows": int(pd.read_csv(outdir / "simulation_summary.csv").shape[0]),
             "required_artifacts": int(len(required)), "missing_artifacts": missing,
             "all_present": not missing}
    (outdir / "simulation_artifact_check.json").write_text(json.dumps(check, indent=2))
    return check


def _validate_simulation_schema(raw, sim_kwargs):
    """Check that a reused Monte Carlo table is structurally compatible."""
    required = {"method", "generator", "n", "p", "rho_arm", "phi_arm", "rep"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"reused simulation_raw.csv is missing columns: {missing}")
    expected_methods = {m[2] for m in DEFAULT_METHODS}
    observed_methods = set(normalize_method_labels(raw)["method"].dropna().astype(str))
    missing_methods = sorted(expected_methods.difference(observed_methods))
    if missing_methods:
        raise ValueError(f"reused simulation_raw.csv is missing methods: {missing_methods}")
    n_expected, p_expected = int(sim_kwargs["n"]), int(sim_kwargs["p"])
    n_observed = set(pd.to_numeric(raw["n"], errors="coerce").dropna().astype(int))
    p_observed = set(pd.to_numeric(raw["p"], errors="coerce").dropna().astype(int))
    return {
        "required_columns_present": True,
        "methods_present": True,
        "n_observed": sorted(n_observed),
        "p_observed": sorted(p_observed),
        "requested_n": n_expected,
        "requested_p": p_expected,
        "regime_matches_request": n_observed == {n_expected} and p_observed == {p_expected},
    }


def prepare_reused_simulation(raw):
    """Bring an older simulation table to the current schema without changing any fit."""
    raw = normalize_method_labels(raw)
    if "signal_scale" not in raw:
        raw["signal_scale"] = 1.0
    raw["signal_scale"] = pd.to_numeric(raw["signal_scale"], errors="coerce").fillna(1.0)
    if "coefficient_mse_rel_zero" not in raw or raw["coefficient_mse_rel_zero"].isna().any():
        zero = np.array([zero_estimator_coef_mse(int(p_), float(s_))
                         for p_, s_ in zip(raw["p"], raw["signal_scale"])])
        rel = pd.to_numeric(raw["coefficient_mse"], errors="coerce").to_numpy(float) / zero
        if "coefficient_mse_rel_zero" in raw:
            raw["coefficient_mse_rel_zero"] = raw["coefficient_mse_rel_zero"].fillna(pd.Series(rel, index=raw.index))
        else:
            raw["coefficient_mse_rel_zero"] = rel
    return raw


def _expected_seeds(task, master_seed):
    """Data/split/CV seeds of a task, exactly as _one_replication draws them."""
    rep, _, generator, _, arm_id, _ = task
    generator_id = list(GENERATORS).index(generator)
    s = np.random.SeedSequence([master_seed, arm_id, generator_id, rep]).generate_state(3)
    return int(s[0]), int(s[1]), int(s[2])


def comparator_rows_for_reuse(path, design_tasks, sim_kwargs, master_seed, log=print):
    """Comparator rows from an older table that are valid for this design.

    A row is reused only if (i) it belongs to a task of the current design,
    (ii) its stored data, split and CV seeds equal the seeds this design would
    draw for that task, (iii) the regime (n, p) matches and (iv) all five
    comparators are present for that task. DA-CBR rows are never reused because
    its alpha grid changed.
    """
    path = Path(path).expanduser()
    if not path.exists():
        log(f"      [comparator reuse] {path} not found; all methods will be fitted")
        return pd.DataFrame(), set()
    old = prepare_reused_simulation(pd.read_csv(path))
    comps = [m[2] for m in DEFAULT_METHODS if m[0] != "dacbr"]
    old = old[old["method"].isin(comps)]
    old = old[(old["n"] == sim_kwargs["n"]) & (old["p"] == sim_kwargs["p"])]
    by_key = {}
    for t in design_tasks:
        by_key[_task_key(t[1], t[2], t[3], t[5], t[0])] = t
    keep_idx, ok_keys = [], set()
    old_keys = [_task_key(a, b, c, d, e) for a, b, c, d, e in
                zip(old.rho_arm, old.generator, old.phi_arm, old.signal_scale, old.rep)]
    old = old.assign(_key=old_keys)
    n_seed_mismatch = 0
    for key, grp in old.groupby("_key", sort=False):
        task = by_key.get(key)
        if task is None or grp["method"].nunique() < len(comps):
            continue
        ds, ss, cs = _expected_seeds(task, master_seed)
        g0 = grp.iloc[0]
        if int(g0["data_seed"]) != ds or int(g0["split_seed"]) != ss or int(g0["cv_seed"]) != cs:
            n_seed_mismatch += 1
            continue
        grp = grp.drop_duplicates("method", keep="last")
        keep_idx.extend(grp.index.tolist())
        ok_keys.add(key)
    reused = old.loc[keep_idx].drop(columns=["_key"])
    if "arm_id" not in reused or reused["arm_id"].isna().any():
        reused["arm_id"] = [by_key[_task_key(a, b, c, d, e)][4] for a, b, c, d, e in
                            zip(reused.rho_arm, reused.generator, reused.phi_arm, reused.signal_scale, reused.rep)]
    log(f"      [comparator reuse] {len(ok_keys)} tasks reusable from {path.name} "
        f"({len(reused)} comparator rows); {n_seed_mismatch} tasks rejected for seed mismatch")
    return reused.reset_index(drop=True), ok_keys


def run_or_reuse_simulation(cfg, sim_kwargs, outdir, log):
    """Extend, reuse or rerun the Monte Carlo study (see CONFIG['simulation_mode'])."""
    raw_path, summary_path = outdir / "simulation_raw.csv", outdir / "simulation_summary.csv"
    mode = str(cfg.get("simulation_mode", "extend"))
    existing = pd.DataFrame()
    if mode in ("extend", "reuse") and raw_path.exists():
        existing = prepare_reused_simulation(pd.read_csv(raw_path))
        schema = _validate_simulation_schema(existing, sim_kwargs)
        if not schema["regime_matches_request"]:
            raise ValueError(f"existing simulation regime differs from the request: {schema}")
    elif mode == "reuse":
        raise FileNotFoundError("simulation_mode='reuse' but simulation_raw.csv is missing")

    all_tasks = build_simulation_tasks(sim_kwargs["rho"], sim_kwargs["phi"], sim_kwargs["generators"],
                                       sim_kwargs["n_reps"], sim_kwargs["extra_reps"],
                                       sim_kwargs["rho_arms"], sim_kwargs["phi_arms"],
                                       sim_kwargs.get("high_signal"))
    design_keys = {_task_key(t[1], t[2], t[3], t[5], t[0]) for t in all_tasks}
    done = completed_task_keys(existing, len(DEFAULT_METHODS)) if not existing.empty else set()
    missing_keys = design_keys - done
    log(f"\n[3/5] Simulation study (mode={mode}): design {len(design_keys)} tasks; "
        f"{len(design_keys & done)} complete in {raw_path.name}, {len(missing_keys)} to run")
    provenance = {"mode": mode, "design_tasks": len(design_keys),
                  "complete_before_run": len(design_keys & done), "new_tasks": 0,
                  "comparator_reuse_tasks": 0}

    pieces = [existing] if not existing.empty else []
    if mode != "reuse" and missing_keys:
        reuse_path = cfg.get("reuse_comparators_from")
        reused_rows, reuse_keys = (pd.DataFrame(), set())
        if reuse_path and cfg["full"]:
            reused_rows, reuse_keys = comparator_rows_for_reuse(
                reuse_path, all_tasks, sim_kwargs, int(sim_kwargs["seed"]), log)
            reuse_keys &= missing_keys
            if not reused_rows.empty:
                rk = [_task_key(a, b, c, d, e) for a, b, c, d, e in
                      zip(reused_rows.rho_arm, reused_rows.generator, reused_rows.phi_arm,
                          reused_rows.signal_scale, reused_rows.rep)]
                reused_rows = reused_rows[[k in reuse_keys for k in rk]]
        provenance["comparator_reuse_tasks"] = len(reuse_keys)
        log(f"      n={sim_kwargs['n']}  p={sim_kwargs['p']}  B(core)={sim_kwargs['n_reps']}  "
            f"B(off-core)={sim_kwargs['extra_reps']}  alpha grid={list(sim_kwargs['alpha_grid'])}  "
            f"high-signal={sim_kwargs.get('high_signal')}")
        _prewarm_numba()
        common = dict(n_jobs=cfg["jobs"], backend=cfg.get("sim_backend", "loky"), verbose=0,
                      joblib_batch_size=int(cfg.get("simulation_joblib_batch_size", 1)),
                      pre_dispatch=cfg.get("simulation_pre_dispatch", "2*n_jobs"),
                      progress_interval=int(cfg.get("simulation_progress_interval", 1)),
                      checkpoint_dir=outdir / "sim_checkpoints",
                      checkpoint_batch_size=int(cfg.get("simulation_checkpoint_batch_size", 1)),
                      resume_checkpoints=bool(cfg.get("simulation_resume_checkpoints", True)))
        t0 = time.time()
        if reuse_keys:
            log(f"      stage A: DA-CBR only on {len(reuse_keys)} tasks with reused comparators")
            dacbr_only = tuple(m for m in DEFAULT_METHODS if m[0] == "dacbr")
            new_a = run_simulation_study(methods=dacbr_only, skip_keys=design_keys - reuse_keys,
                                         **common, **sim_kwargs)
            pieces += [new_a, reused_rows]
        rest = missing_keys - reuse_keys
        if rest:
            log(f"      stage B: all six methods on {len(rest)} tasks")
            new_b = run_simulation_study(methods=DEFAULT_METHODS, skip_keys=design_keys - rest,
                                         **common, **sim_kwargs)
            pieces.append(new_b)
        provenance["new_tasks"] = len(missing_keys)
        log(f"      simulation fitting finished in {time.time() - t0:.1f}s")
    pieces = [p for p in pieces if p is not None and not p.empty]
    if not pieces:
        raise RuntimeError("no simulation rows available")
    raw = pd.concat(pieces, ignore_index=True, sort=False)
    keys = [_task_key(a, b, c, d, e) for a, b, c, d, e in
            zip(raw.rho_arm, raw.generator, raw.phi_arm, raw.signal_scale, raw.rep)]
    raw = raw[[k in design_keys for k in keys]]
    raw = raw.drop_duplicates(subset=list(TASK_KEY_COLS) + ["method"], keep="last")
    raw = raw.sort_values(["signal_scale", "rho_arm", "generator", "phi_arm", "rep", "method"],
                          kind="stable").reset_index(drop=True)
    raw.to_csv(raw_path, index=False)
    summary = summarize_simulation(raw); summary.to_csv(summary_path, index=False)
    summarize_simulation_balanced(raw).to_csv(outdir / "simulation_summary_balanced.csv", index=False)
    simulation_cell_manifest(raw).to_csv(outdir / "simulation_cell_manifest.csv", index=False)
    n_end = int(raw.tuning_at_endpoint.astype(bool).sum())
    log(f"      {len(raw)} fits in the final table; {n_end} selected a tuning-grid endpoint")
    _write_simulation_plots(raw, outdir)
    paired_tests(raw, reference="DA-CBR").to_csv(outdir / "paired_tests.csv", index=False)
    equivalence_tests_simulation(raw, margin=cfg.get("tost_margin_nll")).to_csv(
        outdir / "tost_simulation.csv", index=False)
    check = _check_simulation_artifacts(raw, outdir)
    log(f"      simulation artifact check: {'PASS' if check['all_present'] else 'FAIL'}")
    write_artifact_manifest(outdir, ["simulation_raw.csv", "simulation_summary.csv",
                                     "simulation_summary_balanced.csv",
                                     "simulation_cell_manifest.csv", "paired_tests.csv",
                                     "tost_simulation.csv"])
    return raw, summary, provenance


def bci_data_quality_check(csv_path, response_col, drop_columns=None):
    """Validate the BCI matrix before any split or model fitting."""
    drop_columns = set(drop_columns or [])
    df = pd.read_csv(csv_path)
    problems = []
    if len(df) != 50:
        problems.append(f"expected 50 plots, found {len(df)}")
    if "plot_id" in df.columns and not df["plot_id"].is_unique:
        problems.append("plot_id is not unique")
    if response_col not in df.columns:
        problems.append(f"missing response column {response_col!r}")
    species = [c for c in df.columns if c not in drop_columns]
    numeric = df[species].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        problems.append("missing or nonnumeric values in count columns")
    arr = numeric.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        problems.append("nonfinite values in count columns")
    if np.any(arr < 0):
        problems.append("negative values in count columns")
    if np.any(arr != np.floor(arr)):
        problems.append("fractional values in count columns")
    all_zero = [c for c in species if float(numeric[c].sum()) == 0.0]
    if all_zero:
        problems.append(f"all-zero species columns: {all_zero[:5]}")
    y = numeric[response_col].to_numpy(dtype=float) if response_col in numeric else np.array([])
    return {
        "passed": not problems,
        "path": str(Path(csv_path).resolve()),
        "n_plots": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_species_columns": int(len(species)),
        "response_col": response_col,
        "response_mean": float(y.mean()) if y.size else None,
        "response_zero_fraction": float(np.mean(y == 0)) if y.size else None,
        "response_min": float(y.min()) if y.size else None,
        "response_max": float(y.max()) if y.size else None,
        "all_zero_species": all_zero,
        "problems": problems,
    }


def _validate_plot_outputs(outdir, dataset_names):
    """Check that the paper-facing figure set exists and is non-empty."""
    expected = ["fig1_objective_descent.png", "fig2_regularization_path.png", "fig3_poisson_limit.png"]
    for name in dataset_names:
        expected.extend([
            f"fig9_real_{name}_comparison.png",
            f"fig10_{name}_observed_vs_predicted.png",
            f"fig11_{name}_split_diagnostics.png",
            f"fig12_{name}_tuning_endpoints.png",
            f"fig13_{name}_active_set_stability.png",
            f"fig14_{name}_paired_differences.png",
            f"fig15_{name}_feature_recurrence.png",
            f"fig16_{name}_adaptive_grid_sensitivity.png",
            f"fig17_{name}_calibration_tail_error.png",
        ])
    status = {name: bool((outdir / name).exists() and (outdir / name).stat().st_size > 0) for name in expected}
    return {"expected": expected, "files": status, "all_present": bool(status) and all(status.values())}


def _write_figure_guide(outdir, dataset_names):
    """Write a compact legend for the figure numbering and annotations."""
    names = ", ".join(dataset_names) if dataset_names else "the configured real-data set"
    lines = [
        "# DA-CBR (DACBR32) figure guide",
        "",
        f"Real-data figures use the directly refit adaptive pass ({names}) plus two post hoc reference fits "
        "on the same splits: an unpenalized NB2 refit on the DA-CBR support and the NB2 intercept-only model.",
        "",
        "- Figures 1–3: numerical diagnostics (accepted descent, regularization paths, Poisson-limit convergence).",
        "- Simulation figures: one set per (rho, phi) arm; files with '_signal2' are the high-signal arm "
        "(coefficient magnitudes x2). 'coefficient_mse_rel_zero' = coefficient MSE / MSE of the zero vector.",
        "- Figure 9: held-out metrics on linear axes; bars mean ± split-level SE, diamonds medians; last panel is the "
        "pooled observed-on-predicted log1p calibration slope (ideal 1; NA when predictions are constant within splits).",
        "- Figure 10: held-out observed-versus-predicted counts on the log1p scale.",
        "- Figure 11: split-level distributions over repeated plot-level 75/25 splits.",
        "- Figure 12: fraction of method-by-split fits at each tuning boundary.",
        "- Figure 13: active-set size across splits; zero is an empty model.",
        "- Figure 14: paired loss differences (other minus DA-CBR) with Nadeau–Bengio corrected 95% intervals.",
        "- Figure 15: selected-feature recurrence.",
        "- Figure 16: tuning-grid endpoint pressure after the adaptive refit (descriptive).",
        "- Figure 17: binned calibration and upper-tail error at the pooled 90th observed-count percentile.",
        "",
        "NB MCP+ridge and NB SCAD+ridge are MCP/SCAD with an additional ridge term (Mnet-type).",
        "Real-data tests: Nadeau–Bengio corrected resampled t with Holm; TOST only with an externally fixed margin.",
        "",
    ]
    (outdir / "FIGURE_GUIDE.md").write_text("\n".join(lines))


# =======================================================================
# SECTION 11 -- Paper outputs (figures and tables of the manuscript draft)
# =======================================================================
PAPER_COLORS = {"DA-CBR": "#2a78d6", "NB MCP+ridge": "#eb6834", "NB SCAD+ridge": "#1baf7a",
                "NB Lasso": "#eda100", "NB Elastic Net": "#e87ba4", "NB Ridge": "#008300",
                REFIT_LABEL: "#6250d6", NULL_LABEL: "#8a8984",
                "DA-CBR (alpha=1)": "#7fb2ee", "DA-CBR (unweighted)": "#173f73"}
PAPER_GEN = {"poisson": "Poisson", "nb2": "NB2", "zero_inflated_nb2": "ZI-NB2",
             "contaminated_nb2": "Cont-NB2", "covariate_dependent_dispersion": "CD-disp"}
COMPARATORS = ["NB MCP+ridge", "NB SCAD+ridge", "NB Lasso", "NB Elastic Net", "NB Ridge"]
ABLATION_METHODS = [("dacbr", "alpha1", "DA-CBR (alpha=1)"),
                    ("dacbr", "unweighted", "DA-CBR (unweighted)")]


def _paper_style():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": "#52514e",
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2})


def _save_fig(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _mean_ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan, np.nan
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    q = float(stats.t.ppf(0.975, len(x) - 1))
    return m, se, m - q * se, m + q * se


def simulation_method_tables(sim):
    """Prediction, selection and numerical tables (one row per method)."""
    pred, sel, num = [], [], []
    for m, g in sim.groupby("method"):
        nb2 = g[g.generator.eq("nb2")]
        nll, nll_se, _, _ = _mean_ci(g.nb_nll); mae_, mae_se, _, _ = _mean_ci(g.mae)
        de, de_se, _, _ = _mean_ci(nb2.dispersion_error)
        cs = pd.to_numeric(g.calibration_slope, errors="coerce")
        pred.append(dict(method=m, n_fits=len(g), nb_nll_mean=nll, nb_nll_se=nll_se, mae_mean=mae_, mae_se=mae_se,
                         dispersion_error_nb2_mean=de, dispersion_error_nb2_se=de_se,
                         calibration_slope_log1p_mean=float(cs.mean()), calibration_slope_log1p_median=float(cs.median()),
                         calibration_intercept_log1p_median=float(pd.to_numeric(g.calibration_intercept, errors="coerce").median())))
        sel.append(dict(method=m, precision=float(g.selection_precision.mean()), recall=float(g.selection_recall.mean()),
                        f1=float(g.selection_f1.mean()), hamming=float(g.hamming_distance.mean()),
                        n_active_mean=float(g.n_active.mean()), n_active_median=float(g.n_active.median()),
                        coef_mse_rel_zero=float(g.coefficient_mse_rel_zero.mean()),
                        coef_mse_rel_zero_median=float(g.coefficient_mse_rel_zero.median())))
        rec = dict(method=m, converged=float(g.converged.astype(bool).mean()),
                   grid_edge=float(g.tuning_at_endpoint.astype(bool).mean()),
                   runtime_median_s=float(g.runtime_s.median()),
                   outer_iterations_median=float(g.n_iter.median()),
                   curvature_margin_positive=float((pd.to_numeric(g.curvature_margin, errors="coerce") > 0).mean()))
        if "cert_ok" in g and g.cert_ok.notna().any():
            rec.update(certificate_applicable=float(g.cert_testable.astype(bool).mean()),
                       certified=float(g.cert_ok.astype(bool).mean()))
        num.append(rec)
    order = lambda d: d.set_index("method").reindex([m for m in ["DA-CBR"] + COMPARATORS
                                                    if m in d.method.values]).reset_index()
    return order(pd.DataFrame(pred)), order(pd.DataFrame(sel)), order(pd.DataFrame(num))


def simulation_effects(sim, reference="DA-CBR"):
    """Setting-level paired effects with 95% t intervals, and the design-weighted
    average of the setting means with a stratified (between-setting independent)
    standard error. No symmetry assumption is made, and the design average
    describes this simulation design only."""
    key = ["generator", "rho_arm", "phi_arm", "rep"]
    ref = sim[sim.method.eq(reference)].set_index(key)
    cell_rows, design_rows = [], []
    metrics = [("nb_nll", None), ("mae", None), ("dispersion_error", "nb2"),
               ("coefficient_mse_rel_zero", None), ("selection_f1", None), ("hamming_distance", None)]
    for comp in [m for m in COMPARATORS if m in set(sim.method)]:
        oth = sim[sim.method.eq(comp)].set_index(key)
        for met, only in metrics:
            d = (ref[met] - oth[met]).dropna()
            if only:
                d = d[d.index.get_level_values("generator") == only]
            if d.empty:
                continue
            per = []
            for (g_, r_, p_), dd in d.groupby(level=["generator", "rho_arm", "phi_arm"]):
                m, se, lo, hi = _mean_ci(dd.values)
                base = float(oth.loc[dd.index, met].mean())
                per.append(dict(comparator=comp, metric=met, generator=g_, rho=r_, phi=p_, n=len(dd),
                                mean_difference=m, se=se, ci95_low=lo, ci95_high=hi,
                                relative_difference_pct=100 * m / base if base else np.nan))
            cell_rows.extend(per)
            P = pd.DataFrame(per)
            S = len(P)
            dm = float(P.mean_difference.mean())
            dse = float(np.sqrt(np.nansum(P.se ** 2)) / S)
            base = float(oth.loc[d.index, met].mean())
            better = (P.mean_difference > 0) if met in ("selection_f1",) else (P.mean_difference < 0)
            excl = (P.ci95_high < 0) if met != "selection_f1" else (P.ci95_low > 0)
            design_rows.append(dict(comparator=comp, metric=met, settings=S,
                                    design_mean_difference=dm, design_se=dse,
                                    ci95_low=dm - 1.96 * dse, ci95_high=dm + 1.96 * dse,
                                    relative_difference_pct=100 * dm / base if base else np.nan,
                                    settings_favouring_dacbr=int(better.sum()),
                                    settings_ci_excluding_zero_favouring_dacbr=int(excl.sum())))
    return pd.DataFrame(cell_rows), pd.DataFrame(design_rows)


def predictive_calibration(pred, rng_seed=20260729):
    """Count-scale and distributional calibration of held-out predictions.

    log1p regression slope/intercept are descriptive association measures only.
    Added: count-scale OLS of y on mu_hat, total ratio sum(mu)/sum(y), randomized
    PIT under NB2(mu_hat, phi_hat) with its KS distance from uniform, and coverage
    of central 80% and 90% NB2 predictive intervals. Split-averaged values are
    reported next to pooled ones because plots recur across overlapping test sets.
    """
    rng = np.random.default_rng(rng_seed)
    out, pits = [], {}
    for m, g in pred.groupby("method"):
        y = g.y_true.to_numpy(float); mu = g.mu_pred.to_numpy(float)
        ph = np.maximum(g.phi_hat.to_numpy(float), 1e-10)
        r = 1.0 / ph; pp = r / (r + mu)
        F = stats.nbinom.cdf(y, r, pp); Fm = np.where(y > 0, stats.nbinom.cdf(y - 1, r, pp), 0.0)
        u = Fm + rng.uniform(size=len(y)) * (F - Fm)
        pits[m] = u
        lo80, hi80 = stats.nbinom.ppf(0.10, r, pp), stats.nbinom.ppf(0.90, r, pp)
        lo90, hi90 = stats.nbinom.ppf(0.05, r, pp), stats.nbinom.ppf(0.95, r, pp)
        rec = dict(method=m, n_predictions=len(y),
                   total_ratio_pred_over_obs=float(mu.sum() / y.sum()),
                   pit_ks_distance=float(stats.kstest(u, "uniform").statistic),
                   coverage80=float(np.mean((y >= lo80) & (y <= hi80))),
                   coverage90=float(np.mean((y >= lo90) & (y <= hi90))))
        x = np.log1p(mu); z = np.log1p(y)
        if np.std(x) > 1e-10:
            b1, b0 = np.polyfit(x, z, 1); rec.update(log1p_slope_pooled=float(b1), log1p_intercept_pooled=float(b0))
            c1, c0 = np.polyfit(mu, y, 1); rec.update(count_slope_pooled=float(c1), count_intercept_pooled=float(c0))
        per = []
        for _, h in g.groupby("split"):
            xs, zs = np.log1p(h.mu_pred.to_numpy(float)), np.log1p(h.y_true.to_numpy(float))
            if np.std(xs) > 1e-10 and len(xs) > 2:
                per.append(np.polyfit(xs, zs, 1))
        if per:
            per = np.array(per)
            rec.update(log1p_slope_split_mean=float(per[:, 0].mean()), log1p_intercept_split_mean=float(per[:, 1].mean()),
                       splits_with_slope=int(len(per)))
        out.append(rec)
    return pd.DataFrame(out), pits


def write_paper_outputs(outdir, sim=None, real_raw=None, real_pred=None, real_initial=None,
                        ablation=None, log=print):
    """Six manuscript figures (+ high-signal, ablation, PIT) and every quoted number."""
    outdir = Path(outdir); folder = outdir / "paper"; folder.mkdir(exist_ok=True)
    _paper_style()
    numbers = {}
    if sim is not None and not sim.empty:
        sim = prepare_reused_simulation(sim.copy())
        base = sim[np.isclose(sim.signal_scale, 1.0)]
        hs = sim[~np.isclose(sim.signal_scale, 1.0)]
        for tag, part in (("base", base), ("high_signal", hs)):
            if part.empty:
                continue
            p_, s_, n_ = simulation_method_tables(part)
            p_.to_csv(folder / f"table_sim_{tag}_prediction.csv", index=False)
            s_.to_csv(folder / f"table_sim_{tag}_selection.csv", index=False)
            n_.to_csv(folder / f"table_sim_{tag}_numerical.csv", index=False)
            ce, de = simulation_effects(part)
            ce.to_csv(folder / f"table_sim_{tag}_setting_effects.csv", index=False)
            de.to_csv(folder / f"table_sim_{tag}_design_effects.csv", index=False)
            numbers[tag] = {"replications_per_setting": int(part.groupby(["generator", "rho_arm", "phi_arm"]).rep.nunique().min()),
                            "settings": int(part.groupby(["generator", "rho_arm", "phi_arm"]).ngroups)}
        if not base.empty:
            d = base[base.generator.eq("nb2")].groupby(["rho_arm", "phi_arm", "method"]).dispersion_error.mean().unstack()
            d.to_csv(folder / "table_sim_nb2_dispersion.csv")
            dac = base[base.method.eq("DA-CBR")]
            if "cert_reason" in dac:
                dac.cert_reason.value_counts().rename_axis("reason").reset_index(name="fits").to_csv(
                    folder / "table_sim_certificate_reasons.csv", index=False)
            dac.selected_alpha.value_counts(normalize=True).rename_axis("alpha").reset_index(name="share").to_csv(
                folder / "table_sim_selected_alpha.csv", index=False)
            _paper_simulation_figures(outdir, base, folder)
        if not hs.empty:
            _paper_high_signal_figure(hs, folder)
    if ablation is not None and not ablation.empty and sim is not None:
        ab = pd.concat([sim[sim.method.isin(["DA-CBR", "NB MCP+ridge", "NB SCAD+ridge"])
                            & sim.generator.eq("nb2") & np.isclose(sim.signal_scale, 1.0)], ablation],
                       ignore_index=True, sort=False)
        keys = ab[ab.method.isin([m[2] for m in ABLATION_METHODS])][["rho_arm", "phi_arm", "rep"]].drop_duplicates()
        ab = ab.merge(keys, on=["rho_arm", "phi_arm", "rep"])
        t = ab.groupby("method").agg(dispersion_error=("dispersion_error", "mean"), nb_nll=("nb_nll", "mean"),
                                     mae=("mae", "mean"), calibration_slope_median=("calibration_slope", "median"),
                                     n_active_mean=("n_active", "mean"), precision=("selection_precision", "mean"),
                                     recall=("selection_recall", "mean"), fits=("rep", "size")).reset_index()
        t.to_csv(folder / "table_ablation_nb2.csv", index=False)
        ab.groupby(["rho_arm", "phi_arm", "method"]).dispersion_error.mean().unstack().to_csv(
            folder / "table_ablation_nb2_dispersion_by_setting.csv")
        _paper_ablation_figure(ab, folder)
    if real_raw is not None and not real_raw.empty:
        _paper_bci_outputs(real_raw, real_pred, real_initial, folder, numbers)
    (folder / "paper_numbers.json").write_text(json.dumps(numbers, indent=2, default=float))
    log(f"      paper figures and tables written to {folder}")
    return folder


def _paper_simulation_figures(outdir, S0, folder):
    traces_path = outdir / "diagnostic_traces.json"
    if traces_path.exists():
        tr = json.loads(traces_path.read_text())
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for lab, q in tr["objectives"].items():
            q = np.asarray(q, float); g = np.maximum(q - q[-1], 1e-12)
            ax[0].plot(np.arange(len(q)), g, color=PAPER_COLORS.get(lab, "#444"), lw=2.2 if lab == "DA-CBR" else 1.6, label=lab)
        ax[0].set_yscale("log"); ax[0].set_xlabel("outer IRLS iteration"); ax[0].set_ylabel("$Q^{(t)}-Q^{(T)}$")
        ax[0].legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, handlelength=1.5)
        pl = tr.get("poisson_limit")
        if pl:
            ax[1].plot(pl["phi"], pl["gaps"], color=PAPER_COLORS["DA-CBR"], marker="o", ms=5)
            ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].invert_xaxis()
            ax[1].set_xlabel(r"$\phi$ (fixed)"); ax[1].set_ylabel(r"$|Q_n-Q_n^{\rm P}|$")
        for a, t in zip(ax, ["(a)", "(b)"]):
            a.text(-0.12, 1.02, t, transform=a.transAxes, fontsize=9)
        _save_fig(fig, folder, "diagnostics")
    S = S0.groupby(["rho_arm", "phi_arm", "generator", "method"]).agg(
        nll=("nb_nll", "mean"), mae=("mae", "mean"), cmz=("coefficient_mse_rel_zero", "mean"),
        prec=("selection_precision", "mean"), rec=("selection_recall", "mean"),
        de=("dispersion_error", "mean")).reset_index()
    comps = [m for m in COMPARATORS if m in set(S.method)]
    d = S[S.generator.eq("nb2")]; cells = sorted(d[["rho_arm", "phi_arm"]].drop_duplicates().itertuples(index=False))
    if cells:
        fig, ax = plt.subplots(figsize=(7.2, 2.6)); w = 0.13
        for i, m in enumerate(["DA-CBR"] + comps):
            v = [float(d[(d.rho_arm == r) & (d.phi_arm == p) & (d.method == m)].de.mean()) for r, p in cells]
            ax.bar(np.arange(len(cells)) + (i - 2.5) * w, v, width=w * 0.9, color=PAPER_COLORS[m], label=m,
                   edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(cells)), [fr"$\rho$={r:g}, $\phi$={p:g}" for r, p in cells])
        ax.set_ylabel(r"mean $|\hat\phi-\phi|$"); ax.legend(ncol=6, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.18))
        _save_fig(fig, folder, "dispersion")
    rows = []
    for (r, p, g), gg in S.groupby(["rho_arm", "phi_arm", "generator"]):
        gg = gg.set_index("method")
        if "DA-CBR" not in gg.index:
            continue
        o = gg.loc[[c for c in comps if c in gg.index]]
        rows.append(dict(cell=f"{PAPER_GEN.get(g, g)} ({r:g},{p:g})", rho=r, phi=p, g=g,
                         nll=100 * (gg.loc["DA-CBR", "nll"] - o.nll.min()) / o.nll.min(),
                         mae=100 * (gg.loc["DA-CBR", "mae"] - o.mae.min()) / o.mae.min(),
                         cmz=gg.loc["DA-CBR", "cmz"], cmz_best=o.cmz.min()))
    T = pd.DataFrame(rows).sort_values(["rho", "g", "phi"]).reset_index(drop=True)
    T.to_csv(folder / "table_sim_setting_relative_to_best.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 5.0), sharey=True); y = np.arange(len(T))[::-1]
    for a, col, lab in [(ax[0], "nll", "NB NLL, % vs best comparator"), (ax[1], "mae", "MAE, % vs best comparator")]:
        a.axvline(0, color="#52514e", lw=0.8); a.scatter(T[col], y, color=PAPER_COLORS["DA-CBR"], s=18, zorder=3); a.set_xlabel(lab)
    ax[2].axvline(1, color="#52514e", lw=0.8)
    ax[2].scatter(T.cmz_best, y, color="#a3a29c", s=18, label="best comparator", zorder=2)
    ax[2].scatter(T.cmz, y, color=PAPER_COLORS["DA-CBR"], s=18, label="DA-CBR", zorder=3)
    ax[2].set_xlabel("coef. MSE / zero-estimator MSE"); ax[2].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax[0].set_yticks(y, T.cell, fontsize=7)
    n05 = int((T.rho == T.rho.min()).sum())
    for a in ax:
        a.axhline(len(T) - n05 - 0.5, color="#e4e3df", lw=1)
    fig.tight_layout(); _save_fig(fig, folder, "cells")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for a, rho in zip(ax, sorted(S.rho_arm.unique())[:2]):
        s = S[(S.rho_arm == rho) & S.method.isin(["DA-CBR", "NB MCP+ridge", "NB SCAD+ridge", "NB Elastic Net"])]
        o, dd = s[s.method != "DA-CBR"], s[s.method == "DA-CBR"]
        a.scatter(o.rec, o.prec, color="#a3a29c", s=14, label="MCP+ridge, SCAD+ridge, EN")
        a.scatter(dd.rec, dd.prec, color=PAPER_COLORS["DA-CBR"], s=18, label="DA-CBR")
        a.set_xlabel("selection recall"); a.set_title(fr"$\rho={rho:g}$", loc="left", fontsize=9)
    ax[0].set_ylabel("selection precision"); ax[-1].legend(fontsize=7, loc="lower left")
    _save_fig(fig, folder, "selection")


def _paper_high_signal_figure(hs, folder):
    S = hs.groupby(["generator", "rho_arm", "phi_arm", "method"]).agg(
        cmz=("coefficient_mse_rel_zero", "mean"), f1=("selection_f1", "mean")).reset_index()
    S["cell"] = [f"{PAPER_GEN.get(g, g)} ({r:g},{p:g})" for g, r, p in zip(S.generator, S.rho_arm, S.phi_arm)]
    cells = list(dict.fromkeys(S.sort_values(["rho_arm", "generator", "phi_arm"]).cell))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True); y = np.arange(len(cells))[::-1]
    for a, col, lab in [(ax[0], "cmz", "coef. MSE / zero-estimator MSE"), (ax[1], "f1", "selection $F_1$")]:
        for m in ["DA-CBR"] + COMPARATORS:
            v = S[S.method.eq(m)].set_index("cell").reindex(cells)[col]
            a.scatter(v, y, s=16 if m == "DA-CBR" else 10, color=PAPER_COLORS[m], label=m, zorder=3 if m == "DA-CBR" else 2)
        a.set_xlabel(lab)
    ax[0].axvline(1, color="#52514e", lw=0.8); ax[0].set_yticks(y, cells, fontsize=7)
    ax[1].legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(-1.1, 1.0), ncol=3)
    _save_fig(fig, folder, "high_signal")


def _paper_ablation_figure(ab, folder):
    order = ["DA-CBR", "DA-CBR (alpha=1)", "DA-CBR (unweighted)", "NB MCP+ridge", "NB SCAD+ridge"]
    d = ab.groupby(["rho_arm", "phi_arm", "method"]).dispersion_error.mean().reset_index()
    cells = sorted(d[["rho_arm", "phi_arm"]].drop_duplicates().itertuples(index=False))
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); w = 0.15
    for i, m in enumerate([m for m in order if m in set(d.method)]):
        v = [float(d[(d.rho_arm == r) & (d.phi_arm == p) & (d.method == m)].dispersion_error.mean()) for r, p in cells]
        ax.bar(np.arange(len(cells)) + (i - 2) * w, v, width=w * 0.9, color=PAPER_COLORS.get(m, "#444"), label=m,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(cells)), [fr"$\rho$={r:g}, $\phi$={p:g}" for r, p in cells])
    ax.set_ylabel(r"mean $|\hat\phi-\phi|$"); ax.legend(ncol=5, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.18))
    _save_fig(fig, folder, "ablation_dispersion")


def _paper_bci_outputs(B, P, B0, folder, numbers):
    order = ["DA-CBR", REFIT_LABEL, NULL_LABEL, "NB Lasso", "NB MCP+ridge", "NB SCAD+ridge", "NB Elastic Net", "NB Ridge"]
    meth = [m for m in order if m in set(B.method)]
    summ = B.groupby("method").agg(nb_nll_mean=("nb_nll", "mean"), nb_nll_median=("nb_nll", "median"),
                                   mae_mean=("mae", "mean"), mae_median=("mae", "median"),
                                   common_phi_nll_mean=("nb_nll_common_phi", "mean"),
                                   n_active_mean=("n_active", "mean"), n_active_median=("n_active", "median"),
                                   phi_hat_median=("phi_hat", "median"), runtime_median_s=("runtime_s", "median")
                                   ).reindex(meth).reset_index()
    cal, pits = predictive_calibration(P)
    summ = summ.merge(cal, on="method", how="left")
    summ.to_csv(folder / "table_bci_summary.csv", index=False)
    tests = paired_tests_real(B)
    tests.to_csv(folder / "table_bci_tests.csv", index=False)
    ref = B[B.method.eq(REFIT_LABEL)]
    if not ref.empty:
        cols = [c for c in ["split", "support_size", "design_rank", "refit_identifiable", "refit_converged",
                            "fit_note", "nb_nll", "mae"] if c in ref]
        ref[cols].to_csv(folder / "table_bci_support_refit_diagnostics.csv", index=False)
        ok = ref[ref.get("refit_identifiable", pd.Series(True, index=ref.index)).astype(bool)]
        sub = B[B.split.isin(ok.split)]
        paired_tests_real(sub[sub.method.isin(["DA-CBR", REFIT_LABEL])]).to_csv(
            folder / "table_bci_support_refit_tests_identifiable_splits.csv", index=False)
    if B0 is not None and not B0.empty:
        a = B0.groupby("method").agg(nb_nll_mean=("nb_nll", "mean"), nb_nll_median=("nb_nll", "median"),
                                     mae_mean=("mae", "mean"), n_active_median=("n_active", "median"),
                                     grid_edge=("tuning_at_endpoint", "mean")).add_suffix("_fixed_grid")
        b = B[B.method.isin(B0.method.unique())].groupby("method").agg(
            nb_nll_mean=("nb_nll", "mean"), nb_nll_median=("nb_nll", "median"), mae_mean=("mae", "mean"),
            n_active_median=("n_active", "median"), grid_edge=("tuning_at_endpoint", "mean")).add_suffix("_nested")
        a.join(b).reset_index().to_csv(folder / "table_bci_grid_protocol_sensitivity.csv", index=False)
        if "grid_expansion_rounds" in B:
            B[B.method.isin(B0.method.unique())].groupby("method").grid_expansion_rounds.agg(
                ["mean", "max", lambda v: float((v > 0).mean())]).rename(columns={"<lambda_0>": "share_expanded"}).to_csv(
                folder / "table_bci_grid_expansion.csv")
    dac = B[B.method.eq("DA-CBR")]
    if "cert_reason" in dac:
        dac.cert_reason.value_counts().rename_axis("reason").reset_index(name="splits").to_csv(
            folder / "table_bci_certificate_reasons.csv", index=False)
    numbers["bci"] = {"splits": int(B.split.nunique()), "methods": meth}
    short = {REFIT_LABEL: "DA-CBR support refit", NULL_LABEL: "intercept only", "NB MCP+ridge": "MCP+ridge",
             "NB SCAD+ridge": "SCAD+ridge", "NB Elastic Net": "Elastic Net", "NB Ridge": "Ridge", "NB Lasso": "Lasso",
             "DA-CBR": "DA-CBR"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0)); rng = np.random.default_rng(1)
    for a, met, lab in [(ax[0], "nb_nll", "held-out NB NLL"), (ax[1], "mae", "held-out MAE")]:
        for i, m in enumerate(meth):
            v = B[B.method == m][met].to_numpy()
            a.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=9, color=PAPER_COLORS.get(m, "#444"), alpha=.8, lw=0)
            a.plot([i - .28, i + .28], [np.median(v)] * 2, color="#0b0b0b", lw=1.4)
        a.set_xticks(range(len(meth)), [short.get(m, m) for m in meth], fontsize=6.5, rotation=40, ha="right"); a.set_ylabel(lab)
    ax[0].set_yscale("log"); ax[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_yticks([3, 4, 5, 7, 10], ["3", "4", "5", "7", "10"])
    fig.tight_layout(); _save_fig(fig, folder, "bci_splits")
    show = [m for m in ["DA-CBR", "NB MCP+ridge", NULL_LABEL] if m in set(P.method)]
    fig, ax = plt.subplots(1, len(show), figsize=(7.2, 2.6), sharex=True, sharey=True)
    for a, m in zip(np.atleast_1d(ax), show):
        q = P[P.method == m]
        a.plot([0, 5], [0, 5], color="#52514e", lw=0.8, ls="--")
        a.scatter(np.log1p(q.mu_pred), np.log1p(q.y_true), s=8, color=PAPER_COLORS.get(m, "#444"), alpha=.6, lw=0)
        a.set_title(short.get(m, m), loc="left", fontsize=8.5); a.set_xlabel(r"$\log(1+\hat\mu)$")
    np.atleast_1d(ax)[0].set_ylabel(r"$\log(1+y)$"); fig.tight_layout(); _save_fig(fig, folder, "bci_calibration")
    fig, ax = plt.subplots(1, len(show), figsize=(7.2, 2.3), sharey=True)
    for a, m in zip(np.atleast_1d(ax), show):
        a.hist(pits[m], bins=10, range=(0, 1), color=PAPER_COLORS.get(m, "#444"), edgecolor="white")
        a.axhline(len(pits[m]) / 10, color="#52514e", lw=0.8, ls="--")
        a.set_title(short.get(m, m), loc="left", fontsize=8.5); a.set_xlabel("randomized PIT")
    np.atleast_1d(ax)[0].set_ylabel("count"); fig.tight_layout(); _save_fig(fig, folder, "bci_pit")


CONFIG = {
    # Full mode is the paper-facing run; smoke_config() gives a short test run.
    "full": True,
    # "extend": reuse complete tasks in <output>/simulation_raw.csv and checkpoints,
    #           run only what is missing (default, makes the run resumable);
    # "reuse":  no Monte Carlo fitting, re-summarise the existing table;
    # "fresh":  ignore simulation_raw.csv (checkpoints of the same design are still used).
    "simulation_mode": "extend",
    # Optional: path to a DACBR31/DACBR32 simulation_raw.csv. Comparator rows whose
    # data/split/CV seeds match this design are reused; DA-CBR is refit there.
    # Example: r"C:/Users/el_bakari/Dacbrv2/result/simulation_raw.csv". None = fit everything.
    "reuse_comparators_from": None,
    "run_ablation": True,             # DA-CBR alpha=1 and unweighted variants on the NB2 settings
    "run_real_data": True,
    "real_protocol": "nested_adaptive",   # or "fixed" (pre-specified grid only)
    "real_max_expansion_rounds": 2,
    "real_expand_decades": 2.0,
    "run_calibration_tail_analysis": True,
    "tost_margin_nll": None,          # TOST only against an externally fixed margin
    "output": _DEFAULT_OUTPUT,
    "jobs": -1,                       # all cores; use e.g. 6 to keep the machine responsive
    "sim_backend": "loky",
    "simulation_joblib_batch_size": 1,
    "simulation_pre_dispatch": "2*n_jobs",
    "simulation_progress_interval": 1,
    "simulation_checkpoint_batch_size": 1,   # one checkpoint file per finished task
    "simulation_resume_checkpoints": True,
    "seed": 20260729,
    "bridge_eps": 1e-6,
    "bridge_weight_delta": 1e-3,
    "bridge_weight_gamma": 1.0,
    "phi_min_nb": 1e-3,
    "cv_metric_primary": "own_nb_nll",
    # B = 100 in every base cell (core and off-core).
    "_sim_override": {"n_reps": 100, "extra_reps": 100,
                      "alpha_grid": (0.1, 0.3, 0.5, 0.7, 0.9)},
    "high_signal": {"scale": 2.0, "generators": ["poisson", "nb2"], "reps": 100},
    "_real_override": {"n_splits": 20, "cv": 5, "lambda1_n": 14, "lambda2_n": 9,
                       "lambda1_log10_range": (2.0, -5.0), "lambda2_log10_range": (-7.0, 5.0)},
    "_real_alpha_grid": (0.1, 0.3, 0.5, 0.7, 0.9, 0.99),
    "_real_fit_kwargs": {"max_outer": 200, "cd_max_iter": 400,
                         "tol": 1e-6, "cd_tol": 1e-6, "phi_max": 50.0,
                         "eps": 1e-6,
                         "bridge_weight_delta": 1e-3, "bridge_weight_gamma": 1.0,
                         "prediction_cap_factor": DEFAULT_PREDICTION_CAP_FACTOR},
    "datasets": [
        {
            "name": "BCI",
            "display_name": "BCI ecological tree counts",
            "response_col": "Alseis.blackiana",
            # The count table you supply; it is re-processed before analysis.
            "data_path": str(_SCRIPT_DIR / "bci_counts_processed.csv"),
            "min_plots_present": 1,
            "feature_transform": "log1p",
        },
    ],
}


def smoke_config(output=None):
    """Small end-to-end test (minutes). Uses its own output folder."""
    cfg = json.loads(json.dumps(CONFIG, default=list))
    cfg.update(full=False, output=output or str(_SCRIPT_DIR / "result_dacbr33_smoke"),
               run_ablation=True, real_max_expansion_rounds=1)
    cfg["_sim_override"] = {"n_reps": 2, "extra_reps": 2, "alpha_grid": (0.3, 0.7)}
    cfg["high_signal"] = {"scale": 2.0, "generators": ["nb2"], "reps": 2}
    cfg["_real_override"] = {"n_splits": 3, "cv": 3, "lambda1_n": 5, "lambda2_n": 3,
                             "lambda1_log10_range": (1.0, -3.0), "lambda2_log10_range": (-4.0, 2.0)}
    cfg["_real_alpha_grid"] = (0.3, 0.7)
    cfg["datasets"][0]["data_path"] = CONFIG["datasets"][0]["data_path"]
    return cfg


def run_ablation(cfg, sim_kwargs, outdir, log):
    """DA-CBR variants on the NB2 base settings, same seeds as the main study."""
    path = outdir / "simulation_ablation_raw.csv"
    tasks = build_simulation_tasks(sim_kwargs["rho"], sim_kwargs["phi"], sim_kwargs["generators"],
                                   sim_kwargs["n_reps"], sim_kwargs["extra_reps"], sim_kwargs["rho_arms"],
                                   sim_kwargs["phi_arms"], sim_kwargs.get("high_signal"))
    design = {_task_key(t[1], t[2], t[3], t[5], t[0]) for t in tasks}
    target = {_task_key(t[1], t[2], t[3], t[5], t[0]) for t in tasks if t[2] == "nb2" and t[5] == 1.0}
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    done = set()
    if not existing.empty:
        cnt = existing.groupby(list(TASK_KEY_COLS))["method"].nunique()
        done = {_task_key(*k) for k, v in cnt.items() if v >= len(ABLATION_METHODS)}
    todo = target - done
    log(f"\n[3b/5] Ablation (DA-CBR alpha=1, DA-CBR unweighted) on {len(target)} NB2 tasks; {len(todo)} to run")
    new = pd.DataFrame()
    if todo:
        _prewarm_numba()
        new = run_simulation_study(
            methods=tuple(ABLATION_METHODS), skip_keys=design - todo,
            n_jobs=cfg["jobs"], backend=cfg.get("sim_backend", "loky"), verbose=0,
            joblib_batch_size=int(cfg.get("simulation_joblib_batch_size", 1)),
            pre_dispatch=cfg.get("simulation_pre_dispatch", "2*n_jobs"),
            progress_interval=int(cfg.get("simulation_progress_interval", 1)),
            checkpoint_dir=outdir / "sim_checkpoints",
            checkpoint_batch_size=int(cfg.get("simulation_checkpoint_batch_size", 1)),
            resume_checkpoints=True, **sim_kwargs)
    ab = pd.concat([d for d in (existing, new) if not d.empty], ignore_index=True, sort=False)
    if not ab.empty:
        ab = ab.drop_duplicates(subset=list(TASK_KEY_COLS) + ["method"], keep="last")
        ab.to_csv(path, index=False)
    return ab


def _diagnostics_stage(cfg, outdir, log):
    log("\n[2/5] Diagnostic fit (objective descent, regularization path, Poisson limit)")
    diag_data = simulate_replication(n=150, p=60, rho=0.6, generator="nb2", phi=0.8, seed=cfg["seed"])
    pivot = fit_nb_ridge_pivot(diag_data.X, diag_data.y, lambda2_ridge=1.0)
    weights = adaptive_weights(pivot.coef, delta=1e-3, gamma=1.0)
    diag_fit = fit_dacbr(diag_data.X, diag_data.y, alpha=0.7, lambda1=0.02, lambda2=0.5, weights=weights,
                         beta0_init=pivot.intercept, beta_init=pivot.coef, phi_init=pivot.phi)
    log(f"      converged={diag_fit.converged}  iters={diag_fit.n_iter}  n_active={diag_fit.n_active}  "
        f"stationarity_residual={diag_fit.stationarity_residual:.2e}")
    obj_traces, phi_traces = compute_objective_traces(diag_data.X, diag_data.y, weights, pivot,
                                                      alpha=0.7, lambda1=0.02, lambda2=0.5)
    plot_objective_descent_all(obj_traces, phi_traces, outdir / "fig1_objective_descent.png")
    diag_cert = full_certificate_check(diag_data.X, diag_data.y, diag_fit, weights)
    log(f"      full local-minimality certificate on the diagnostic fit: {diag_cert['reason']}")
    plot_regularization_paths_all(diag_data.X, diag_data.y, weights, pivot, diag_data.beta,
                                  outdir / "fig2_regularization_path.png", alpha=0.7, lambda2=0.5)
    poisson_data = simulate_replication(n=100, p=30, rho=0.3, generator="poisson", seed=cfg["seed"])
    poisson_pivot = fit_nb_ridge_pivot(poisson_data.X, poisson_data.y, lambda2_ridge=1.0)
    gap_report = poisson_limit_check(poisson_data.X, poisson_data.y, alpha=0.5, lambda1=0.02, lambda2=0.1,
                                     weights=adaptive_weights(poisson_pivot.coef),
                                     beta0_init=poisson_pivot.intercept,
                                     beta_init=poisson_pivot.coef, phi_init=poisson_pivot.phi)
    log(f"      Poisson-limit gaps: {[f'{g:.2e}' for g in gap_report['gaps']]}")
    plot_poisson_limit(gap_report, outdir / "fig3_poisson_limit.png")
    (outdir / "diagnostic_traces.json").write_text(json.dumps({
        "objectives": obj_traces, "phi": phi_traces,
        "settings": {"n": 150, "p": 60, "rho": 0.6, "phi": 0.8, "generator": "nb2",
                     "alpha": 0.7, "lambda1": 0.02, "lambda2": 0.5,
                     "initialization": "nb2_ridge_pivot"},
        "active_set_size_dacbr": diag_fit.active_trace,
        "certificate": diag_cert,
        "poisson_limit": {"phi": list(gap_report["phi_maxes"]), "gaps": list(gap_report["gaps"])}},
        indent=2, default=float))


def _real_stage(cfg, outdir, log, sim_alpha):
    log("\n[4/5] BCI application (repeated random splits)")
    real_test_frac = 0.25
    over = cfg.get("_real_override", {})
    n_splits = int(over.get("n_splits", 20)); cv = int(over.get("cv", 5))
    l1n, l2n = int(over.get("lambda1_n", 14)), int(over.get("lambda2_n", 9))
    l1r = tuple(over.get("lambda1_log10_range", REAL_LAMBDA1_LOG10_RANGE))
    l2r = tuple(over.get("lambda2_log10_range", REAL_LAMBDA2_LOG10_RANGE))
    base_alpha = tuple(cfg.get("_real_alpha_grid", sim_alpha))
    out = {}
    for spec in cfg.get("datasets", []):
        name = spec["name"]; display = spec.get("display_name", name)
        src = Path(spec.get("data_path", "")).expanduser()
        if not src.exists():
            raise FileNotFoundError(f"{name}: data file not found at {src}. Put your count table there "
                                    f"or edit CONFIG['datasets'][0]['data_path'].")
        response_col = spec["response_col"]
        csv_path, predictor_cols, prep = preprocess_bci_counts(
            src, response_col, outdir, min_plots_present=int(spec.get("min_plots_present", 1)))
        log(f"      {name}: {prep['n_plots']} plots, {prep['n_predictors']} predictors after re-processing "
            f"(dropped {len(prep['dropped_all_zero']) + len(prep['dropped_constant']) + len(prep['dropped_rare'])}); "
            f"response mean {prep['response_mean']:.2f}, VMR {prep['response_vmr']:.1f}")
        dq = bci_data_quality_check(csv_path, response_col=response_col, drop_columns=["plot_id"])
        (outdir / "bci_data_quality_check.json").write_text(json.dumps(dq, indent=2))
        if dq["problems"] and any("expected 50 plots" not in p for p in dq["problems"]):
            raise ValueError("data-quality checks failed: " + "; ".join(dq["problems"]))
        ftrans = spec.get("feature_transform", "log1p")
        app = run_real_data_application(
            str(csv_path), response_col=response_col, predictor_cols=predictor_cols,
            n_splits=n_splits, test_frac=real_test_frac, cv=cv, lambda1_n=l1n, lambda2_n=l2n,
            seed=cfg["seed"], n_jobs=cfg["jobs"], alpha_grid=base_alpha,
            backend=cfg.get("sim_backend", "loky"), fit_kwargs=dict(cfg.get("_real_fit_kwargs", {})),
            feature_transform=ftrans, lambda1_log10_range=l1r, lambda2_log10_range=l2r,
            checkpoint_dir=outdir / "real_checkpoints", stage=f"{name}_{cfg.get('real_protocol')}",
            protocol=cfg.get("real_protocol", "nested_adaptive"),
            max_rounds=int(cfg.get("real_max_expansion_rounds", 2)),
            expand_decades=float(cfg.get("real_expand_decades", 2.0)))
        fits, preds = app["raw"].copy(), app["predictions"].copy()
        init_fits, init_preds = app["initial_raw"].copy(), app["initial_predictions"].copy()
        for d in (fits, init_fits):
            d["dataset"] = name
        init_fits.to_csv(outdir / f"real_{name}_initial_raw.csv", index=False)
        init_preds.to_csv(outdir / f"real_{name}_initial_predictions.csv", index=False)
        bench_raw, bench_pred = bci_reference_benchmarks(
            csv_path, response_col, predictor_cols, fits[fits.method.eq("DA-CBR")], cfg["seed"],
            n_splits, real_test_frac, feature_transform=ftrans, dataset=name)
        combined = pd.concat([fits, bench_raw], ignore_index=True, sort=False)
        combined_pred = pd.concat([preds, bench_pred], ignore_index=True, sort=False)
        extremes = split_test_extremes(csv_path, response_col, cfg["seed"], n_splits, real_test_frac)
        combined = combined.merge(extremes, on="split", how="left")
        combined.to_csv(outdir / f"real_{name}_raw.csv", index=False)
        combined_pred.to_csv(outdir / f"real_{name}_predictions.csv", index=False)
        summary_r = _summarize_records(combined, ["method"], "n_splits", robust=True)
        summary_r.to_csv(outdir / f"real_{name}_summary.csv", index=False)
        failures = real_split_failure_diagnostics(combined).merge(extremes, on="split", how="left")
        failures.to_csv(outdir / f"real_{name}_split_failures.csv", index=False)
        for r in failures[failures.method.eq("DA-CBR") & failures.any_flag].itertuples():
            log(f"      DA-CBR flagged split {r.split}: NLL={r.nb_nll:.3f}, n_active={r.n_active}, "
                f"phi={r.phi_hat:.4g}, test max {r.test_y_max:.0f} vs train max {r.train_y_max:.0f}")
        cal_summary, cal_curve, cal_meta = calibration_tail_analysis(combined_pred, tail_quantile=0.90, n_bins=6)
        cal_summary.to_csv(outdir / f"real_{name}_calibration_tail_summary.csv", index=False)
        cal_curve.to_csv(outdir / f"real_{name}_calibration_curve.csv", index=False)
        (outdir / f"real_{name}_calibration_tail_analysis.json").write_text(json.dumps(cal_meta, indent=2))
        tuned_init = init_fits[init_fits["method"].isin([m[2] for m in DEFAULT_METHODS])]
        sens_table, sens_report = adaptive_grid_sensitivity(
            tuned_init, lambda1_log10_range=l1r, lambda2_log10_range=l2r, alpha_grid=base_alpha)
        sens_table.to_csv(outdir / f"real_{name}_initial_grid_endpoint_pressure.csv", index=False)
        tuned = combined[combined["method"].isin([m[2] for m in DEFAULT_METHODS])]
        plot_real_data_comparison(summary_r, outdir / f"fig9_real_{name}_comparison.png", display,
                                  calibration=cal_summary, scheme_label="random")
        plot_real_observed_predicted(combined_pred, outdir / f"fig10_{name}_observed_vs_predicted.png", display)
        plot_real_split_diagnostics(combined, outdir / f"fig11_{name}_split_diagnostics.png", display)
        plot_real_tuning_endpoints(tuned, outdir / f"fig12_{name}_tuning_endpoints.png", display)
        plot_real_active_set_stability(combined, outdir / f"fig13_{name}_active_set_stability.png", display)
        plot_real_paired_differences(combined, outdir / f"fig14_{name}_paired_differences.png", display)
        plot_real_feature_recurrence(tuned, outdir / f"fig15_{name}_feature_recurrence.png", dataset_label=display)
        plot_adaptive_grid_sensitivity(sens_table, outdir / f"fig16_{name}_adaptive_grid_sensitivity.png", display)
        plot_calibration_tail_analysis(cal_summary, cal_curve, outdir / f"fig17_{name}_calibration_tail_error.png", display)
        tests = paired_tests_real(combined)
        tests.to_csv(outdir / f"real_{name}_paired_tests.csv", index=False)
        show = summary_r[["method", "nb_nll_median", "nb_nll_mean", "mae_mean", "n_active_median"]].round(4)
        log("      " + show.sort_values("nb_nll_median").to_string(index=False).replace("\n", "\n      "))
        for r in tests[tests.metric.isin(["nb_nll", "mae"])].itertuples():
            log(f"        {r.metric:>6} DA-CBR vs {r.method:<27} diff {r.mean_difference:+.4f} "
                f"[{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]  p={r.p_raw:.3g}  p_holm={r.p_holm:.3g}")
        out[name] = {"raw": combined, "predictions": combined_pred, "initial_raw": init_fits}
    return out


def main(config: Optional[dict] = None):
    cfg = dict(CONFIG if config is None else config)
    t_start = time.time()
    outdir = Path(cfg["output"]).expanduser()
    if not outdir.is_absolute():
        outdir = (_SCRIPT_DIR / outdir).resolve()
    cfg["output"] = str(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg["seed"])
    log_lines = []

    def log(msg=""):
        print(msg, flush=True)
        log_lines.append(msg)
        try:
            (outdir / "run_log.txt").write_text("\n".join(log_lines))
        except OSError:
            pass

    log("=" * 72)
    log(f"DACBR33 pipeline  ({'FULL' if cfg['full'] else 'SMOKE TEST'})  output: {outdir}")
    log("=" * 72)
    versions = _package_versions()
    (outdir / "package_versions.json").write_text(json.dumps(versions, indent=2))
    log("\n[0/5] Computing environment: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    log(f"      parallel workers: {effective_n_jobs(cfg['jobs'])}")

    hs = cfg.get("high_signal")
    log("\n[1/5] Self-checks")
    checks = run_self_checks(seed=cfg["seed"], max_signal_scale=float(hs.get("scale", 1.0)) if hs else 1.0)
    for name, passed in checks.items():
        log(f"      [{'PASS' if passed else 'FAIL'}] {name}")
    (outdir / "self_checks.json").write_text(json.dumps(checks, indent=2))
    _diagnostics_stage(cfg, outdir, log)

    if cfg["full"]:
        sim_kwargs = dict(n=150, p=300, rho=0.5, phi=0.8,
                          generators=["poisson", "nb2", "zero_inflated_nb2",
                                      "contaminated_nb2", "covariate_dependent_dispersion"],
                          cv=5, lambda1_n=8, lambda2_n=4, rho_arms=(0.5, 0.9), phi_arms=(0.2, 0.8, 2.0))
    else:
        sim_kwargs = dict(n=80, p=160, rho=0.5, phi=0.8, generators=["poisson", "nb2"],
                          cv=3, lambda1_n=5, lambda2_n=3, rho_arms=(0.5,), phi_arms=(0.8,))
    sim_kwargs.update(seed=cfg["seed"], high_signal=hs)
    sim_kwargs.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.get("_sim_override", {}).items()})
    design = build_simulation_tasks(sim_kwargs["rho"], sim_kwargs["phi"], sim_kwargs["generators"],
                                    sim_kwargs["n_reps"], sim_kwargs["extra_reps"],
                                    sim_kwargs["rho_arms"], sim_kwargs["phi_arms"], hs)
    run_config = {
        "pipeline": "DACBR33", "config": cfg, "sim_kwargs": sim_kwargs,
        "simulation_design": {"generator_replication_tasks": len(design),
                              "base_tasks": int(sum(t[5] == 1.0 for t in design)),
                              "high_signal_tasks": int(sum(t[5] != 1.0 for t in design)),
                              "train_val_test": "60/20/20 of n; validation third unused"},
        "lambda1_grid": np.logspace(0.3, -2.5, sim_kwargs["lambda1_n"]).tolist(),
        "lambda2_grid": np.logspace(-4.0, 2.0, sim_kwargs["lambda2_n"]).tolist(),
        "alpha_grid": list(sim_kwargs["alpha_grid"]),
        "concave_lambda2_grid": CONCAVE_LAMBDA2_GRID.tolist(),
        "methods": [m[2] for m in DEFAULT_METHODS],
        "ablation_methods": [m[2] for m in ABLATION_METHODS],
        "initialization": ("every DA-CBR fit (each CV candidate and the final fit) starts from the NB2 ridge "
                           "pivot (lambda2=1): intercept, coefficients and dispersion; no warm starts along "
                           "the lambda1 path; no restarts"),
        "certificate": ("full: Hessian in (intercept, beta_A, log phi) with inactive coefficients at zero, "
                        "strict inactive KKT, stationarity, interior phi (cert_* columns); the older "
                        "intercept-frozen diagnostic is kept as schur_* (conditional)"),
        "common_phi_definition": ("profile-likelihood dispersion of the intercept-only NB2 model fitted to the "
                                  "outer training split; used for every method in that split"),
        "real_protocol": cfg.get("real_protocol"),
        "real_inference": "Nadeau-Bengio corrected resampled t (approximate) with 95% CI, Holm within dataset",
        "simulation_inference": ("setting-level paired mean differences with 95% t intervals; design-weighted "
                                 "average of setting means with stratified SE; Wilcoxon p within settings, Holm"),
        "seed": cfg["seed"], "script_path": str(Path(__file__).resolve()) if "__file__" in globals() else None,
    }
    (outdir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    est_tasks = len(design)
    log(f"\n      simulation design: {est_tasks} generator-replication tasks "
        f"({run_config['simulation_design']['base_tasks']} base, "
        f"{run_config['simulation_design']['high_signal_tasks']} high-signal)")

    raw, summary, sim_prov = run_or_reuse_simulation(cfg, sim_kwargs, outdir, log)
    ablation = run_ablation(cfg, sim_kwargs, outdir, log) if cfg.get("run_ablation", True) else None
    status = {"status": "simulation_complete", "pipeline": "DACBR33", "simulation": sim_prov}
    (outdir / "execution_status.json").write_text(json.dumps(status, indent=2, default=str))
    write_paper_outputs(outdir, sim=raw, ablation=ablation, log=log)

    real = None
    if cfg.get("run_real_data", True):
        _prewarm_numba()
        real = _real_stage(cfg, outdir, log, sim_kwargs["alpha_grid"])
        r0 = next(iter(real.values()))
        write_paper_outputs(outdir, sim=raw, real_raw=r0["raw"], real_pred=r0["predictions"],
                            real_initial=r0["initial_raw"], ablation=ablation, log=log)
        status["status"] = "complete"
    total = time.time() - t_start
    status["elapsed_seconds"] = float(total)
    (outdir / "execution_status.json").write_text(json.dumps(status, indent=2, default=str))
    log(f"\n[5/5] Done in {total / 60:.1f} min. Paper figures and tables: {outdir / 'paper'}")
    return {"self_checks": checks, "simulation": raw, "ablation": ablation, "real_data": real,
            "output": str(outdir)}


def progress(output=None):
    """Print how far a (possibly running or interrupted) run has got, without fitting."""
    outdir = Path(output or CONFIG["output"]).expanduser()
    if not outdir.exists():
        print(f"no output folder yet: {outdir}"); return
    sim_cp = outdir / "sim_checkpoints"
    if sim_cp.exists():
        for pj in sorted(sim_cp.glob("simulation_*_progress.json")):
            info = json.loads(pj.read_text())
            print(f"simulation stage {pj.name.split('_')[1]}: {info['completed_generator_tasks']} of "
                  f"{info['total_generator_tasks']} tasks done ({info['method_count']} method(s) per task)")
    if (outdir / "simulation_raw.csv").exists():
        print("simulation_raw.csv present (simulation stage finished at least once)")
    real_cp = outdir / "real_checkpoints"
    if real_cp.exists():
        for d in sorted(p for p in real_cp.iterdir() if p.is_dir()):
            print(f"BCI stage {d.name}: {len(list(d.glob('*.pkl')))} split-by-method fits saved")
    st = outdir / "execution_status.json"
    if st.exists():
        print("status:", json.loads(st.read_text()).get("status"))


def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _in_notebook():
        # Pasted into a Jupyter cell: definitions are loaded; start the run from
        # the next cell with  out = main()  (or  main(smoke_config())  to test).
        print("DACBR33 loaded. Output folder:", CONFIG["output"])
        print("BCI file found:", Path(CONFIG["datasets"][0]["data_path"]).exists(),
              "->", CONFIG["datasets"][0]["data_path"])
        print("Next cell:  out = main()      |  test first:  main(smoke_config())  |  progress():  progress()")
    else:
        main()
