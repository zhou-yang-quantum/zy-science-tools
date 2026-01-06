
from __future__ import annotations
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

__all__ = ["fit_scaling_collapse_general", "plot_raw_curves"]

def _ensure_generic(
    data: pd.DataFrame,
    x_col: str,
    L_col: str,
    y_col: str,
    round_L: bool = True,
    extra_cols: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Return a clean DataFrame with standardized lower-case columns 'x','L','y'.
    - Selects/renames the user-provided columns (must exist in input).
    - Casts to numeric, drops NaNs/Infs.
    - Optionally rounds 'L' to nearest integer.
    """
    missing = [c for c in (x_col, L_col, y_col) if c not in data.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    cols = [x_col, L_col, y_col]
    rename_map = {x_col: "x", L_col: "L", y_col: "y"}
    if extra_cols:
        for new_name, orig in extra_cols.items():
            if orig not in data.columns:
                raise KeyError(f"Missing required column '{orig}' for '{new_name}'")
            cols.append(orig)
            rename_map[orig] = new_name

    s = data[cols].copy()
    s = s.rename(columns=rename_map)
    s["x"] = pd.to_numeric(s["x"], errors="coerce")
    s["L"] = pd.to_numeric(s["L"], errors="coerce")
    s["y"] = pd.to_numeric(s["y"], errors="coerce")
    if extra_cols:
        for new_name in extra_cols.keys():
            s[new_name] = pd.to_numeric(s[new_name], errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna(subset=["x","L","y"])

    if round_L:
        s["L"] = s["L"].round().astype(int)

    if s.empty:
        raise ValueError("No usable rows after cleaning.")

    return s


# -------------------------
# Core collapse utilities
# -------------------------

def _build_curves(
    s: pd.DataFrame,
    x_c: float,
    nu: float,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    For each L, return arrays (x_L, y_L) where:
      x_L = (x - x_c) * L**(1/nu)
      y_L = y
    Sorted by x for stable interpolation.
    """
    curves = {}
    for L, g in s.groupby("L"):
        x_raw = g["x"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        x = (x_raw - x_c) * (float(L) ** (1.0/nu))
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if x.size >= 2:  # need at least 2 for interpolation
            order = np.argsort(x)
            curves[L] = (x[order], y[order])
    return curves


def _collapse_score(
    s: pd.DataFrame,
    x_c: float,
    nu: float,
) -> float:
    """
    Appendix A-style dispersion:
      1) rescale each size-curve
      2) union of all x's (unique)
      3) at each x, interpolate y_d(x) for all d where x lies in [xmin_d,xmax_d]
      4) add pooled variance over available curves
    Lower is better.
    """
    # Parameter constraints
    if not (nu > 0):
        return np.inf

    curves = _build_curves(s, x_c, nu)
    if len(curves) < 2:
        return np.inf

    xs_union = np.unique(np.concatenate([x for (x, _) in curves.values() if x.size >= 2]))
    total_ss = 0.0
    total_df = 0   # sum over (n_curves_at_x - 1)

    for x0 in xs_union:
        vals = []
        for (x_d, y_d) in curves.values():
            if x0 >= x_d[0] and x0 <= x_d[-1]:
                y = np.interp(x0, x_d, y_d)
                if np.isfinite(y):
                    vals.append(y)
        if len(vals) >= 2:
            vals = np.asarray(vals, dtype=float)
            m = vals.mean()
            total_ss += np.sum((vals - m)**2)
            total_df += (len(vals) - 1)

    if total_df == 0:
        return np.inf
    return total_ss / total_df  # pooled variance


def _random_in_bounds(rng, low, high):
    return low + (high - low) * rng.random()


# -------------------------
# Public API
# -------------------------

def fit_scaling_collapse_general(
    data: pd.DataFrame,
    *,
    x_col: str,
    L_col: str,
    y_col: str,
    round_L: bool = True,

    # Plotting toggle
    make_plot: bool = True,

    # Bounds (x_c near 0.1 by default; tune as needed)
    x_c_bounds: Tuple[float, float] = (0.01, 0.20),
    nu_bounds: Tuple[float, float] = (0.1, 10.0),
    # Search hyperparams
    n_starts: int = 64,
    n_iters_local: int = 200,
    seed: Optional[int] = 0,

    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
) -> Tuple[Dict[str, float], pd.DataFrame, Tuple[object, object]]:
    """
    General scaling collapse for y(x,L) with the ansatz:
        y ≈ f( (x - x_c) L^{1/nu} )

    Minimizes Appendix-A style dispersion (pooled variance of curves) to estimate
    parameters. Returns (params, collapsed_table, (fig, ax)). If make_plot=False, (fig, ax) = (None, None).

    Args:
      data: DataFrame with the columns for x, L, y.
      x_col, L_col, y_col: Column names to use (required).
      round_L: Round L to nearest integer (recommended for code distance).
      *_bounds: Parameter bounds.
      n_starts: Random restarts for coarse search.
      n_iters_local: Local refinement iterations.
      seed: RNG seed for reproducibility.

    Returns:
      params: dict with keys 'x_c','nu','score'.
      collapsed: DataFrame with columns ['L','x_raw','x_scaled','y'] where x_scaled=(x-x_c)L^{1/nu}
      (fig, ax): matplotlib Figure/Axes with the collapse plot (points only, turbo colormap).
    """
    s = _ensure_generic(data, x_col=x_col, L_col=L_col, y_col=y_col, round_L=round_L)

    rng = np.random.default_rng(seed)

    # --- Coarse random search ---
    best = None
    for _ in range(n_starts):
        x_c0 = _random_in_bounds(rng, *x_c_bounds)
        nu0  = _random_in_bounds(rng, *nu_bounds)
        score0 = _collapse_score(s, x_c0, nu0)
        if best is None or score0 < best["score"]:
            best = {"x_c": x_c0, "nu": nu0, "score": score0}

    if best is None:
        raise ValueError("Failed to generate any starting points for collapse search.")

    # --- Simple local refinement (pattern search / shrink steps) ---
    steps = {
        "x_c":  0.25 * (x_c_bounds[1] - x_c_bounds[0]),
        "nu":   0.25 * (nu_bounds[1]  - nu_bounds[0]),
    }
    names = ["x_c","nu"]
    for _ in range(n_iters_local):
        improved = False
        for name in names:
            for direction in (+1, -1):
                trial = best.copy()
                step = steps[name] * direction
                lo, hi = (x_c_bounds if name=="x_c" else nu_bounds)
                trial[name] = np.clip(trial[name] + step, lo, hi)
                score = _collapse_score(s, trial["x_c"], trial["nu"])
                if score + 1e-14 < best["score"]:
                    trial["score"] = score
                    best = trial
                    improved = True
        # Shrink steps if no improvement this sweep
        if not improved:
            for k in steps:
                steps[k] *= 0.6
            # terminate when steps are tiny
            if max(steps.values()) < 1e-8:
                break

    # Final collapsed coordinates for plotting
    x_scaled = (s["x"] - best["x_c"]) * (s["L"].astype(float) ** (1.0 / best["nu"]))

    collapsed = pd.DataFrame({
        "L": s["L"].values,
        "x_raw": s["x"].values,
        "x_scaled": x_scaled.to_numpy(dtype=float),
        "y": s["y"].values,
    }).dropna()

    # --- Plot: points only, turbo colormap ---
    if make_plot:
        if xlabel is None:
            xlabel = r"$(x-x_c)\,L^{1/\nu}$"
        if ylabel is None:
            ylabel = y_col
        if title is None:
            title = f"Scaling collapse of {y_col}, x={x_col}"
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        L_vals = sorted(int(v) for v in collapsed["L"].unique())
        cmap = plt.get_cmap("turbo", len(L_vals))
        for i, L in enumerate(L_vals):
            g = collapsed[collapsed["L"] == L].sort_values("x_scaled")
            ax.scatter(
                g["x_scaled"].to_numpy(), g["y"].to_numpy(),
                s=18,
                color=cmap(i),
                label=f"L={L}",
                edgecolors="none"
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        if not collapsed.empty:
            ax.set_xlim(float(collapsed["x_scaled"].min()), float(collapsed["x_scaled"].max()))
            ax.set_ylim(float(collapsed["y"].min()), float(collapsed["y"].max()))
            ax.margins(0)
        ax.legend(title="L", ncols=2, fontsize="small")
        fig.tight_layout()
    else:
        fig, ax = (None, None)

    return {"x_c": float(best["x_c"]),
            "nu": float(best["nu"]),
            "score": float(best["score"])}, collapsed, (fig, ax)


def bootstrap_confints(
    data: pd.DataFrame,
    *,
    x_col: str,
    L_col: str,
    y_col: str,
    round_L: bool = True,
    n_boot: int = 200,
    seed: Optional[int] = 0,
    # Fit hyperparams (kept modest to make bootstrapping tractable)
    x_c_bounds: Tuple[float, float] = (0.01, 0.20),
    nu_bounds: Tuple[float, float] = (0.1, 10.0),
    n_starts: int = 16,
    n_iters_local: int = 80,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float, float]]]:
    """
    Curve-wise bootstrap:
      - Sample the unique 'L' values with replacement.
      - For each sampled curve, sample its rows with replacement.
      - Refit to get a bootstrap draw of parameters.
    Returns:
      (samples_df, summary)
        samples_df: one row per bootstrap draw with columns x_c, nu
        summary: {param: (median, ci95_lo, ci95_hi)}
    """
    s = _ensure_generic(data, x_col=x_col, L_col=L_col, y_col=y_col, round_L=round_L)
    rng = np.random.default_rng(seed)

    unique_L = sorted(s["L"].unique())
    samples = []

    for _ in range(n_boot):
        L_sample = rng.choice(unique_L, size=len(unique_L), replace=True)
        parts = []
        for L in L_sample:
            g = s[s["L"] == L]
            idx = rng.integers(0, len(g), size=len(g))
            parts.append(g.iloc[idx])
        sb = pd.concat(parts, ignore_index=True)

        params, _, _ = fit_scaling_collapse_general(
            sb,
            x_col="x", L_col="L", y_col="y", round_L=False,
            x_c_bounds=x_c_bounds, nu_bounds=nu_bounds,
            n_starts=n_starts, n_iters_local=n_iters_local,
            seed=int(rng.integers(0, 2**31 - 1)),
            make_plot=False
        )
        samples.append(params)

    samp_df = pd.DataFrame(samples)

    summary: Dict[str, Tuple[float, float, float]] = {}
    for k in ["x_c","nu"]:
        med = float(samp_df[k].median())
        lo  = float(samp_df[k].quantile(0.025))
        hi  = float(samp_df[k].quantile(0.975))
        summary[k] = (med, lo, hi)

    return summary


def plot_raw_curves(
    data: pd.DataFrame,
    *,
    x_col: str,
    L_col: str,
    y_col: str,
    round_L: bool = True,
    ste_col: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot y vs x for each L without performing a scaling collapse, using the same
    turbo color scheme as fit_scaling_collapse_general for visual comparison.
    If ste_col is provided, error bars with that standard error are drawn.
    """
    extras = {"ste": ste_col} if ste_col is not None else None
    s = _ensure_generic(
        data,
        x_col=x_col,
        L_col=L_col,
        y_col=y_col,
        round_L=round_L,
        extra_cols=extras,
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    L_vals = sorted(int(v) for v in s["L"].unique())
    cmap = plt.get_cmap("turbo", max(len(L_vals), 1))
    has_errors = ste_col is not None and "ste" in s

    for i, L in enumerate(L_vals):
        g = s[s["L"] == L].sort_values("x")
        ax.scatter(
            g["x"].to_numpy(),
            g["y"].to_numpy(),
            s=18,
            color=cmap(i),
            label=f"L={L}",
            edgecolors="none",
        )
        if has_errors:
            yerr = g["ste"].to_numpy()
            mask = np.isfinite(yerr)
            if np.any(mask):
                ax.errorbar(
                    g["x"].to_numpy()[mask],
                    g["y"].to_numpy()[mask],
                    yerr=yerr[mask],
                    fmt="none",
                    ecolor=cmap(i),
                    elinewidth=1.0,
                    capsize=2.0,
                    alpha=0.8,
                )

    if xlabel is None:
        xlabel = x_col
    if ylabel is None:
        ylabel = y_col
    if title is None:
        title = f"{y_col} vs {x_col}"

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(title="L", ncols=2, fontsize="small")
    fig.tight_layout()
    return fig, ax
