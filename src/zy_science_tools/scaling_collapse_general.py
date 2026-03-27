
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
    subtract_yc: bool = False,
    BKT_scaling: bool = False,
    a: Optional[float] = None,
    BKT_scaling_v2: bool = False,
    b: Optional[float] = None,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    For each L, return arrays (x_L, y_L) where:
      x_L = (x - x_c) * L**(1/nu)
      y_L = y
      If subtract_yc=True, y_L = y - y(0) with y(0) interpolated on x_L.
      If BKT_scaling=True, x_L = (x - x_c) * (log(L/a))**2.
      If BKT_scaling_v2=True, x_L = exp(-1/sqrt(|x-x_c|)) * L**(1/b).
    Sorted by x for stable interpolation.
    """
    curves = {}
    for L, g in s.groupby("L"):
        x_raw = g["x"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        if BKT_scaling_v2:
            keep = x_raw < x_c
            x_raw = x_raw[keep]
            y = y[keep]
            delta = np.abs(x_raw - x_c)
            factor = np.where(delta > 0.0, np.exp(-1.0 / np.sqrt(delta)), 0.0)
            x = factor * (float(L) ** (1.0 / b))
        elif BKT_scaling:
            x = (x_raw - x_c) * (np.log(float(L) / float(a)) ** 2)
        else:
            x = (x_raw - x_c) * (float(L) ** (1.0/nu))
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if x.size >= 2:  # need at least 2 for interpolation
            order = np.argsort(x)
            x_sorted = x[order]
            y_sorted = y[order]
            if subtract_yc:
                if not (0.0 >= x_sorted[0] and 0.0 <= x_sorted[-1]):
                    continue
                y0 = float(np.interp(0.0, x_sorted, y_sorted))
                y_sorted = y_sorted - y0
            curves[L] = (x_sorted, y_sorted)
    return curves


def _collapse_score(
    s: pd.DataFrame,
    x_c: float,
    nu: float,
    subtract_yc: bool = False,
    BKT_scaling: bool = False,
    a: Optional[float] = None,
    BKT_scaling_v2: bool = False,
    b: Optional[float] = None,
) -> float:
    """
    Appendix A-style dispersion:
      1) rescale each size-curve
      2) union of all x's (unique)
      3) at each x, interpolate y_d(x) for all d where x lies in [xmin_d,xmax_d]
      4) add pooled variance over available curves
    If subtract_yc=True, uses f(x)=y(x)-y(0) per curve (y(0) via interpolation).
    Lower is better.
    """
    # Parameter constraints
    if BKT_scaling and BKT_scaling_v2:
        return np.inf
    if BKT_scaling_v2:
        if not (b is not None and b > 0):
            return np.inf
    elif BKT_scaling:
        if not (a is not None and a > 0):
            return np.inf
    elif not (nu > 0):
        return np.inf

    curves = _build_curves(
        s,
        x_c,
        nu,
        subtract_yc=subtract_yc,
        BKT_scaling=BKT_scaling,
        a=a,
        BKT_scaling_v2=BKT_scaling_v2,
        b=b,
    )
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


def _resolve_ste_column(data: pd.DataFrame, ste_col: Optional[str]) -> Optional[str]:
    """
    Resolve which column to use as standard error.
    If ste_col is None, auto-detect using the keyword 'ste' (case-insensitive).
    """
    if ste_col is not None:
        if ste_col not in data.columns:
            raise KeyError(f"Missing required column '{ste_col}' for 'ste'.")
        return ste_col

    cols = list(data.columns)
    if "ste" in cols:
        return "ste"
    for c in cols:
        if "ste" in c.lower():
            return c
    return None


def _build_curves_with_errors(
    s: pd.DataFrame,
    x_c: float,
    nu: float,
    *,
    ste_key: str,
    subtract_yc: bool = False,
    BKT_scaling: bool = False,
    a: Optional[float] = None,
    BKT_scaling_v2: bool = False,
    b: Optional[float] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build scaled curves with errors: (x_scaled, y_scaled, dy).
    """
    curves = {}
    for L, g in s.groupby("L"):
        x_raw = g["x"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        dy = g[ste_key].to_numpy(dtype=float)
        if BKT_scaling_v2:
            keep = x_raw < x_c
            x_raw = x_raw[keep]
            y = y[keep]
            dy = dy[keep]
            delta = np.abs(x_raw - x_c)
            factor = np.where(delta > 0.0, np.exp(-1.0 / np.sqrt(delta)), 0.0)
            x = factor * (float(L) ** (1.0 / b))
        elif BKT_scaling:
            x = (x_raw - x_c) * (np.log(float(L) / float(a)) ** 2)
        else:
            x = (x_raw - x_c) * (float(L) ** (1.0 / nu))

        mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(dy)
            & (dy > 0.0)
        )
        x, y, dy = x[mask], y[mask], dy[mask]
        if x.size >= 2:
            order = np.argsort(x)
            x_sorted = x[order]
            y_sorted = y[order]
            dy_sorted = dy[order]
            if subtract_yc:
                if not (0.0 >= x_sorted[0] and 0.0 <= x_sorted[-1]):
                    continue
                y0 = float(np.interp(0.0, x_sorted, y_sorted))
                y_sorted = y_sorted - y0
            curves[L] = (x_sorted, y_sorted, dy_sorted)
    return curves


def _collapse_quality(
    s: pd.DataFrame,
    x_c: float,
    nu: float,
    *,
    ste_key: str,
    subtract_yc: bool = False,
    BKT_scaling: bool = False,
    a: Optional[float] = None,
    BKT_scaling_v2: bool = False,
    b: Optional[float] = None,
) -> float:
    """
    pyfssa quality (first equation):
      S = (1/N) * sum_ij (y_ij - Y_ij)^2 / (dy_ij^2 + dY_ij^2)
    dY_ij is computed from the covariance of the local weighted linear fit.
    """
    curves = _build_curves_with_errors(
        s,
        x_c,
        nu,
        ste_key=ste_key,
        subtract_yc=subtract_yc,
        BKT_scaling=BKT_scaling,
        a=a,
        BKT_scaling_v2=BKT_scaling_v2,
        b=b,
    )
    if len(curves) < 2:
        return np.nan

    total = 0.0
    n_terms = 0

    for L_i, (x_i, y_i, dy_i) in curves.items():
        for j in range(x_i.size):
            x0 = float(x_i[j])
            y0 = float(y_i[j])
            dy0 = float(dy_i[j])
            if not (np.isfinite(dy0) and dy0 > 0.0 and np.isfinite(y0)):
                continue

            xs = []
            ys = []
            dys = []
            for L_k, (x_k, y_k, dy_k) in curves.items():
                if L_k == L_i:
                    continue
                n_k = x_k.size
                if n_k < 2 or x0 < x_k[0] or x0 > x_k[-1]:
                    continue
                idx = int(np.searchsorted(x_k, x0, side="left"))
                if idx <= 0:
                    j0, j1 = 0, 1
                elif idx >= n_k:
                    j0, j1 = n_k - 2, n_k - 1
                elif x_k[idx] == x0 and idx + 1 < n_k:
                    j0, j1 = idx, idx + 1
                else:
                    j0, j1 = idx - 1, idx
                xs.extend([float(x_k[j0]), float(x_k[j1])])
                ys.extend([float(y_k[j0]), float(y_k[j1])])
                dys.extend([float(dy_k[j0]), float(dy_k[j1])])

            if len(xs) < 2:
                continue

            xs_arr = np.asarray(xs, dtype=float)
            ys_arr = np.asarray(ys, dtype=float)
            dys_arr = np.asarray(dys, dtype=float)
            mask = np.isfinite(xs_arr) & np.isfinite(ys_arr) & np.isfinite(dys_arr) & (dys_arr > 0.0)
            xs_arr = xs_arr[mask]
            ys_arr = ys_arr[mask]
            dys_arr = dys_arr[mask]
            if xs_arr.size < 2:
                continue

            w = 1.0 / (dys_arr ** 2)
            K = np.sum(w)
            Kx = np.sum(w * xs_arr)
            Ky = np.sum(w * ys_arr)
            Kxx = np.sum(w * xs_arr * xs_arr)
            Kxy = np.sum(w * xs_arr * ys_arr)
            Delta = K * Kxx - Kx * Kx
            if not (np.isfinite(Delta) and Delta > 0.0):
                continue

            m_hat = (K * Kxy - Kx * Ky) / Delta
            b_hat = (Kxx * Ky - Kx * Kxy) / Delta
            Y0 = m_hat * x0 + b_hat
            if not np.isfinite(Y0):
                continue

            # Covariance of weighted linear-fit parameters:
            # var(m)=K/Delta, var(b)=Kxx/Delta, cov(b,m)=-Kx/Delta
            var_m = K / Delta
            var_b = Kxx / Delta
            cov_bm = -Kx / Delta
            dY2 = (x0 * x0) * var_m + 2.0 * x0 * cov_bm + var_b
            if dY2 < 0.0:
                dY2 = 0.0
            denom = (dy0 ** 2) + dY2
            if not (np.isfinite(denom) and denom > 0.0):
                continue

            total += ((y0 - Y0) ** 2) / denom
            n_terms += 1

    if n_terms == 0:
        return np.nan
    return total / n_terms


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
    subtract_yc: bool = False,
    ste_col: Optional[str] = None,
    BKT_scaling: bool = False,
    BKT_scaling_v2: bool = False,

    # Plotting toggle
    make_plot: bool = True,

    # Bounds (x_c near 0.1 by default; tune as needed)
    x_c_bounds: Tuple[float, float] = (0.01, 0.20),
    nu_bounds: Tuple[float, float] = (0.1, 10.0),
    a_bounds: Tuple[float, float] = (0.01, 100.0),
    b_bounds: Tuple[float, float] = (0.1, 10.0),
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
    If BKT_scaling=True:
        y ≈ f( (x - x_c) (log(L/a))^2 )
    If BKT_scaling_v2=True:
        y ≈ f( exp(-1/sqrt(|x-x_c|)) L^{1/b} ), using only data with x < x_c.

    Minimizes Appendix-A style dispersion (pooled variance of curves) to estimate
    parameters. Returns (params, collapsed_table, (fig, ax)). If make_plot=False, (fig, ax) = (None, None).

    Args:
      data: DataFrame with the columns for x, L, y.
      x_col, L_col, y_col: Column names to use (required).
      round_L: Round L to nearest integer (recommended for code distance).
      subtract_yc: If True, score/plot f(x_scaled)=y(x_scaled)-y(0) per L.
      ste_col: Optional standard-error column for computing pyfssa-style quality.
        If None, auto-detects a column whose name contains 'ste' (case-insensitive).
      *_bounds: Parameter bounds.
      n_starts: Random restarts for coarse search.
      n_iters_local: Local refinement iterations.
      seed: RNG seed for reproducibility.

    Returns:
      params: dict with keys ('x_c','nu','score'), ('x_c','a','score') for BKT scaling,
        or ('x_c','b','score') for BKT_scaling_v2.
      collapsed: DataFrame with columns ['L','x_raw','x_scaled','y'] where
        x_scaled=(x-x_c)L^{1/nu}, x_scaled=(x-x_c)(log(L/a))^2 for BKT scaling,
        or x_scaled=exp(-1/sqrt(|x-x_c|))L^{1/b} for BKT_scaling_v2.
        If subtract_yc=True, 'y' is f(x_scaled)=y(x_scaled)-y(0) per L, and 'y_raw' is included.
      (fig, ax): matplotlib Figure/Axes with the collapse plot (points only, viridis colormap).
    """
    if BKT_scaling and BKT_scaling_v2:
        raise ValueError("BKT_scaling and BKT_scaling_v2 cannot both be True.")
    ste_source_col = _resolve_ste_column(data, ste_col)
    extras = {"ste": ste_source_col} if ste_source_col is not None else None
    s = _ensure_generic(
        data,
        x_col=x_col,
        L_col=L_col,
        y_col=y_col,
        round_L=round_L,
        extra_cols=extras,
    )

    rng = np.random.default_rng(seed)

    # --- Coarse random search ---
    best = None
    for _ in range(n_starts):
        x_c0 = _random_in_bounds(rng, *x_c_bounds)
        if BKT_scaling_v2:
            b0 = _random_in_bounds(rng, *b_bounds)
            score0 = _collapse_score(
                s, x_c0, nu=1.0, subtract_yc=subtract_yc, BKT_scaling_v2=True, b=b0
            )
            if best is None or score0 < best["score"]:
                best = {"x_c": x_c0, "b": b0, "score": score0}
        elif BKT_scaling:
            a0 = _random_in_bounds(rng, *a_bounds)
            score0 = _collapse_score(
                s, x_c0, nu=1.0, subtract_yc=subtract_yc, BKT_scaling=True, a=a0
            )
            if best is None or score0 < best["score"]:
                best = {"x_c": x_c0, "a": a0, "score": score0}
        else:
            nu0  = _random_in_bounds(rng, *nu_bounds)
            score0 = _collapse_score(s, x_c0, nu0, subtract_yc=subtract_yc)
            if best is None or score0 < best["score"]:
                best = {"x_c": x_c0, "nu": nu0, "score": score0}

    if best is None:
        raise ValueError("Failed to generate any starting points for collapse search.")

    # --- Simple local refinement (pattern search / shrink steps) ---
    if BKT_scaling_v2:
        steps = {
            "x_c": 0.25 * (x_c_bounds[1] - x_c_bounds[0]),
            "b": 0.25 * (b_bounds[1] - b_bounds[0]),
        }
        names = ["x_c", "b"]
    elif BKT_scaling:
        steps = {
            "x_c": 0.25 * (x_c_bounds[1] - x_c_bounds[0]),
            "a": 0.25 * (a_bounds[1] - a_bounds[0]),
        }
        names = ["x_c", "a"]
    else:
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
                if name == "x_c":
                    lo, hi = x_c_bounds
                elif name == "b":
                    lo, hi = b_bounds
                elif name == "a":
                    lo, hi = a_bounds
                else:
                    lo, hi = nu_bounds
                trial[name] = np.clip(trial[name] + step, lo, hi)
                if BKT_scaling_v2:
                    score = _collapse_score(
                        s,
                        trial["x_c"],
                        nu=1.0,
                        subtract_yc=subtract_yc,
                        BKT_scaling_v2=True,
                        b=trial["b"],
                    )
                elif BKT_scaling:
                    score = _collapse_score(
                        s,
                        trial["x_c"],
                        nu=1.0,
                        subtract_yc=subtract_yc,
                        BKT_scaling=True,
                        a=trial["a"],
                    )
                else:
                    score = _collapse_score(s, trial["x_c"], trial["nu"], subtract_yc=subtract_yc)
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
    if BKT_scaling_v2:
        s = s[s["x"] < best["x_c"]]
        delta = np.abs(s["x"] - best["x_c"])
        factor = np.where(delta > 0.0, np.exp(-1.0 / np.sqrt(delta)), 0.0)
        x_scaled = factor * (s["L"].astype(float) ** (1.0 / best["b"]))
    elif BKT_scaling:
        x_scaled = (s["x"] - best["x_c"]) * (np.log(s["L"].astype(float) / best["a"]) ** 2)
    else:
        x_scaled = (s["x"] - best["x_c"]) * (s["L"].astype(float) ** (1.0 / best["nu"]))

    collapsed_data = {
        "L": s["L"].values,
        "x_raw": s["x"].values,
        "x_scaled": x_scaled.to_numpy(dtype=float),
        "y": s["y"].values,
    }
    if "ste" in s.columns:
        collapsed_data["ste"] = s["ste"].values
    collapsed = pd.DataFrame(collapsed_data).dropna(subset=["L", "x_raw", "x_scaled", "y"])

    if subtract_yc:
        curves = _build_curves(
            s,
            best["x_c"],
            best.get("nu", 1.0),
            subtract_yc=True,
            BKT_scaling=BKT_scaling,
            a=best.get("a"),
            BKT_scaling_v2=BKT_scaling_v2,
            b=best.get("b"),
        )
        collapsed["y_raw"] = collapsed["y"].values
        collapsed["curve"] = collapsed["L"].map(curves)
        collapsed = collapsed.dropna(subset=["curve"])
        def _interp_curve(row):
            x_d, y_d = row["curve"]
            if row["x_scaled"] < x_d[0] or row["x_scaled"] > x_d[-1]:
                return np.nan
            return float(np.interp(row["x_scaled"], x_d, y_d))
        collapsed["y"] = collapsed.apply(_interp_curve, axis=1)
        collapsed = collapsed.dropna(subset=["y"]).drop(columns=["curve"])

    # --- Plot: points only, viridis colormap ---
    if make_plot:
        if xlabel is None:
            if BKT_scaling:
                xlabel = r"$(x-x_c)\,(\log(L/a))^2$"
            elif BKT_scaling_v2:
                xlabel = r"$\exp(-1/\sqrt{|x-x_c|})\,L^{1/b}$"
            else:
                xlabel = r"$(x-x_c)\,L^{1/\nu}$"
        if ylabel is None:
            ylabel = f"{y_col}-{y_col}(x_c)" if subtract_yc else y_col
        if title is None:
            title = f"Scaling collapse of {y_col}, x={x_col}"
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        L_vals = sorted(int(v) for v in collapsed["L"].unique())
        cmap = plt.get_cmap("viridis", len(L_vals))
        has_errors = ste_col is not None and "ste" in collapsed.columns
        for i, L in enumerate(L_vals):
            g = collapsed[collapsed["L"] == L].sort_values("x_scaled")
            ax.scatter(
                g["x_scaled"].to_numpy(), g["y"].to_numpy(),
                s=18,
                color=cmap(i),
                label=f"L={L}",
                edgecolors="none"
            )
            if has_errors:
                yerr = g["ste"].to_numpy(dtype=float)
                mask = np.isfinite(yerr) & (yerr >= 0.0)
                if np.any(mask):
                    ax.errorbar(
                        g["x_scaled"].to_numpy()[mask],
                        g["y"].to_numpy()[mask],
                        yerr=yerr[mask],
                        fmt="none",
                        ecolor=cmap(i),
                        elinewidth=1.0,
                        capsize=2.0,
                        alpha=0.8,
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

    if BKT_scaling_v2:
        params = {"x_c": float(best["x_c"]), "b": float(best["b"]), "score": float(best["score"])}
    elif BKT_scaling:
        params = {"x_c": float(best["x_c"]), "a": float(best["a"]), "score": float(best["score"])}
    else:
        params = {"x_c": float(best["x_c"]), "nu": float(best["nu"]), "score": float(best["score"])}

    if "ste" in s.columns:
        quality = _collapse_quality(
            s,
            best["x_c"],
            best.get("nu", 1.0),
            ste_key="ste",
            subtract_yc=subtract_yc,
            BKT_scaling=BKT_scaling,
            a=best.get("a"),
            BKT_scaling_v2=BKT_scaling_v2,
            b=best.get("b"),
        )
        if np.isfinite(quality):
            params["quality"] = float(quality)
    return params, collapsed, (fig, ax)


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
    line: bool = False,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot y vs x for each L without performing a scaling collapse, using the same
    viridis color scheme as fit_scaling_collapse_general for visual comparison.
    If ste_col is provided, error bars with that standard error are drawn.
    If line is True, plot with lines instead of scatter points.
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
    cmap = plt.get_cmap("viridis", max(len(L_vals), 1))
    has_errors = ste_col is not None and "ste" in s

    for i, L in enumerate(L_vals):
        g = s[s["L"] == L].sort_values("x")
        if line:
            ax.plot(
                g["x"].to_numpy(),
                g["y"].to_numpy(),
                color=cmap(i),
                label=f"L={L}",
            )
        else:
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


def pairwise_fit(
    data: pd.DataFrame,
    *,
    x_col: str,
    L_col: str,
    y_col: str,
    round_L: bool = True,
    subtract_yc: bool = False,
    BKT_scaling: bool = False,
    BKT_scaling_v2: bool = False,
    make_plot: bool = True,
    x_c_bounds: Tuple[float, float] = (0.01, 0.20),
    nu_bounds: Tuple[float, float] = (0.1, 10.0),
    a_bounds: Tuple[float, float] = (0.01, 100.0),
    b_bounds: Tuple[float, float] = (0.1, 10.0),
    n_starts: int = 64,
    n_iters_local: int = 200,
    seed: Optional[int] = 0,
    inverse_L_geom_xaxis: bool = True,
    xlabel: Optional[str] = None,
    nu_ylabel: Optional[str] = None,
    xc_ylabel: Optional[str] = None,
    nu_title: Optional[str] = None,
    xc_title: Optional[str] = None,
    info: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]], Tuple[object, object], Tuple[object, object]]:
    """
    Pairwise scaling collapse across all (L1, L2) pairs.
    Returns (results_df, extrema, (fig_nu, ax_nu), (fig_xc, ax_xc)).
    results_df columns: L1, L2, L_geom, nu, x_c, score (or a, x_c, score for BKT scaling,
    or b, x_c, score for BKT_scaling_v2, which fits only data with x < x_c).
    Plots use 1/sqrt(L1*L2) on the x-axis by default; set inverse_L_geom_xaxis=False
    to plot against sqrt(L1*L2) instead.
    extrema: {"nu": (min, max), "x_c": (min, max)} or {"a": (min, max), "x_c": (min, max)}
    or {"b": (min, max), "x_c": (min, max)}.
    """
    if BKT_scaling and BKT_scaling_v2:
        raise ValueError("BKT_scaling and BKT_scaling_v2 cannot both be True.")
    s = _ensure_generic(data, x_col=x_col, L_col=L_col, y_col=y_col, round_L=round_L)
    unique_L = sorted(int(v) for v in s["L"].unique())

    rows = []
    for i, L1 in enumerate(unique_L):
        for L2 in unique_L[i + 1:]:
            pair = s[s["L"].isin([L1, L2])]
            params, _, _ = fit_scaling_collapse_general(
                pair,
                x_col="x",
                L_col="L",
                y_col="y",
                round_L=False,
                subtract_yc=subtract_yc,
                BKT_scaling=BKT_scaling,
                BKT_scaling_v2=BKT_scaling_v2,
                make_plot=False,
                x_c_bounds=x_c_bounds,
                nu_bounds=nu_bounds,
                a_bounds=a_bounds,
                b_bounds=b_bounds,
                n_starts=n_starts,
                n_iters_local=n_iters_local,
                seed=seed,
            )
            L_geom = float(np.sqrt(L1 * L2))
            row = {
                "L1": L1,
                "L2": L2,
                "L_geom": L_geom,
                "x_c": params["x_c"],
                "score": params["score"],
            }
            if BKT_scaling_v2:
                row["b"] = params["b"]
            elif BKT_scaling:
                row["a"] = params["a"]
            else:
                row["nu"] = params["nu"]
            rows.append(row)

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No pairwise fits were produced; check L values and data coverage.")

    if BKT_scaling_v2:
        extrema = {
            "b": (float(results["b"].min()), float(results["b"].max())),
            "x_c": (float(results["x_c"].min()), float(results["x_c"].max())),
        }
    elif BKT_scaling:
        extrema = {
            "a": (float(results["a"].min()), float(results["a"].max())),
            "x_c": (float(results["x_c"].min()), float(results["x_c"].max())),
        }
    else:
        extrema = {
            "nu": (float(results["nu"].min()), float(results["nu"].max())),
            "x_c": (float(results["x_c"].min()), float(results["x_c"].max())),
        }

    if make_plot:
        x_plot = 1.0 / results["L_geom"] if inverse_L_geom_xaxis else results["L_geom"]
        xaxis_label = r"$1/\sqrt{L_1 L_2}$" if inverse_L_geom_xaxis else r"$\sqrt{L_1 L_2}$"
        xaxis_title_label = "1/L" if inverse_L_geom_xaxis else r"$\sqrt{L_1 L_2}$"
        if xlabel is None:
            xlabel = xaxis_label
        if nu_ylabel is None:
            if BKT_scaling_v2:
                nu_ylabel = r"$b$"
            elif BKT_scaling:
                nu_ylabel = r"$a$"
            else:
                nu_ylabel = r"$\nu$"
        if xc_ylabel is None:
            xc_ylabel = r"$x_c$"
        if nu_title is None:
            if BKT_scaling_v2:
                nu_title = rf"Pairwise $b$ vs {xaxis_title_label}"
            elif BKT_scaling:
                nu_title = rf"Pairwise $a$ vs {xaxis_title_label}"
            else:
                nu_title = rf"Pairwise $\nu$ vs {xaxis_title_label}"
        if xc_title is None:
            xc_title = rf"Pairwise $x_c$ vs {xaxis_title_label}"
        if info:
            nu_title = f"{nu_title} ({info})"
            xc_title = f"{xc_title} ({info})"

        fig_nu, ax_nu = plt.subplots(figsize=(7.0, 4.5))
        if BKT_scaling_v2:
            y_nu = results["b"]
        elif BKT_scaling:
            y_nu = results["a"]
        else:
            y_nu = results["nu"]
        ax_nu.scatter(x_plot, y_nu, s=22, color="#1f77b4", edgecolors="none")
        ax_nu.set_xlabel(xlabel)
        ax_nu.set_ylabel(nu_ylabel)
        ax_nu.set_title(nu_title)
        ax_nu.set_xlim(left=0.0)
        ax_nu.grid(True, which="both", linestyle="--", alpha=0.4)
        fig_nu.tight_layout()

        fig_xc, ax_xc = plt.subplots(figsize=(7.0, 4.5))
        ax_xc.scatter(x_plot, results["x_c"], s=22, color="#d62728", edgecolors="none")
        ax_xc.set_xlabel(xlabel)
        ax_xc.set_ylabel(xc_ylabel)
        ax_xc.set_title(xc_title)
        ax_xc.set_xlim(left=0.0)
        ax_xc.grid(True, which="both", linestyle="--", alpha=0.4)
        fig_xc.tight_layout()
    else:
        fig_nu, ax_nu = (None, None)
        fig_xc, ax_xc = (None, None)

    return results, extrema, (fig_nu, ax_nu), (fig_xc, ax_xc)
