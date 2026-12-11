#!/usr/bin/env python3
"""
indirect/kerma_model_v3.py
==========================
"V3" kerma model for the indirect approach: the numerical kerma F(y) extracted by the
Hopfield network (or Fourier/OLS) IS the model.  Nothing is re-fitted to a parametric
family; the extracted kermas are interpolated over (field, SSD).

Why
---
V2 only reads the target PDD curve from the extraction step (kermas[...]['pdd_target']) and
fits its own 5-parameter F(y); the network output F(y) never reaches the reconstruction.
V3 uses that output.  The network gives one free value per y-cell (64 by default) fitted to
each (field, SSD) curve, so it follows the measured curve far more closely than a 5-parameter
family, and interpolating it is the same as interpolating the PDD curves themselves
(the convolution K(b) @ F is linear in F).

What stays the SAME as V2 / the legacy path
-------------------------------------------
* Kernel  K(x, y) = exp(-b (x - y)^2), midpoint rule, every cell weighted by its width.
* PDD(x) = 100 * (K @ F)(x) / (K @ F)(d0).
* b and d0 come from the same place as in the other models (Direct-method B / d0 surfaces
  `grade_direto`; fallback = the interpolated per-curve table).
* Generalisation rule over (field, SSD) is V2's "tensor" form: PCHIP in ln(field) at every
  SSD node, then PCHIP over SSD, with linear extrapolation outside the nodes.

What is different
-----------------
* The thing interpolated is the kerma on the network's own y grid (cell values), not
  (tau, beta, a1, a2, a3).
* Every node kerma is rescaled so that PDD(d0) = 100 before interpolation, so the
  interpolation does not depend on each curve's arbitrary amplitude (ym_scale).
* Interpolated kerma is floored at a tiny positive fraction of its maximum
  (physically F >= 0; the network's tanh allows slightly negative cells).

Public API (same shape as kerma_model_v2)
-----------------------------------------
    tabelar_v3(df_tidy, kermas, param_type)           -> DataFrame (per-node b, d0, node RMSE)
    ModeloKermaV3(df_v3, param_type, kermas)           -> generalisation object (.kerma, .b_tabela)
    reconstruir_pdd_indireta_v3(modelo, campo, ssd, ...)  -> x, pdd, info
"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

FORMULA_KERMA_V3 = "F(y) = kerma numerico (Hopfield/Fourier) interpolado, sem forma parametrica"
FORMULA_GENERALIZACAO_V3 = "F(y; campo, SSD): PCHIP em ln(campo) a cada SSD, depois PCHIP em SSD (celula a celula)"

_B_MIN, _B_MAX = 1.0, 4.5       # same clip as V2.b_tabela
_F_FLOOR = 1e-6                  # relative floor of the interpolated kerma
RMSE_AVISO = 0.25                # mean node RMSE (PDD points) above which V3 warns (V2 node RMSE: ~0.14-0.27)


# ------------------------------------------------------------------ helpers
def _celulas_de_centros(y):
    """Cell edges for cell centres `y` (uniform or not): edges are mid-points between centres;
    the first edge is 0 for the usual 'cell-centred on [0, y_max]' grid."""
    y = np.asarray(y, float)
    if len(y) < 2:
        raise ValueError("kerma grid needs at least 2 cells")
    e = np.empty(len(y) + 1)
    e[1:-1] = 0.5 * (y[:-1] + y[1:])
    e[0] = max(0.0, y[0] - 0.5 * (y[1] - y[0]))
    e[-1] = y[-1] + 0.5 * (y[-1] - y[-2])
    return e


def _kernel(x, b, edges):
    """K[i, j] = exp(-b (x_i - y_j)^2) * w_j  (midpoint rule; same as common.kernel / kerma_model_v2)."""
    edges = np.asarray(edges, float)
    y = 0.5 * (edges[:-1] + edges[1:])
    w = np.diff(edges)
    x = np.atleast_1d(np.asarray(x, float))
    return y, np.exp(-b * (x[:, None] - y[None, :]) ** 2) * w[None, :]


class _PchipLin0:
    """PCHIP along axis 0 with linear (end-slope) extrapolation, vectorised over trailing dims.
    A single node -> constant.  Same rule as kerma_model_v2._pchip_lin."""

    def __init__(self, x, Y):
        self.x = np.asarray(x, float)
        self.Y = np.asarray(Y, float)
        self.single = len(self.x) == 1
        if not self.single:
            self.p = PchipInterpolator(self.x, self.Y, axis=0)
            self.d = self.p.derivative()

    def __call__(self, t):
        if self.single:
            return self.Y[0].copy()
        lo, hi = self.x[0], self.x[-1]
        if t < lo:
            return self.p(lo) + self.d(lo) * (t - lo)
        if t > hi:
            return self.p(hi) + self.d(hi) * (t - hi)
        return self.p(t)


# ------------------------------------------------------------------ node table
def _chave(kermas, campo, ssd, tol=1e-6):
    if (campo, ssd) in kermas:
        return (campo, ssd)
    for (c, s) in kermas:
        try:
            if abs(float(c) - float(campo)) < tol and abs(float(s) - float(ssd)) < tol:
                return (c, s)
        except (TypeError, ValueError):
            continue
    return None


def _kerma_normalizado(k, b, d0):
    """Node kerma rescaled so that 100 * (K @ F)(d0) / norm = 100, i.e. (K(d0) @ F) = 1."""
    y = np.asarray(k['y'], float)
    F = np.asarray(k['F'], float)
    edges = _celulas_de_centros(y)
    _, Kd = _kernel([d0], b, edges)
    norm = float((Kd @ F)[0])
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Extracted kerma has a non-positive PDD at d0 (extraction failed for this curve).")
    return F / norm, edges


def tabelar_v3(df_tidy, kermas, param_type):
    """Per-node V3 table: b, d0 and the node reconstruction error of the extracted kerma
    (RMSE of 100*(K@F)/(K@F)(d0) against the target curve; NaN if the target is not stored)."""
    rows = []
    for _, r in df_tidy.iterrows():
        k = kermas[(r['campo'], r['ssd'])]
        b, d0 = float(r['b']), float(r['d0'])
        Fn, edges = _kerma_normalizado(k, b, d0)
        rm = float('nan')
        if 'pdd_target' in k and 'x_target' in k:
            _, K = _kernel(k['x_target'], b, edges)
            rm = float(np.sqrt(np.mean((100.0 * (K @ Fn) - np.asarray(k['pdd_target'], float)) ** 2)))
        rows.append({'campo': r['campo'], param_type: r[param_type], 'ssd': float(r['ssd']),
                     'b': b, 'd0': d0, 'rmse_v3': rm, 'ok_kerma': bool(k.get('ok', True))})
    return pd.DataFrame(rows).sort_values([param_type, 'ssd']).reset_index(drop=True)


# ------------------------------------------------------------------ generalisation
class ModeloKermaV3:
    """Tensor interpolation of the extracted kermas (and of the b table) over (field, SSD)."""

    def __init__(self, df_v3, param_type, kermas):
        if kermas is None:
            raise ValueError("V3 needs the extracted kermas (run 'Extract kermas' first).")
        self.param_type = param_type
        self.campos = np.array(sorted(df_v3[param_type].unique()), float)
        self.ssds = np.array(sorted(df_v3['ssd'].unique()), float)
        nf, ns = len(self.campos), len(self.ssds)
        if len(df_v3) != nf * ns:
            raise ValueError(f"V3 tensor model needs a rectangular (field x SSD) grid: {nf} x {ns} = {nf * ns} "
                             f"curves expected, {len(df_v3)} found.")
        ref = None
        F = None
        self.B = np.zeros((nf, ns))
        for i, f in enumerate(self.campos):
            for j, s in enumerate(self.ssds):
                r = df_v3[(df_v3[param_type] == f) & np.isclose(df_v3['ssd'], s)].iloc[0]
                key = _chave(kermas, r['campo'], r['ssd'])
                if key is None:
                    raise ValueError(f"No extracted kerma for field={r['campo']}, ssd={r['ssd']}.")
                k = kermas[key]
                if ref is None:
                    ref = np.asarray(k['y'], float)
                    F = np.zeros((nf, ns, len(ref)))
                elif len(k['y']) != len(ref) or not np.allclose(k['y'], ref, rtol=1e-6, atol=1e-9):
                    raise ValueError("V3 needs every kerma on the same y grid (same N and y_max).")
                F[i, j], _ = _kerma_normalizado(k, float(r['b']), float(r['d0']))
                self.B[i, j] = float(r['b'])
        self.y = ref
        self.edges = _celulas_de_centros(ref)
        self.F = F
        self.n_cel = len(ref)
        lf = np.log(self.campos)
        # field axis done once; SSD axis done per query (the SSD value is only known then)
        self._pf = _PchipLin0(lf, F.reshape(nf, ns * self.n_cel))
        self._pb = _PchipLin0(lf, self.B)
        self.rmse_treino = float(df_v3['rmse_v3'].mean()) if 'rmse_v3' in df_v3 else float('nan')
        self.d0 = float(df_v3['d0'].median())      # used only when no Direct surface is available
        if not np.isfinite(self.rmse_treino) or self.rmse_treino > RMSE_AVISO:
            print(f"  [V3] WARNING: the extracted kermas reproduce their own curves poorly "
                  f"(mean RMSE = {self.rmse_treino:.3f} PDD points; V3 is only as good as the extraction). "
                  f"Use N = 64 with t_end = 100 (defaults), or raise t_end (>= 1000) when N is larger; "
                  f"N <= 48 is too coarse for this kernel.")

    def kerma(self, campo, ssd):
        """Interpolated, d0-normalised kerma F(y) on the network's y grid at (campo, ssd)."""
        at_ssd = self._pf(np.log(float(campo))).reshape(len(self.ssds), self.n_cel)
        F = _PchipLin0(self.ssds, at_ssd)(float(ssd))
        return np.maximum(F, _F_FLOOR * max(float(np.max(F)), 1e-300))

    def b_tabela(self, campo, ssd):
        """b interpolated from the per-curve b table (only used when no Direct surface is given)."""
        at_ssd = self._pb(np.log(float(campo)))
        v = float(_PchipLin0(self.ssds, at_ssd)(float(ssd)))
        return float(np.clip(v, _B_MIN, _B_MAX))


def reconstruir_pdd_indireta_v3(modelo: ModeloKermaV3, campo: float, ssd: float,
                                 n_pts: int = 300, x_max: float = 30.0,
                                 df_coef=None, param_type: str = None, grade_direto: dict = None):
    """PDD(campo, ssd) from the interpolated Hopfield kermas.  Same output convention as
    reconstruir_pdd_indireta_v2: returns x, pdd, info.  b and d0 come from the same source as
    the other models (Direct surfaces when `grade_direto` is given)."""
    if grade_direto is not None:
        from .reconstruction import _obter_b_d0
        b, d0, b_origem = _obter_b_d0(df_coef, campo, ssd, param_type or modelo.param_type, grade_direto)
    else:
        b, d0, b_origem = modelo.b_tabela(campo, ssd), modelo.d0, 'tabela de b do metodo Direto (V3, sem superficie)'
    x = np.linspace(0.0, x_max, n_pts)
    F = modelo.kerma(campo, ssd)
    y, K = _kernel(x, b, modelo.edges)
    _, Kd = _kernel([d0], b, modelo.edges)
    norm = float((Kd @ F)[0])
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Null normalization when reconstructing V3 PDD; check the extracted kermas.")
    pdd = 100.0 * (K @ F) / norm
    nan = float('nan')
    return x, pdd, {
        'campo': campo, 'ssd': ssd, 'b': b, 'd0': d0, 'b_origem': b_origem, 'modelo': 'v3',
        'A_previsto': 1.0, 'tau_previsto': nan, 'beta_previsto': nan,   # no parametric family in V3
        'y_grid': y, 'F_previsto': F, 'n_celulas': len(y),
    }
