#!/usr/bin/env python3
"""
scripts/compare_v2_v3.py
========================
Hold-out comparison of the indirect-method kerma models V2 (5-parameter F5 family) and
V3 (interpolated Hopfield kermas), through the application's own code path
(Direct-method b/d0 surfaces included).

For every interior field size in the CSV: that field is removed from EVERYTHING (Direct surfaces,
Hopfield extraction, V2 fits, V3 model), then reconstructed at several SSDs and compared with the
measured curve (SSD = ssd1) or its Mayneord transform (other SSDs).  Numbers are RMSE in PDD
percentage points over the measured depths.

    python scripts/compare_v2_v3.py CAMPO_MaterDei_6MV.csv [more.csv ...] [--ssd1 100] [--edges]

Takes ~13 s per held-out field.
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np

from mcmeg_hopfield.common.io_utils import load_csv
from mcmeg_hopfield.common.mayneord import apply_mayneord
from mcmeg_hopfield.direct.surfaces import detect_dmax_xy
from mcmeg_hopfield.direct.reconstruction import construir_interpoladores
from mcmeg_hopfield.indirect.kerma_batch import gerar_kermas_batch, HOPFIELD_N, HOPFIELD_T_END
from mcmeg_hopfield.indirect.kerma_variation import tabelar_coeficientes, ajustar_modelo_kerma
from mcmeg_hopfield.indirect.reconstruction import reconstruir_pdd_indireta


def run(csv, ssd1, ssd_end, n_ssd, test_ssds, edges, N, t_end):
    ds, pa, pt, _ = load_csv(csv)
    labs = list(ds)
    held = labs if edges else labs[1:-1]
    grid = np.linspace(ssd1, ssd_end, n_ssd)
    print(f"\n{os.path.basename(csv)}: {len(labs)} fields, SSD grid {ssd1:g}..{ssd_end:g} ({n_ssd}), "
          f"network N={N}, t_end={t_end:g}; test SSDs {test_ssds}")
    print(f"{'field':>6} {'V2':>8} {'V3':>8}")
    allv2, allv3 = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for lab in held:
            sub = {k: v for k, v in ds.items() if k != lab}
            sp = {k: v for k, v in pa.items() if k != lab}
            sg = construir_interpoladores(sub, sp, pt, ssd1, grid, tmp, verbose=False)
            dft, ker = gerar_kermas_batch(sub, sp, pt, ssd1, grid, N=N, t_end=t_end, verbose=False)
            m2 = ajustar_modelo_kerma(tabelar_coeficientes(dft, ker, pt, modelo='v2'), pt, modelo='v2')
            m3 = ajustar_modelo_kerma(tabelar_coeficientes(dft, ker, pt, modelo='v3'), pt, modelo='v3', kermas=ker)
            xm, ym = ds[lab]
            d0 = detect_dmax_xy(xm, ym)
            e2, e3 = [], []
            for s in test_ssds:
                tgt = ym if abs(s - ssd1) < 1e-9 else apply_mayneord(ym, xm, ssd1, s, d0)
                for which, model, acc in (('v2', m2, e2), ('v3', m3, e3)):
                    kw = {'modelo_v2': model} if which == 'v2' else {'modelo_v3': model}
                    # 61 points on 0..x_max=30 cm -> includes every measured depth (0.5 cm step)
                    x, p, _ = reconstruir_pdd_indireta(None, None, None, None, float(pa[lab]), s, n_pts=61,
                                                       x_max=float(xm.max()), param_type=pt, grade_direto=sg,
                                                       modelo=which, **kw)
                    p_i = np.interp(xm, x, p)
                    acc.append(float(np.sqrt(np.mean((p_i - tgt) ** 2))))
            allv2.append(np.mean(e2)); allv3.append(np.mean(e3))
            print(f"{pa[lab]:>6g} {allv2[-1]:>8.3f} {allv3[-1]:>8.3f}", flush=True)
    print(f"{'mean':>6} {np.mean(allv2):>8.3f} {np.mean(allv3):>8.3f}   "
          f"(V3 better on {sum(b < a for a, b in zip(allv2, allv3))}/{len(allv2)} fields)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--ssd1', type=float, default=100.0)
    ap.add_argument('--ssd-end', type=float, default=354.0)
    ap.add_argument('--n-ssd', type=int, default=15)
    ap.add_argument('--test-ssds', type=float, nargs='+', default=[100, 125, 150, 200, 250, 300, 340])
    ap.add_argument('--edges', action='store_true', help="also hold out the first/last field (extrapolation)")
    ap.add_argument('-N', type=int, default=HOPFIELD_N, help=f"network neurons (default {HOPFIELD_N}, the app's value)")
    ap.add_argument('--t-end', type=float, default=HOPFIELD_T_END,
                    help=f"network integration time (default {HOPFIELD_T_END:g}, the app's value)")
    a = ap.parse_args()
    for c in a.csv:
        run(c, a.ssd1, a.ssd_end, a.n_ssd, a.test_ssds, a.edges, a.N, a.t_end)
