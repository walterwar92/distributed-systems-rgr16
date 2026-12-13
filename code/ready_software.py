"""
Необязательный пункт РГР (этап 4): та же разностная система, что
в fdm.py, решается готовым решателем разреженных систем SciPy
(scipy.sparse.linalg.spsolve), и результат сравнивается с решениями,
полученными вручную запрограммированными методами.

Запуск из корня репозитория:  python code/ready_software.py
"""

import time

import numpy as np

from fdm import Grid, direct_fourier, sor, say


def ready_software():
    say("=" * 70)
    say("Необязательный пункт: решение той же СЛАУ готовым решателем")
    say("=" * 70)
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
    except ImportError:
        say("scipy недоступен")
        return None
    out = []
    for I in (40, 160):
        g = Grid(I, 2 * I)
        nI, nJ = g.I, g.J + 1
        idx = lambda i, j: i * nJ + j
        rows, cols, vals = [], [], []
        b = np.zeros(nI * nJ)
        for i in range(nI):
            for j in range(nJ):
                p = idx(i, j)
                rows.append(p); cols.append(p); vals.append(-g.AP[i, j])
                for di, dj, A in ((1, 0, g.AE), (-1, 0, g.AW),
                                  (0, 1, g.AN), (0, -1, g.AS)):
                    if A[i, j] == 0:
                        continue
                    ii, jj = i + di, j + dj
                    if ii == g.I:
                        b[p] -= A[i, j] * g.mu[jj]
                    else:
                        rows.append(p); cols.append(idx(ii, jj))
                        vals.append(A[i, j])
        M = coo_matrix((vals, (rows, cols)), shape=(nI * nJ, nI * nJ)).tocsc()
        t0 = time.perf_counter()
        x = spsolve(M, b)
        t_sp = time.perf_counter() - t0
        Tsp = np.vstack([x.reshape(nI, nJ), g.mu])
        t0 = time.perf_counter()
        Td = direct_fourier(g)
        t_d = time.perf_counter() - t0
        t0 = time.perf_counter()
        Ts, ks = sor(g)
        t_s = time.perf_counter() - t0
        out.append((I, np.max(np.abs(Tsp - Td)), np.max(np.abs(Tsp - Ts)),
                    t_sp, t_d, t_s))
        say(f"  {I}x{2 * I}: |spsolve - прямой| = {out[-1][1]:.1e}, "
            f"|spsolve - SOR| = {out[-1][2]:.1e}; время: spsolve "
            f"{t_sp:.3f} c, прямой {t_d:.3f} c, SOR {t_s:.2f} c")
    return out



if __name__ == "__main__":
    from pathlib import Path
    import fdm
    ready_software()
    (Path(__file__).resolve().parent / "ready_software_results.txt"
     ).write_text("\n".join(fdm.LOG) + "\n", encoding="utf-8")
