"""
Численное решение РГР, вариант 16 (этапы 3 и 4): метод конечных разностей.

Задача (глава 2 отчёта): найти T(r, z) в прямоугольнике 0<r<a, 0<z<h,
    T_rr + T_r / r + T_zz = 0,
    T_z = 0 при z = 0 и z = h          (теплоизолированные торцы),
    T = mu(z) при r = a                (mu = 0 при z < c, mu = T0 при z >= c),
    T ограничена при r = 0             (ось цилиндра).

Сетка: r_i = i*dr (i = 0..I), z_j = j*dz (j = 0..J), dr = a/I, dz = h/J.
Шаблон «крест» (пять точек). Разностные уравнения:
  внутренний узел 1 <= i <= I-1:
    [r_{i+1/2}(T_{i+1,j} - T_ij) - r_{i-1/2}(T_ij - T_{i-1,j})] / (r_i dr^2)
      + (T_{i,j+1} - 2 T_ij + T_{i,j-1}) / dz^2 = 0;
  узел на оси i = 0 (предел (1/r)(r T_r)_r -> 2 T_rr и T_{-1} = T_1):
    4 (T_1j - T_0j) / dr^2 + (T_{0,j+1} - 2 T_0j + T_{0,j-1}) / dz^2 = 0;
  торцы j = 0 и j = J: фиктивный узел T_{i,-1} = T_{i,1}, T_{i,J+1} = T_{i,J-1};
  боковая поверхность i = I: T_Ij = mu_j, а в узле скачка z_j = c
    берётся среднее значение mu_j = T0/2.

Каждое уравнение записано в виде
    A_P T_P = A_E T_E + A_W T_W + A_N T_N + A_S T_S,   A_P = A_E+A_W+A_N+A_S.

Решатели СЛАУ (запрограммированы вручную, готовые решатели не используются):
  * jacobi()          — метод Якоби (простая итерация);
  * sor()             — метод верхней релаксации (SOR) с «шахматным»
                        (красно-чёрным) порядком обхода узлов; при omega = 1
                        это метод Зейделя;
  * direct_fourier()  — прямой метод: разложение по собственным векторам
                        разностного оператора по z (дискретные косинусы)
                        и прогонка по r для каждой гармоники.

Остановка итераций по невязке: для любого приближения T^(k)
    max |T^(k) - T_h| <= (a^2 / 4) * max |невязка|
(разностная функция (a^2 - r^2)/4 точно удовлетворяет L w = -1 на сетке,
дальше — разностный принцип максимума). Итерации прекращаются, когда эта
оценка становится меньше eps * T0.

Запуск из корня репозитория:  python code/fdm.py
Необязательный пункт (сверка с готовым решателем SciPy) вынесен
в code/ready_software.py.
Результаты печатаются и сохраняются в code/fdm_results.txt,
рисунки — в report/figures/.
"""

import time
from pathlib import Path

import numpy as np

from analytic import bessel_ratio, temperature

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
OUT = Path(__file__).resolve().parent / "fdm_results.txt"

J01 = 2.404825557695773          # первый нуль функции Бесселя J0
LOG = []


def say(*args):
    s = " ".join(str(x) for x in args)
    print(s)
    LOG.append(s)


# ------------------------------------------------------------------
# Сетка и граничные значения
# ------------------------------------------------------------------
class Grid:
    def __init__(self, I, J, a=0.5, h=1.0, c=0.4, T0=1.0, jump="half"):
        self.I, self.J, self.a, self.h, self.c, self.T0 = I, J, a, h, c, T0
        self.dr, self.dz = a / I, h / J
        self.r = np.arange(I + 1) * self.dr
        self.z = np.arange(J + 1) * self.dz
        # узел скачка определяется целым индексом, а не сравнением z >= c
        jc = round(c / h * J)
        if abs(jc * self.dz - c) > 1e-12 * h:
            raise ValueError("точка z = c должна быть узлом сетки")
        self.jc = jc
        mu = np.where(np.arange(J + 1) > jc, T0, 0.0)
        mu[jc] = T0 / 2 if jump == "half" else T0
        self.mu = mu
        self._coefficients()

    def _coefficients(self):
        I, J, dr, dz = self.I, self.J, self.dr, self.dz
        i = np.arange(I + 1, dtype=float)[:, None]
        AE = np.zeros((I + 1, J + 1))
        AW = np.zeros((I + 1, J + 1))
        AN = np.zeros((I + 1, J + 1))
        AS = np.zeros((I + 1, J + 1))
        # по r: r_{i±1/2}/r_i = (i ± 1/2)/i
        with np.errstate(divide="ignore", invalid="ignore"):
            AE[1:] = ((i[1:] + 0.5) / i[1:]) / dr**2
            AW[1:] = ((i[1:] - 0.5) / i[1:]) / dr**2
        AE[0] = 4 / dr**2               # узел на оси
        AW[0] = 0.0
        # по z: фиктивные узлы на торцах удваивают коэффициент
        AN[:, :] = 1 / dz**2
        AS[:, :] = 1 / dz**2
        AN[:, 0], AS[:, 0] = 2 / dz**2, 0.0
        AN[:, J], AS[:, J] = 0.0, 2 / dz**2
        self.AE, self.AW, self.AN, self.AS = AE, AW, AN, AS
        self.AP = AE + AW + AN + AS

    def initial(self):
        """Начальное приближение: граничные значения на стенке, внутри
        среднее значение mu (любое начальное приближение допустимо)."""
        T = np.full((self.I + 1, self.J + 1), np.mean(self.mu))
        T[self.I] = self.mu
        return T

    def neighbours(self, T):
        """S = A_E T_E + A_W T_W + A_N T_N + A_S T_S во всех узлах i < I."""
        S = np.zeros_like(T)
        S[:-1] += self.AE[:-1] * T[1:]
        S[1:] += self.AW[1:] * T[:-1]
        S[:, :-1] += self.AN[:, :-1] * T[:, 1:]
        S[:, 1:] += self.AS[:, 1:] * T[:, :-1]
        return S

    def residual(self, T):
        """Невязка разностных уравнений в узлах с неизвестными (i < I)."""
        return (self.neighbours(T) - self.AP * T)[:-1]

    def error_bound(self, T):
        """Оценка max|T - T_h| <= (a^2/4) max|невязка|."""
        return self.a**2 / 4 * np.max(np.abs(self.residual(T)))

    def omega_opt(self):
        """Оценка оптимального параметра релаксации.
        Спектральный радиус метода Якоби rho = 1 - lambda_min / A_P,
        lambda_min ~ (j01/a)^2 — наименьшее собственное значение задачи
        (z-гармоника n = 0 постоянна из-за условий Неймана на торцах)."""
        AP = 2 / self.dr**2 + 2 / self.dz**2
        rho = 1 - (J01 / self.a) ** 2 / AP
        return 2 / (1 + np.sqrt(1 - rho**2)), rho


# ------------------------------------------------------------------
# Итерационные методы
# ------------------------------------------------------------------
def jacobi(g, eps=1e-9, maxit=10**6):
    T = g.initial()
    for k in range(1, maxit + 1):
        T[:-1] = (g.neighbours(T) / g.AP)[:-1]
        if g.error_bound(T) < eps * g.T0:
            return T, k
    raise RuntimeError("Якоби: нет сходимости")


def sor(g, omega=None, eps=1e-9, maxit=3 * 10**5, history=False):
    """Метод верхней релаксации, красно-чёрный порядок.
    Узлы с чётной суммой i+j («красные») зависят только от «чёрных»
    и наоборот, поэтому узлы одного цвета обновляются одновременно,
    а результат совпадает с последовательным обходом в этом порядке."""
    if omega is None:
        omega = g.omega_opt()[0]
    T = g.initial()
    ii, jj = np.meshgrid(np.arange(g.I + 1), np.arange(g.J + 1),
                         indexing="ij")
    colour = [((ii + jj) % 2 == p) & (ii < g.I) for p in (0, 1)]
    hist = []
    for k in range(1, maxit + 1):
        for m in colour:
            Tgs = g.neighbours(T) / g.AP          # значение по Зейделю
            T[m] += omega * (Tgs[m] - T[m])
        b = g.error_bound(T)
        if history:
            hist.append(b)
        if b < eps * g.T0:
            return (T, k, hist) if history else (T, k)
    raise RuntimeError("SOR: нет сходимости")


# ------------------------------------------------------------------
# Прямой метод: дискретные косинусы по z + прогонка по r
# ------------------------------------------------------------------
def thomas(lo, di, up, rhs):
    """Метод прогонки для систем lo_i x_{i-1} + di_i x_i + up_i x_{i+1}
    = rhs_i (i = 0..m-1), векторизованный по второму индексу
    (по номеру гармоники). lo_0 и up_{m-1} не используются."""
    m = di.shape[0]
    al = np.zeros_like(di)
    be = np.zeros_like(di)
    al[0] = -up[0] / di[0]
    be[0] = rhs[0] / di[0]
    for i in range(1, m):
        den = di[i] + lo[i] * al[i - 1]
        al[i] = -up[i] / den
        be[i] = (rhs[i] - lo[i] * be[i - 1]) / den
    x = np.zeros_like(di)
    x[m - 1] = be[m - 1]
    for i in range(m - 2, -1, -1):
        x[i] = al[i] * x[i + 1] + be[i]
    return x


def direct_fourier(g):
    I, J, dr, dz = g.I, g.J, g.dr, g.dz
    n = np.arange(J + 1)
    j = np.arange(J + 1)
    C = np.cos(np.pi * np.outer(n, j) / J)        # C[n, j]
    w = np.ones(J + 1)
    w[0] = w[J] = 0.5                              # веса трапеций
    norm = np.full(J + 1, J / 2.0)
    norm[0] = norm[J] = J
    mu_hat = C @ (w * g.mu) / norm                 # коэффициенты mu
    kappa = 4 / dz**2 * np.sin(np.pi * n / (2 * J)) ** 2
    # трёхдиагональная система по i = 0..I-1 для каждой гармоники n
    i = np.arange(I, dtype=float)[:, None]
    lo = np.zeros((I, J + 1))
    up = np.zeros((I, J + 1))
    di = np.zeros((I, J + 1))
    lo[1:] = (i[1:] - 0.5) / i[1:] / dr**2
    up[1:] = (i[1:] + 0.5) / i[1:] / dr**2
    up[0] = 4 / dr**2
    di[:] = -(2 / dr**2 + kappa)
    di[0] = -(4 / dr**2 + kappa)
    rhs = np.zeros((I, J + 1))
    rhs[I - 1] = -up[I - 1] * mu_hat              # известное T_I
    U = np.vstack([thomas(lo, di, up, rhs), mu_hat])   # U[i, n]
    return U @ C                                   # T[i, j]


# ------------------------------------------------------------------
# Эталон: ряд главы 3 с числом слагаемых, подобранным для каждого r
# ------------------------------------------------------------------
def series_on_grid(g, gamma=1e-12):
    a, h, c, T0 = g.a, g.h, g.c, g.T0
    T = np.empty((g.I + 1, g.J + 1))
    for i, r in enumerate(g.r):
        if i == g.I:
            T[i] = g.mu
            continue
        N = int(np.ceil(h / (np.pi * (a - r)) * np.log(1 / gamma))) + 40
        n = np.arange(1, N + 1)
        coef = -2 * T0 / np.pi * np.sin(n * np.pi * c / h) / n \
            * bessel_ratio(n, r, a, h)
        T[i] = T0 * (1 - c / h) + coef @ np.cos(np.outer(n, g.z) * np.pi / h)
    return T


def norms(g, Th, Tex, far=0.1):
    """Погрешности по узлам i < I: максимум, сеточная L2 (среднеквадр.),
    максимум вне окрестности радиуса far*h точки (a, c)."""
    E = np.abs(Th - Tex)[:-1]
    R, Z = np.meshgrid(g.r[:-1], g.z, indexing="ij")
    dist = np.hypot(R - g.a, Z - g.c)
    w = np.ones_like(E)
    w[:, 0] = w[:, -1] = 0.5
    # сеточная L2 с весом r (объёмная), нормированная на объём
    wr = w * np.where(R > 0, R, g.dr / 8)
    l2 = np.sqrt(np.sum(wr * E**2) / np.sum(wr))
    return E.max(), l2, E[dist >= far * g.h].max()


CTRL = [(0.0, 0.4), (0.5, 0.4), (0.9, 0.4), (0.5, 0.1), (0.5, 0.9)]


def ctrl_values(g, T):
    return [T[round(ra * g.I), round(zh * g.J)] for ra, zh in CTRL]


def order(e1, e2):
    return np.log2(e1 / e2)


# ------------------------------------------------------------------
# Этап 3: численное решение
# ------------------------------------------------------------------
def stage3():
    say("=" * 70)
    say("ЭТАП 3. Метод конечных разностей, a/h = 0,5, c/h = 0,4")
    say("=" * 70)

    # 1) Проверка схемы на функции (a^2 - r^2)/4: L w = -1 точно
    g = Grid(20, 40)
    w = np.repeat(((g.a**2 - g.r**2) / 4)[:, None], g.J + 1, axis=1)
    say("L[(a^2-r^2)/4] + 1, макс. по узлам:",
        f"{np.max(np.abs(g.residual(w) + 1)):.1e}")

    # 2) Сравнение итерационных методов (число итераций)
    say("\nЧисло итераций до оценки погрешности < 1e-9 T0 "
        "(dr = dz = h/J, J = 2I):")
    say(f"{'I x J':>9} {'Якоби':>8} {'Зейдель':>8} {'SOR':>6} "
        f"{'omega*':>8} {'rho_J':>9} {'t_SOR, c':>9}")
    iters = []
    for I in (10, 20, 40, 80, 160):
        g = Grid(I, 2 * I)
        wopt, rho = g.omega_opt()
        kj = jacobi(g)[1] if I <= 40 else None
        kgs = sor(g, omega=1.0)[1] if I <= 80 else None
        t0 = time.perf_counter()
        _, ks = sor(g)
        ts = time.perf_counter() - t0
        iters.append((I, kj, kgs, ks, wopt, rho, ts))
        f = lambda v: f"{v:8d}" if v else "       —"
        say(f"{I:>4}x{2 * I:<4} {f(kj)} {f(kgs)} {ks:6d} "
            f"{wopt:8.4f} {rho:9.6f} {ts:9.2f}")

    # 3) Зависимость числа итераций SOR от omega (сетка 40 x 80)
    g = Grid(40, 80)
    omegas = np.round(np.arange(1.0, 1.991, 0.01), 3)
    k_om = [sor(g, omega=om)[1] for om in omegas]
    kmin = min(k_om)
    near = {om: k for om, k in zip(omegas, k_om)}
    say("SOR на сетке 40x80 около оптимума: " + ", ".join(
        f"omega={om:.2f}: {near[om]}" for om in (1.80, 1.89, 1.95, 1.98)))
    say(f"\nSOR на сетке 40x80: минимум {kmin} итераций при omega = "
        f"{omegas[int(np.argmin(k_om))]:.2f}; оценка omega* = "
        f"{g.omega_opt()[0]:.4f} даёт {sor(g)[1]} итераций")

    # 4) Совпадение итерационного и прямого методов
    say("\nПредел оценки (a^2/4)max|невязка| из-за округления "
        "(на решении прямого метода):")
    for I in (40, 80, 160, 320):
        g = Grid(I, 2 * I)
        say(f"  {I}x{2 * I}: {g.error_bound(direct_fourier(g)):.1e}")
    say("\nМаксимальная разность SOR и прямого метода "
        "(косинусы по z + прогонка):")
    for I in (20, 80):
        g = Grid(I, 2 * I)
        Ts, _ = sor(g, eps=1e-10)
        Td = direct_fourier(g)
        say(f"  сетка {I}x{2 * I}: {np.max(np.abs(Ts - Td)):.1e}; "
            f"невязка прямого метода * a^2/4 = {g.error_bound(Td):.1e}")

    # 5) Свойства разностного решения
    g = Grid(80, 160)
    T = direct_fourier(g)
    w = np.ones(g.J + 1)
    w[0] = w[-1] = 0.5
    mean = (T @ w) / g.J
    say(f"\nСетка 80x160: min T = {T.min():.1e}, max T - T0 = "
        f"{T.max() - g.T0:.1e}")
    say(f"Среднее по z (формула трапеций) при разных r: от {mean.min():.12f}"
        f" до {mean.max():.12f} (1 - c/h = {1 - g.c / g.h})")
    # симметрия c -> h - c: theta(r,z;c) = 1 - theta(r,h-z;h-c)
    g2 = Grid(80, 160, c=0.6)
    T2 = direct_fourier(g2)
    say(f"Симметрия theta(r,z;c) = 1 - theta(r,h-z;h-c): "
        f"{np.max(np.abs(T - (1 - T2[:, ::-1]))):.1e}")
    return iters, (omegas, k_om)


# ------------------------------------------------------------------
# Этап 4: сравнение с аналитическим решением
# ------------------------------------------------------------------
def stage4_compare():
    say("\n" + "=" * 70)
    say("ЭТАП 4. Сравнение с аналитическим решением")
    say("=" * 70)

    # эталонный ряд: проверка числа слагаемых
    g = Grid(40, 80)
    d = np.max(np.abs(series_on_grid(g, 1e-12) - series_on_grid(g, 1e-15)))
    say(f"Эталонный ряд: изменение при уточнении gamma 1e-12 -> 1e-15: "
        f"{d:.1e}")

    E = np.abs(direct_fourier(g) - series_on_grid(g))[:-1]
    im, jm = np.unravel_index(E.argmax(), E.shape)
    say(f"Сетка 40x80: доля узлов r<a с погрешностью < 1e-4: "
        f"{(E < 1e-4).mean():.3f}, < 1e-5: {(E < 1e-5).mean():.3f}; "
        f"максимум {E.max():.2e} в узле i={im}, j={jm} "
        f"(r/a={g.r[im] / g.a:.3f}, z/h={g.z[jm] / g.h:.4f})")

    rows = []
    say("\nЗначения T/T0 в контрольных точках (r/a, z/h):")
    say("сетка     " + "  ".join(f"({ra:g};{zh:g})" for ra, zh in CTRL))
    for I in (10, 20, 40, 80, 160, 320):
        g = Grid(I, 2 * I)
        Th = direct_fourier(g)
        Tex = series_on_grid(g)
        emax, el2, efar = norms(g, Th, Tex)
        cv = ctrl_values(g, Th)
        ce = np.max(np.abs(np.array(cv) - np.array(ctrl_values(g, Tex))))
        rows.append((I, g.dr, emax, el2, efar, ce, cv))
        say(f"{I:>4}x{2 * I:<4} " + "  ".join(f"{v:.5f}" for v in cv))
    ex = [temperature(ra * 0.5, zh, N=4000) for ra, zh in CTRL]
    say("ряд       " + "  ".join(f"{v:.5f}" for v in ex))

    say("\nПогрешность |T_h - T|/T0 (узлы r < a) и порядок p = log2(e_2h/e_h):")
    say(f"{'I x J':>9} {'h/dz':>5} {'max':>9} {'p':>5} {'L2':>9} {'p':>5}"
        f" {'вне 0,1h':>9} {'p':>5} {'контр.':>9} {'p':>5}")
    for k, (I, dr, emax, el2, efar, ce, _) in enumerate(rows):
        if k:
            P = rows[k - 1]
            ps = [order(P[2], emax), order(P[3], el2), order(P[4], efar),
                  order(P[5], ce)]
            ps = [f"{p:5.2f}" for p in ps]
        else:
            ps = ["    —"] * 4
        say(f"{I:>4}x{2 * I:<4} {2 * I:5d} {emax:9.2e} {ps[0]} {el2:9.2e} "
            f"{ps[1]} {efar:9.2e} {ps[2]} {ce:9.2e} {ps[3]}")

    # значение в узле скачка: T0/2 или T0
    say("\nВлияние значения в узле скачка (погрешность в контрольных точках):")
    jump_rows = []
    for I in (20, 40, 80, 160):
        e = []
        for jump in ("half", "full"):
            g = Grid(I, 2 * I, jump=jump)
            Th = direct_fourier(g)
            Tex = series_on_grid(g)
            e.append(np.max(np.abs(np.array(ctrl_values(g, Th))
                                   - np.array(ctrl_values(g, Tex)))))
        jump_rows.append((I, *e))
        say(f"  {I}x{2 * I}: mu(c)=T0/2: {e[0]:.2e};  mu(c)=T0: {e[1]:.2e}")

    # гладкий тест: T = I0(pi r/h) cos(pi z/h)
    say("\nГладкий тест T = I0(pi r/h) cos(pi z/h) (порядок схемы без "
        "особенности):")
    smooth = []
    for I in (10, 20, 40, 80, 160):
        g = Grid(I, 2 * I)
        g.mu = np.i0(np.pi * g.a / g.h) * np.cos(np.pi * g.z / g.h)
        Th = direct_fourier(g)
        Tex = np.i0(np.pi * g.r / g.h)[:, None] * np.cos(np.pi * g.z / g.h)
        e = np.max(np.abs(Th - Tex))
        smooth.append((I, e))
        p = f"{order(smooth[-2][1], e):.2f}" if len(smooth) > 1 else "—"
        say(f"  {I}x{2 * I}: max погрешность {e:.3e}, порядок {p}")
    return rows, jump_rows, smooth


# ------------------------------------------------------------------
# Этап 4: зависимость от параметров
# ------------------------------------------------------------------
def axis_profile(ah, ch, zeta, N=None):
    """theta(0, zeta) по формуле ряда при h = 1, a = ah."""
    return temperature(0.0, zeta, a=ah, h=1.0, c=ch,
                       N=N or int(60 / ah) + 60)


def stage4_params():
    say("\n" + "=" * 70)
    say("ЭТАП 4. Зависимость решения от параметров a/h и c/h")
    say("=" * 70)
    res = {}
    zeta = np.linspace(0, 1, 401)

    say("\nТемпература на оси при c/h = 0,4: theta(0,0), theta(0,1), "
        "размах dtheta = theta(0,1)-theta(0,0)")
    say(f"{'a/h':>6} {'th(0,0)':>9} {'th(0,1)':>9} {'размах':>9} "
        f"{'асимпт.':>9} {'числ.-ряд':>10}")
    ahs = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
    amp = []
    for ah in ahs:
        p = axis_profile(ah, 0.4, np.array([0.0, 1.0]))
        sp = p[1] - p[0]
        # главный член ряда для широкого цилиндра:
        # размах ~ (4/pi) sin(pi c/h) / I0(pi a/h)
        asym = 4 / np.pi * np.sin(0.4 * np.pi) / np.i0(np.pi * ah)
        J = 200
        I = int(round(ah * J))
        g = Grid(I, J, a=ah, h=1.0, c=0.4)
        Th = direct_fourier(g)
        dn = np.max(np.abs(Th[0] - axis_profile(ah, 0.4, g.z)))
        amp.append((ah, p[0], p[1], sp, asym, dn))
        say(f"{ah:6.2f} {p[0]:9.5f} {p[1]:9.5f} {sp:9.5f} {asym:9.5f} "
            f"{dn:10.1e}")
    res["amp"] = amp

    say("\nТемпература в центре theta(0, 1/2) и среднее 1 - c/h "
        "при a/h = 0,5:")
    chs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    cen = []
    for ch in chs:
        tc = axis_profile(0.5, ch, np.array([0.5]))[0]
        cen.append((ch, tc, 1 - ch))
        say(f"  c/h = {ch:.1f}: theta(0,1/2) = {tc:.5f}, 1-c/h = {1 - ch:.1f}")
    res["centre"] = cen

    # длина зоны перехода на оси: расстояние между уровнями 0,1 и 0,9
    # от разности (theta - th_min)/(th_max - th_min)
    say("\nШирина зоны перехода на оси (уровни 10 % и 90 % размаха), c/h=0,4:")
    zz = np.linspace(0, 1, 20001)
    widths = []
    for ah in (0.05, 0.1, 0.2, 0.3):
        p = axis_profile(ah, 0.4, zz)
        q = (p - p.min()) / (p.max() - p.min())
        z10, z90 = zz[np.argmax(q >= 0.1)], zz[np.argmax(q >= 0.9)]
        widths.append((ah, z90 - z10))
        say(f"  a/h = {ah:.2f}: ширина {z90 - z10:.4f} h = "
            f"{(z90 - z10) / ah:.3f} a")
    res["widths"] = widths
    res["zeta"] = zeta
    return res


# ------------------------------------------------------------------
# Рисунки
# ------------------------------------------------------------------
def figures(iters, scan, rows, smooth, params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.unicode_minus": True,
        "axes.formatter.use_locale": False,
    })
    cf_fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

    def comma(ax, x=True, y=True):
        if x:
            ax.xaxis.set_major_formatter(cf_fmt)
        if y:
            ax.yaxis.set_major_formatter(cf_fmt)

    def sci(v, _):
        if v <= 0:
            return ""
        e = int(np.floor(np.log10(v) + 1e-9))
        m = v / 10**e
        return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else ""

    # --- сравнение профилей: ряд (линии) и сетка 20x40 (маркеры) ---
    g = Grid(20, 40)
    Th = direct_fourier(g)
    z = np.linspace(0, 1, 801)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for ra, mk, st in ((0.0, "o", "-"), (0.5, "s", "--"), (0.9, "^", "-.")):
        ax.plot(z, temperature(ra * g.a, z, N=2000), st, color="k", lw=1.0,
                label=f"ряд, $r/a={ra:g}$".replace(".", "{,}"))
        ax.plot(g.z, Th[round(ra * g.I)], mk, ms=4.5, mfc="white",
                mec="k", mew=0.8,
                label=f"МКР, $r/a={ra:g}$".replace(".", "{,}"))
    ax.set_xlabel(r"$z/h$")
    ax.set_ylabel(r"$T/T_0$")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left", fontsize=9.5, frameon=False, ncol=2)
    ax.grid(lw=0.3)
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fdm_profiles.pdf")
    plt.close(fig)

    # --- изотермы численного решения (сетка 40x80) и ряда ---
    g = Grid(40, 80)
    Th = direct_fourier(g)
    R, Z = np.meshgrid(g.r / g.a, g.z / g.h, indexing="ij")
    rr = np.linspace(0, g.a, 201)
    zz = np.linspace(0, g.h, 401)
    RR, ZZ = np.meshgrid(rr, zz, indexing="ij")
    TA = temperature(RR, ZZ, N=600)
    fig, ax = plt.subplots(figsize=(4.4, 5.8))
    cf = ax.contourf(R, Z, Th, levels=np.linspace(0, 1, 21), cmap="coolwarm")
    lev = np.arange(0.1, 1.0, 0.1)
    cs = ax.contour(R, Z, Th, levels=lev, colors="k", linewidths=0.8)
    ax.contour(RR / g.a, ZZ / g.h, TA, levels=lev, colors="w",
               linewidths=0.9, linestyles="--")
    ax.clabel(cs, fmt=lambda v: f"{v:.1f}".replace(".", ","), fontsize=9)
    ax.set_xlabel(r"$r/a$")
    ax.set_ylabel(r"$z/h$")
    ax.set_aspect(g.h / g.a)
    cb = fig.colorbar(cf, ax=ax, ticks=np.linspace(0, 1, 6), shrink=0.9)
    cb.set_label(r"$T/T_0$")
    cb.ax.yaxis.set_major_formatter(cf_fmt)
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fdm_isotherms.pdf")
    plt.close(fig)

    # --- поле погрешности на сетке 40x80 ---
    g = Grid(40, 80)
    E = np.abs(direct_fourier(g) - series_on_grid(g))
    E[-1] = np.nan
    fig, ax = plt.subplots(figsize=(4.2, 5.6))
    lev = 10.0 ** np.arange(-7, -0.99, 0.5)
    pc = ax.contourf(g.r / g.a, g.z / g.h, np.maximum(E, 1e-7).T,
                     levels=lev, norm=matplotlib.colors.LogNorm(),
                     cmap="Greys")
    ax.plot([1], [g.c / g.h], "kx", ms=7)
    ax.set_xlabel(r"$r/a$")
    ax.set_ylabel(r"$z/h$")
    ax.set_aspect(g.h / g.a)          # истинные пропорции сечения
    cb = fig.colorbar(pc, ax=ax, ticks=10.0 ** np.arange(-7, 0))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(sci))
    cb.set_label(r"$|T_h-T|/T_0$")
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fdm_error.pdf")
    plt.close(fig)

    # --- сходимость при сгущении сетки ---
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    d = np.array([1 / (2 * r[0]) for r in rows])          # шаг / h
    ax.loglog(d, [r[2] for r in rows], "o-", color="k", ms=5, mfc="white",
              lw=1, label="максимум по всем узлам")
    ax.loglog(d, [r[4] for r in rows], "s--", color="k", ms=5, lw=1,
              label=r"максимум вне окрестности $(a,c)$")
    ax.loglog(d, [r[3] for r in rows], "^-.", color="k", ms=5, lw=1,
              mfc="white", label="среднеквадратичная")
    ds = np.array([1 / (2 * s[0]) for s in smooth])
    ax.loglog(ds, [s[1] for s in smooth], "D:", color="0.45", ms=4.5, lw=1,
              label="гладкий тест")
    xr = np.array([d[1], d[-1]])
    y2 = 0.5 * rows[1][4] * (xr / xr[0]) ** 2
    ax.loglog(xr, y2, color="0.6", lw=0.8)
    ax.text(np.sqrt(xr[0] * xr[1]), np.sqrt(y2[0] * y2[1]) * 0.55,
            r"$\sim\Delta^2$", color="0.35", ha="left", va="top")
    y1 = 2.2 * rows[1][3] * (xr / xr[0])
    ax.loglog(xr, y1, color="0.6", lw=0.8)
    ax.text(np.sqrt(xr[0] * xr[1]), np.sqrt(y1[0] * y1[1]) * 1.25,
            r"$\sim\Delta$", color="0.35", ha="right", va="bottom")
    ax.set_xlabel(r"шаг сетки $\Delta/h$")
    ax.set_ylabel(r"погрешность $/T_0$")
    ax.yaxis.set_major_formatter(FuncFormatter(sci))
    ax.set_xticks(d)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f"1/{2 * r[0]}" for r in rows])
    ax.set_ylim(top=1.5e-2)
    ax.legend(loc="lower right", fontsize=9.5, frameon=False)
    ax.grid(lw=0.3, which="both", alpha=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fdm_convergence.pdf")
    plt.close(fig)

    # --- число итераций SOR в зависимости от omega ---
    omegas, k_om = scan
    gw = Grid(40, 80)
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    ax.semilogy(omegas, k_om, "-", color="k", lw=1.2)
    ax.axvline(gw.omega_opt()[0], color="0.4", lw=0.8, ls="--")
    ax.text(gw.omega_opt()[0] - 0.012, max(k_om) * 0.5,
            r"$\omega_*$", ha="right")
    ax.set_xlabel(r"параметр релаксации $\omega$")
    ax.set_ylabel("число итераций")
    ax.set_xlim(1, 2)
    ax.grid(lw=0.3, which="both", alpha=0.6)
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sor_omega.pdf")
    plt.close(fig)

    # --- профили на оси при разных a/h ---
    zeta = params["zeta"]
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    mu = np.where(zeta >= 0.4, 1.0, 0.0)
    ax.plot(zeta, mu, color="0.6", lw=0.9, label=r"$\mu(z)/T_0$")
    for ah, st in ((0.05, ":"), (0.1, "-."), (0.25, "--"), (0.5, "-"),
                   (1.0, (0, (5, 1.5, 1, 1.5, 1, 1.5)))):
        ax.plot(zeta, axis_profile(ah, 0.4, zeta), ls=st, color="k", lw=1.1,
                label=f"$a/h={ah:g}$".replace(".", "{,}"))
    ax.axhline(0.6, color="0.6", lw=0.5)
    ax.set_xlabel(r"$z/h$")
    ax.set_ylabel(r"$T(0,z)/T_0$")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    ax.grid(lw=0.3)
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_param_ah.pdf")
    plt.close(fig)

    # --- размах температуры на оси в зависимости от a/h ---
    ah = np.linspace(0.02, 2.0, 200)
    sp = np.array([np.ptp(axis_profile(x, 0.4, np.array([0.0, 1.0])))
                   for x in ah])
    asym = 4 / np.pi * np.sin(0.4 * np.pi) / np.i0(np.pi * ah)
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    ax.semilogy(ah, sp, "-", color="k", lw=1.2, label="по формуле ряда")
    ax.semilogy(ah, asym, "--", color="0.45", lw=1.0,
                label=r"главный член: $\frac{4}{\pi}\sin\frac{\pi c}{h}"
                      r"\,/\,I_0\!\left(\frac{\pi a}{h}\right)$")
    am = params["amp"]
    ax.semilogy([x[0] for x in am], [x[3] for x in am], "o", ms=4.5,
                mfc="white", mec="k", label="МКР")
    ax.set_xlabel(r"$a/h$")
    ax.set_ylabel(r"$[T(0,h)-T(0,0)]/T_0$")
    ax.set_xlim(0, 2)
    ax.set_ylim(1e-3, 2)
    ax.yaxis.set_major_formatter(FuncFormatter(sci))
    ax.xaxis.set_major_formatter(cf_fmt)
    ax.legend(loc="lower left", fontsize=10, frameon=False)
    ax.grid(lw=0.3, which="both", alpha=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_param_amp.pdf")
    plt.close(fig)

    # --- профили на оси при разных c/h ---
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for ch, st in ((0.2, ":"), (0.4, "--"), (0.5, "-"), (0.8, "-.")):
        ax.plot(zeta, axis_profile(0.5, ch, zeta), ls=st, color="k", lw=1.1,
                label=f"$c/h={ch:g}$".replace(".", "{,}"))
    ax.set_xlabel(r"$z/h$")
    ax.set_ylabel(r"$T(0,z)/T_0$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    ax.grid(lw=0.3)
    comma(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_param_ch.pdf")
    plt.close(fig)
    say("\nрисунки сохранены в " + str(FIG))


if __name__ == "__main__":
    iters, scan = stage3()
    rows, jump_rows, smooth = stage4_compare()
    params = stage4_params()
    figures(iters, scan, rows, smooth, params)
    OUT.write_text("\n".join(LOG) + "\n", encoding="utf-8")
