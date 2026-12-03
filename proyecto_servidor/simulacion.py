"""
Simulacion de la carga de un servidor web: proceso de difusion + Monte Carlo.

lambda(t) = m(t) * exp(X(t)),   dX = -theta X dt + sigma dB,   X0 ~ N(0, sigma^2/(2 theta))
m(t) = 8 + 17 exp(-((t-180)/120)^2)

Ejecucion:  python simulacion.py
Muestra las figuras en pantalla (SIN_PANTALLA=1 para solo guardarlas).
Genera: fig_trayectorias.pdf, fig_loglog.pdf, tabla_saturacion.tex, resultados.json
"""
import json
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.stats import norm

# ----------------------------------------------------------------- parametros
SEED = 2026
THETA, SIGMA = 1 / 60, 0.04
T_FIN, DT = 600.0, 0.1
N_STEPS = int(round(T_FIN / DT))            # 6000 pasos -> 6001 instantes
T = np.linspace(0.0, T_FIN, N_STEPS + 1)
VAR_EST = SIGMA**2 / (2 * THETA)            # varianza estacionaria teorica
CAP_REPLICA = 8.0                           # 80 % de 10 peticiones/s
Z = 1.96

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------------ funciones
def m(t):
    """Curva base determinista de peticiones por segundo."""
    return 8 + 17 * np.exp(-(((t - 180) / 120) ** 2))


def simular_ou(n_tray, rng, guardar=True):
    """Euler-Maruyama: X_{k+1} = (1 - theta dt) X_k + sigma sqrt(dt) Z_k.
    Si guardar=False solo se devuelve X(T) (ahorra memoria)."""
    x = rng.normal(0.0, np.sqrt(VAR_EST), size=n_tray)       # X0 estacionario
    a, b = 1 - THETA * DT, SIGMA * np.sqrt(DT)
    if guardar:
        X = np.empty((n_tray, N_STEPS + 1))
        X[:, 0] = x
        for k in range(N_STEPS):
            x = a * x + b * rng.standard_normal(n_tray)
            X[:, k + 1] = x
        return X
    for _ in range(N_STEPS):
        x = a * x + b * rng.standard_normal(n_tray)
    return x


def wilson(p_hat, n, z=Z):
    """Intervalo de Wilson para una proporcion."""
    den = 1 + z**2 / n
    centro = (p_hat + z**2 / (2 * n)) / den
    mitad = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / den
    return centro - mitad, centro + mitad


def ic_media(x, z=Z):
    """Media muestral e IC normal al 95 %."""
    mu, s = x.mean(), x.std(ddof=1)
    h = z * s / np.sqrt(len(x))
    return mu, mu - h, mu + h


# ===================================================== 1. verificacion varianza
N = 1000
X = simular_ou(N, rng)
res = {"semilla": SEED, "var_teorica": VAR_EST, "N": N}
res["varianza"] = {}
for t0 in (300, 600):
    k = int(round(t0 / DT))
    v = X[:, k].var(ddof=1)
    res["varianza"][str(t0)] = {"var_muestral": v, "err_rel": abs(v - VAR_EST) / VAR_EST}
res["varianza"]["orden_esperado_sqrt_2_sobre_N"] = float(np.sqrt(2 / N))

# ============================================== 2. grafica de trayectorias
LAM = m(T)[None, :] * np.exp(X)
fig, ax = plt.subplots(figsize=(6.2, 2.7))
for i in range(5):
    ax.plot(T, LAM[i], lw=0.7, alpha=0.85, label=f"$\\lambda(t)$, trayectoria {i+1}" if i == 0 else None)
ax.plot(T, m(T), "k--", lw=1.4, label="curva base $m(t)$")
ax.set_xlabel("tiempo $t$ (s)")
ax.set_ylabel("tasa de peticiones (peticiones/s)")
ax.legend(fontsize=7, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig_trayectorias.pdf")

# =========================================== 3. validacion Monte Carlo log-log
N_MAX = 10**5
x600 = simular_ou(N_MAX, rng, guardar=False)
p_exacto = 1 - norm.cdf(0.2 / np.sqrt(VAR_EST))
Ns = [10, 10**2, 10**3, 10**4, 10**5]
val = []
for n in Ns:
    ph = np.mean(x600[:n] > 0.2)
    lo, hi = wilson(ph, n)
    val.append({"N": n, "p_hat": ph, "lo": lo, "hi": hi,
                "err_abs": abs(ph - p_exacto), "semiancho": (hi - lo) / 2,
                "p_dentro": bool(lo <= p_exacto <= hi)})
res["validacion"] = {"p_exacto": p_exacto, "filas": val}
pend_semi = np.polyfit(np.log(Ns), np.log([v["semiancho"] for v in val]), 1)[0]
pend_err = np.polyfit(np.log(Ns), np.log([max(v["err_abs"], 1e-12) for v in val]), 1)[0]
res["validacion"]["pendiente_semiancho"] = pend_semi
res["validacion"]["pendiente_error"] = pend_err

fig, ax = plt.subplots(figsize=(4.6, 2.7))
ax.loglog(Ns, [max(v["err_abs"], 1e-6) for v in val], "o-", label="error absoluto $|\\hat p_N-p|$")
ax.loglog(Ns, [v["semiancho"] for v in val], "s-", label="semiamplitud IC de Wilson")
ref = val[0]["semiancho"] * np.sqrt(Ns[0]) / np.sqrt(Ns)
ax.loglog(Ns, ref, "k--", label="referencia $\\propto 1/\\sqrt{N}$")
ax.set_xlabel("número de simulaciones $N$")
ax.set_ylabel("error / semiamplitud (adimensional)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("fig_loglog.pdf")

# ============================================== 4. saturacion para c = 2..7
filas = []
for c in range(2, 8):
    umbral = CAP_REPLICA * c
    sat = LAM > umbral
    hubo = sat.any(axis=1)
    tiempo = sat.sum(axis=1) * DT                                  # s
    exceso = np.trapezoid(np.maximum(LAM - umbral, 0.0), T, axis=1)  # peticiones
    ph = hubo.mean()
    lo, hi = wilson(ph, N)
    mt, mt_lo, mt_hi = ic_media(tiempo)
    me, me_lo, me_hi = ic_media(exceso)
    filas.append({"c": c, "umbral": umbral, "p_hat": ph, "w_lo": lo, "w_hi": hi,
                  "t_sat": mt, "t_lo": mt_lo, "t_hi": mt_hi,
                  "exc": me, "e_lo": me_lo, "e_hi": me_hi})
res["saturacion"] = filas

c_est = next((f["c"] for f in filas if f["w_hi"] < 0.05), None)
pico = m(T).max()
c_det = int(np.floor(pico / CAP_REPLICA) + 1)      # menor c con 8c > pico
res["decision"] = {"c_estocastico": c_est, "c_determinista": c_det, "pico_m": pico}

# contraste analitico: probabilidad de superar el umbral en UN solo instante (marginal N(0, VAR_EST))
sd = np.sqrt(VAR_EST)
res["marginal_en_pico"] = {c: float(1 - norm.cdf(np.log(8 * c / pico) / sd)) for c in range(4, 8)}

# tabla LaTeX
with open("tabla_saturacion.tex", "w") as f:
    f.write("\\begin{tabular}{c c c c c}\n\\hline\n")
    f.write("$c$ & $\\hat p$ [Wilson 95\\%] & Tiempo sat. (s) & Exceso (pet.) & Umbral $8c$\\\\\n\\hline\n")
    for r in filas:
        f.write(f"{r['c']} & {r['p_hat']:.3f} [{r['w_lo']:.3f}, {r['w_hi']:.3f}] & "
                f"{r['t_sat']:.2f} [{max(r['t_lo'],0):.2f}, {r['t_hi']:.2f}] & "
                f"{r['exc']:.2f} [{max(r['e_lo'],0):.2f}, {r['e_hi']:.2f}] & {r['umbral']:.0f}\\\\\n")
    f.write("\\hline\n\\end{tabular}\n")


def conv(o):
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, list):
        return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


with open("resultados.json", "w") as f:
    json.dump(conv(res), f, indent=2)

# ------------------------------------------------------------ salida en consola
print(f"Varianza teorica sigma^2/(2 theta) = {VAR_EST:.6f}")
for t0, d in res["varianza"].items():
    if t0.isdigit():
        print(f"  t={t0}: var muestral={d['var_muestral']:.6f}  err rel={d['err_rel']:.4f}")
print(f"  orden esperado sqrt(2/N) = {np.sqrt(2/N):.4f}")
print(f"\nP exacta P(X>0.2) = {p_exacto:.6f}")
for v in val:
    print(f"  N={v['N']:>6}  p_hat={v['p_hat']:.5f}  IC=[{v['lo']:.5f},{v['hi']:.5f}]  "
          f"err={v['err_abs']:.5f}  semi={v['semiancho']:.5f}  p dentro={v['p_dentro']}")
print(f"  pendiente semiamplitud = {pend_semi:.3f} ; pendiente error = {pend_err:.3f}")
print("\nSaturacion:")
for r in filas:
    print(f"  c={r['c']}  p={r['p_hat']:.3f} [{r['w_lo']:.3f},{r['w_hi']:.3f}]  "
          f"t={r['t_sat']:.2f} [{r['t_lo']:.2f},{r['t_hi']:.2f}]  "
          f"exc={r['exc']:.2f} [{r['e_lo']:.2f},{r['e_hi']:.2f}]")
print("\nP(lambda(180)>8c) en un solo instante (marginal):",{c: round(v, 4) for c, v in res["marginal_en_pico"].items()})
print(f"\nc recomendado (estocastico) = {c_est};  c determinista = {c_det} (pico {pico:.1f})")

if os.environ.get("SIN_PANTALLA") != "1":
    plt.show()
