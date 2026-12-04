"""Tablas, verificacion de factibilidad, pruebas estadisticas y figuras a partir de resultados/*.json.
Uso: python analisis.py
Genera en resultados/: tabla_resumen.csv, pruebas.csv, carteras.csv, carteras_detalle.txt,
restricciones.csv, salida_analisis.txt y fig1_convergencia.png, fig2_brecha.png, fig3_restricciones.png"""
import sys, json
from pathlib import Path
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, wilcoxon
from instancia import Instancia
import heuristicas as H

RES = RAIZ / "resultados"
ALGS = ["LS", "LS-MI", "VNS", "VNS-G", "VNS-L"]
COL = {"LS": "#999999", "LS-MI": "#d98c1f", "VNS": "#1f6fb5", "VNS-G": "#8e6bbf", "VNS-L": "#2a9d4b"}
PRES = {"C1": 1500, "C2": 3000}
INSTS = ("C1", "C2")
salida = []


def out(texto=""):
    """Imprime y guarda la linea para resultados/salida_analisis.txt."""
    print(texto)
    salida.append(str(texto))


def cargar(nombre):
    with open(RES / nombre, encoding="utf-8") as f:
        return json.load(f)


ex = cargar("exacto.json")
R = {(n, a): cargar(f"{n}_{a}.json") for n in INSTS for a in ALGS}
inst = {n: Instancia(n) for n in INSTS}
OPT = {n: int(round(ex[n]["completo"]["obj"])) for n in INSTS}

# ---------------------------------------------------------------- 1. verificacion de TODAS las soluciones
out("1) Verificacion independiente (inst.verificar) de todas las soluciones guardadas")
for n in INSTS:
    x = np.zeros(inst[n].n, bool); x[ex[n]["completo"]["proyectos"]] = True
    ok, *_ = inst[n].verificar(x)
    assert ok and int(x @ inst[n].v) == OPT[n]
    total, malas = 0, 0
    for a in ALGS:
        for r in R[n, a]:
            x = np.zeros(inst[n].n, bool); x[r["proyectos"]] = True
            ok, *_ = inst[n].verificar(x)
            total += 1
            malas += (not ok) or int(x @ inst[n].v) != int(r["valor"])
    out(f"   {n}: optimo HiGHS factible; {total} soluciones heuristicas verificadas, infactibles o con valor erroneo: {malas}")
    assert malas == 0

# ---------------------------------------------------------------- 2. tabla resumen
filas = []
for n in INSTS:
    opt, c = OPT[n], ex[n]["completo"]
    filas.append(dict(Instancia=n, Metodo="HiGHS (exacto)", Mejor=opt, Promedio=float(opt), Desv=0.0, Peor=opt,
                      Gap_medio_pct=0.0, Gap_mejor_pct=0.0, Veces_optimo=1, Tiempo_s=round(c["tiempo"], 3),
                      Barridos=None))
    for a in ALGS:
        v = np.array([r["valor"] for r in R[n, a]]); t = np.array([r["tiempo"] for r in R[n, a]])
        gap = 100 * (opt - v) / opt
        filas.append(dict(Instancia=n, Metodo=a, Mejor=int(v.max()), Promedio=round(v.mean(), 2),
                          Desv=round(v.std(ddof=1), 2), Peor=int(v.min()), Gap_medio_pct=round(gap.mean(), 3),
                          Gap_mejor_pct=round(gap.min(), 3), Veces_optimo=int((v == opt).sum()),
                          Tiempo_s=round(t.mean(), 3), Barridos=round(np.mean([r["barridos"] for r in R[n, a]]))))
T = pd.DataFrame(filas)
T.to_csv(RES / "tabla_resumen.csv", index=False)
out("\n2) Resumen de 20 ejecuciones por metodo (semillas 0..19); brecha respecto del optimo certificado")
out(T.to_string(index=False))
for n in INSTS:
    c = ex[n]["completo"]
    cota_txt = f"{c['cota']:.2f}" if c.get("cota") is not None else "N/A"
    gap_txt = f"{c['gap']:.4f}" if c.get("gap") is not None else "N/A"
    out(f"   {n}: HiGHS optimo={c['optimo']} valor={OPT[n]} cota dual={cota_txt} brecha MIP={gap_txt}")

# ---------------------------------------------------------------- 3. pruebas estadisticas
PARES = [("LS", "VNS"), ("LS-MI", "VNS"), ("VNS", "VNS-G"), ("VNS", "VNS-L"), ("LS-MI", "VNS-L")]
pr = []
for n in INSTS:
    for a, b in PARES:
        x = np.array([r["valor"] for r in R[n, a]]); y = np.array([r["valor"] for r in R[n, b]])
        p_mw = mannwhitneyu(x, y, alternative="two-sided").pvalue
        p_w = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
        pr.append(dict(Instancia=n, Comparacion=f"{a} vs {b}", Dif_media=round(y.mean() - x.mean(), 2),
                       Gana_b=int((y > x).sum()), Empata=int((y == x).sum()), Gana_a=int((y < x).sum()),
                       p_MannWhitney=float(f"{p_mw:.2e}"), p_Wilcoxon_pareado=float(f"{p_w:.2e}")))
P = pd.DataFrame(pr)
P.to_csv(RES / "pruebas.csv", index=False)
out("\n3) Pruebas bilaterales sobre el valor final (Mann-Whitney: muestras independientes;")
out("   Wilcoxon: pareado por semilla). Dif_media = media(b) - media(a); Gana_b = semillas donde b > a")
out(P.to_string(index=False))

# ---------------------------------------------------------------- 4. VNS-L a igual tiempo de reloj que VNS
out("\n4) Control de esfuerzo: valor de VNS-L truncado al tiempo medio de VNS en cada instancia")
for n in INSTS:
    tv = np.mean([r["tiempo"] for r in R[n, "VNS"]])
    trunc = [max(p[2] for p in r["traza"] if p[1] <= tv) for r in R[n, "VNS-L"]]
    vv = [r["valor"] for r in R[n, "VNS"]]
    out(f"   {n}: tiempo medio VNS {tv:.3f}s | VNS prom {np.mean(vv):.2f} | VNS-L truncado prom {np.mean(trunc):.2f} "
        f"(brecha {100 * (OPT[n] - np.mean(trunc)) / OPT[n]:.3f}%) | Wilcoxon p = {wilcoxon(vv, trunc).pvalue:.2e}")

# ---------------------------------------------------------------- 5. mejores carteras: beneficio, consumo y holgura
cart, detalle = [], []
for n in INSTS:
    I = inst[n]
    candidatos = [("HiGHS (exacto)", ex[n]["completo"]["proyectos"], "-")]
    for a in ALGS:
        m = max(R[n, a], key=lambda r: r["valor"])
        candidatos.append((a, m["proyectos"], m["semilla"]))
    for nombre, proys, sem in candidatos:
        x = np.zeros(I.n, bool); x[proys] = True
        ok, uso, vd, vi = I.verificar(x)
        fila = dict(Instancia=n, Metodo=nombre, Semilla=sem, Beneficio=int(x @ I.v), N_proyectos=int(x.sum()),
                    Factible=ok, Viol_dep=len(vd), Viol_inc=len(vi),
                    Dep_activas=sum(1 for i, j in I.dep if x[i]), Coinciden_con_optimo=len(set(proys) & set(ex[n]["completo"]["proyectos"])))
        for r, nm in enumerate(I.recursos):
            fila[f"Uso_{nm}"] = int(uso[r]); fila[f"Holgura_{nm}"] = int(I.B[r] - uso[r])
        cart.append(fila)
        detalle.append(f"{n} {nombre} (semilla {sem}): beneficio {int(x @ I.v)}, proyectos {sorted(proys)}")
C = pd.DataFrame(cart)
C.to_csv(RES / "carteras.csv", index=False)
(RES / "carteras_detalle.txt").write_text("\n".join(detalle) + "\n", encoding="utf-8")
out("\n5) Mejor cartera de cada metodo: beneficio, consumo y holgura por recurso (B = disponibilidad)")
for n in INSTS:
    out(f"   {n}: B = {inst[n].B.astype(int).tolist()} (Inversion, Horas, Capacidad)")
out(C.to_string(index=False))

# ---------------------------------------------------------------- 6. influencia de las restricciones
ESC = [("completo", "Modelo completo"), ("sin_incompatibilidades", "Sin incompatibilidades"),
       ("sin_dependencias", "Sin dependencias"), ("sin_ambas", "Sin dependencias ni incompat."),
       ("solo_inversion", "Solo recurso inversion (+ logicas)"), ("solo_horas", "Solo recurso horas (+ logicas)"),
       ("solo_capacidad", "Solo recurso capacidad (+ logicas)"), ("sin_recursos", "Sin recursos (solo logicas)")]
rs = []
for n in INSTS:
    for k, et in ESC:
        o = ex[n][k]["obj"]
        rs.append(dict(Instancia=n, Escenario=et, Beneficio_optimo=int(round(o)), Optimo_certificado=ex[n][k]["optimo"],
                       Aumento_vs_completo=int(round(o)) - OPT[n], Aumento_pct=round(100 * (o - OPT[n]) / OPT[n], 2)))
RS = pd.DataFrame(rs)
RS.to_csv(RES / "restricciones.csv", index=False)
out("\n6) Influencia de las restricciones (se elimina una familia y se re-optimiza con HiGHS)")
out(RS.to_string(index=False))
for n in INSTS:
    lam = H.multiplicadores_lagrange(inst[n])
    out(f"   {n}: precios sombra LP completo {np.round(ex[n]['relajacion_lineal']['precios_sombra'], 3).tolist()} "
        f"| cota LP {ex[n]['relajacion_lineal']['obj']:.1f} | lambda lagrangiano (usado por VNS-L) {np.round(lam, 3).tolist()}")

# ---------------------------------------------------------------- figuras
def curva(res, malla):
    """Mejor valor hallado hasta cada punto de la malla de barridos (una fila por ejecucion)."""
    out_ = []
    for r in res:
        b = np.array([p[0] for p in r["traza"]]); v = np.array([p[2] for p in r["traza"]])
        idx = np.searchsorted(b, malla, side="right") - 1
        out_.append(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))
    return np.array(out_)


fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, n in enumerate(INSTS):
    opt = OPT[n]
    malla = np.unique(np.round(np.geomspace(1, PRES[n], 250)).astype(int))
    for a in ("LS-MI", "VNS", "VNS-G", "VNS-L"):
        g = 100 * (opt - curva(R[n, a], malla)) / opt
        m, s = np.nanmean(g, 0), np.nanstd(g, 0)
        ax[k].plot(malla, m, color=COL[a], label=a, lw=1.4)
        ax[k].fill_between(malla, np.maximum(m - s, 0), m + s, color=COL[a], alpha=0.12)
    gls = 100 * (opt - np.mean([r["valor"] for r in R[n, "LS"]])) / opt
    bls = np.mean([r["barridos"] for r in R[n, "LS"]])
    ax[k].axhline(gls, color=COL["LS"], ls="--", lw=1, label=f"LS (final, {bls:.0f} barridos)")
    ax[k].set_xscale("log"); ax[k].set_xlim(5 if n == "C1" else 20, PRES[n]); ax[k].set_ylim(0, 1.3 * gls)
    ax[k].set_title(f"Convergencia promedio, {n} (20 ejecuciones)", fontsize=10)
    ax[k].set_xlabel("Barridos de vecindario (escala log)"); ax[k].set_ylabel("Brecha al óptimo (%)"); ax[k].grid(alpha=.3)
    ax[k].legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(RES / "fig1_convergencia.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for k, n in enumerate(INSTS):
    data = [100 * (OPT[n] - np.array([r["valor"] for r in R[n, a]])) / OPT[n] for a in ALGS]
    bp = ax[k].boxplot(data, tick_labels=ALGS, patch_artist=True)
    for p, a in zip(bp["boxes"], ALGS):
        p.set_facecolor(COL[a]); p.set_alpha(.6)
    ax[k].set_title(f"Brecha final al óptimo, {n} (20 ejecuciones)", fontsize=10)
    ax[k].set_ylabel("Brecha (%)"); ax[k].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(RES / "fig2_brecha.png", dpi=200); plt.close()

etq_fig = [("sin_recursos", "Sin recursos"), ("solo_capacidad", "Solo capacidad"), ("solo_horas", "Solo horas"),
           ("solo_inversion", "Solo inversión"), ("sin_ambas", "Sin dep. ni incomp."), ("sin_dependencias", "Sin dependencias"),
           ("sin_incompatibilidades", "Sin incompatib."), ("completo", "Modelo completo")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for k, n in enumerate(INSTS):
    vals = [ex[n][c]["obj"] for c, _ in etq_fig]
    ax[k].barh([e for _, e in etq_fig], vals, color=["#bbb"] * 4 + ["#7aa6d6"] * 3 + ["#1f6fb5"])
    for yy, vv in enumerate(vals):
        etq_v = f" {vv:.0f} (base)" if yy == len(vals) - 1 else f" {vv:.0f} (+{100 * (vv - OPT[n]) / OPT[n]:.1f}%)"
        ax[k].text(vv, yy, etq_v, va="center", fontsize=7)
    ax[k].set_title(f"Beneficio óptimo al relajar restricciones, {n}", fontsize=9)
    ax[k].set_xlim(0, max(vals) * 1.45); ax[k].set_xlabel("Beneficio óptimo")
plt.tight_layout(); plt.savefig(RES / "fig3_restricciones.png", dpi=200); plt.close()

(RES / "salida_analisis.txt").write_text("\n".join(salida) + "\n", encoding="utf-8")
