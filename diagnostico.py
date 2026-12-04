"""Diagnostico de la agitacion de VNS, VNS-G y VNS-L (semillas 500-504, mismos presupuestos y kmax
que los experimentos finales): caida de beneficio tras agitar, frecuencia con que el descenso
vuelve exactamente a la cartera de partida, intentos exitosos y barridos por intento.
Uso: python diagnostico.py   ->  resultados/diagnostico.txt"""
import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import numpy as np
from instancia import Instancia
import heuristicas as H

PRESUPUESTO = {"C1": 1500, "C2": 3000}      # igual que run_experimentos.py
KMAX, SEMILLAS = 3, range(500, 505)

lineas = []
for nom in ("C1", "C2"):
    inst = Instancia(nom)
    lam = H.multiplicadores_lagrange(inst)
    for modo in ("VNS", "VNS-G", "VNS-L"):
        caida, vuelve, mejora, barr_iter, n_it, finales = [], 0, 0, [], 0, []
        for s in SEMILLAS:
            rng = np.random.default_rng(s)
            ctr = H.Contador(inst, PRESUPUESTO[nom])
            x = H.busqueda_local(inst, H.construir_aleatoria(inst, rng), rng, ctr)
            fx = x @ inst.v
            while not ctr.agotado():
                k = 1
                while k <= KMAX and not ctr.agotado():
                    if modo == "VNS-L":
                        y = H.agitar_lagrange(inst, x, k, rng, lam)
                    else:
                        y = H.agitar(inst, x, k, rng, guiado=(modo == "VNS-G"))
                    fy0 = y @ inst.v
                    b0 = ctr.barridos
                    y = H.busqueda_local(inst, y, rng, ctr)
                    fy = y @ inst.v
                    caida.append(fx - fy0); barr_iter.append(ctr.barridos - b0); n_it += 1
                    vuelve += bool((y == x).all())
                    if fy > fx + H.EPS:
                        x, fx, k = y, fy, 1
                        mejora += 1
                    else:
                        k += 1
            finales.append(fx)
        lineas.append(f"{nom} {modo:5s}: caida media tras agitar {np.mean(caida):6.1f} | vuelve a la misma cartera "
                      f"{100 * vuelve / n_it:4.1f}% | mejoras {mejora} de {n_it} intentos | barridos por intento "
                      f"{np.mean(barr_iter):.1f} | valor final medio {np.mean(finales):.1f}")
        print(lineas[-1], flush=True)

(RAIZ / "resultados").mkdir(exist_ok=True)
(RAIZ / "resultados" / "diagnostico.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
