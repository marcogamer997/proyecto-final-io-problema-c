"""Corre las 20 ejecuciones de un algoritmo en una instancia y guarda resultados/<inst>_<alg>.json.
Uso:  python run_experimentos.py C1 VNS      (algoritmos: LS, LS-MI, VNS, VNS-G, VNS-L)
      python run_experimentos.py todo        (las 10 combinaciones, en secuencia, para no
                                              distorsionar los tiempos de reloj)"""
import sys, json
from pathlib import Path
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
from instancia import Instancia
import heuristicas as H

PRESUPUESTO = {"C1": 1500, "C2": 3000}   # barridos de vecindario por ejecucion (LS: termina solo)
KMAX, GAMMA = 3, 1.0                       # elegidos con semillas piloto 1000-1009 (run_piloto.py)
SEMILLAS = range(20)                       # 20 ejecuciones por algoritmo e instancia (semillas 0..19)
ALGORITMOS = ("LS", "LS-MI", "VNS", "VNS-G", "VNS-L")
SALIDA = RAIZ / "resultados"


def funcion(inst, alg, bud):
    return {"LS": lambda s: H.local_search(inst, s),
            "LS-MI": lambda s: H.local_search_multiinicio(inst, s, bud),
            "VNS": lambda s: H.vns(inst, s, bud, KMAX),
            "VNS-G": lambda s: H.vns(inst, s, bud, KMAX, guiado=True, gamma=GAMMA),
            "VNS-L": lambda s: H.vns(inst, s, bud, KMAX, lagrange=True)}[alg]


def correr(nombre, alg):
    inst, bud = Instancia(nombre), PRESUPUESTO[nombre]
    f = funcion(inst, alg, bud)
    res = [f(s) for s in SEMILLAS]          # cada resultado ya paso inst.verificar (assert interno)
    SALIDA.mkdir(exist_ok=True)
    with open(SALIDA / f"{nombre}_{alg}.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    v = [r["valor"] for r in res]
    print(nombre, alg, "mejor", max(v), "prom %.2f" % (sum(v) / len(v)),
          "t prom %.3fs" % (sum(r["tiempo"] for r in res) / len(res)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "todo":
        for n in ("C1", "C2"):
            for a in ALGORITMOS:
                correr(n, a)
    elif len(sys.argv) == 3:
        correr(sys.argv[1], sys.argv[2])
    else:
        print(__doc__)
