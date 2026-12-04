"""Calibracion piloto de parametros con semillas 1000-1009 (distintas de las finales 0..19).
Evalua kmax para VNS y VNS-L, gamma para VNS-G y una ablacion de la memoria tabu de VNS-L.
Uso: python run_piloto.py   ->  resultados/piloto.csv y resultados/piloto.txt"""
import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# Evitar contencion de hilos BLAS/OpenMP al ejecutar procesos en paralelo
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import pandas as pd

SEMILLAS_PILOTO = range(1000, 1010)
PRESUPUESTO = {"C1": 1500, "C2": 3000}
CONFIGS = [("VNS", dict(kmax=2)), ("VNS", dict(kmax=3)), ("VNS", dict(kmax=5)),
           ("VNS-G", dict(kmax=3, guiado=True, gamma=0.5)), ("VNS-G", dict(kmax=3, guiado=True, gamma=1.0)),
           ("VNS-G", dict(kmax=3, guiado=True, gamma=2.0)),
           ("VNS-L", dict(kmax=2, lagrange=True)), ("VNS-L", dict(kmax=3, lagrange=True)),
           ("VNS-L", dict(kmax=5, lagrange=True)), ("VNS-L sin tabu", dict(kmax=3, lagrange=True, tabu=False))]

_CACHE_INST = {}


def _obtener_instancia(nom):
    """Carga cada instancia una sola vez por proceso worker."""
    if nom not in _CACHE_INST:
        from instancia import Instancia
        _CACHE_INST[nom] = Instancia(nom)
    return _CACHE_INST[nom]


def tarea(args):
    nom, alg, kw, s = args
    import heuristicas as H
    inst = _obtener_instancia(nom)
    r = H.vns(inst, s, PRESUPUESTO[nom], **kw)
    etq = str({k: v for k, v in kw.items() if k in ("kmax", "gamma", "tabu")})
    return nom, alg, etq, s, r["valor"], r["tiempo"]


if __name__ == "__main__":
    trabajos = [(n, a, kw, s) for n in ("C1", "C2") for a, kw in CONFIGS for s in SEMILLAS_PILOTO]
    n_workers = min(4, os.cpu_count() or 2)
    filas = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, fila in enumerate(ex.map(tarea, trabajos), 1):
            filas.append(fila)
            if idx % 20 == 0 or idx == len(trabajos):
                print(f"Progreso piloto: {idx}/{len(trabajos)}", flush=True)
    df = pd.DataFrame(filas, columns=["Instancia", "Algoritmo", "Parametros", "Semilla", "Valor", "Tiempo_s"])
    res = (df.groupby(["Instancia", "Algoritmo", "Parametros"], sort=False)
             .agg(Promedio=("Valor", "mean"), Desv=("Valor", "std"), Mejor=("Valor", "max"),
                  Peor=("Valor", "min")).round(2).reset_index())
    (RAIZ / "resultados").mkdir(exist_ok=True)
    res.to_csv(RAIZ / "resultados" / "piloto.csv", index=False)
    texto = ("Calibracion piloto (semillas 1000-1009; tiempos no comparables: ejecucion en paralelo)\n"
             + res.to_string(index=False))
    (RAIZ / "resultados" / "piloto.txt").write_text(texto, encoding="utf-8")
    print(texto)
