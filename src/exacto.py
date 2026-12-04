"""Modelo matematico (programacion lineal entera binaria) resuelto con HiGHS (scipy.optimize.milp).

  max  sum_i v_i x_i
  s.a. sum_i a_ir x_i <= B_r          para cada recurso r (inversion, horas, capacidad)
       x_i <= x_j                      para cada dependencia (i requiere j)
       x_i + x_j <= 1                  para cada incompatibilidad (i, j)
       x_i en {0,1}

El optimizador se usa solo como referencia (optimo certificado y cota dual); las heuristicas
(Local Search y VNS) estan programadas a mano en heuristicas.py.
"""
import time
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix


def construir(inst, dep=True, inc=True, recursos=(0, 1, 2)):
    """Matriz de restricciones M x <= ub. Permite omitir familias para medir su influencia."""
    n = inst.n
    filas = list(recursos)
    nd = len(inst.dep) if dep else 0
    ni = len(inst.inc) if inc else 0
    M = lil_matrix((len(filas) + nd + ni, n))
    ub = []
    for k, r in enumerate(filas):
        M[k, :] = inst.A[:, r]
        ub.append(inst.B[r])
    k = len(filas)
    if dep:
        for i, j in inst.dep:
            M[k, i] += 1
            M[k, j] -= 1
            ub.append(0); k += 1
    if inc:
        for i, j in inst.inc:
            M[k, i] += 1                     # se suma para tolerar un eventual par (i, i)
            M[k, j] += 1
            ub.append(1); k += 1
    return csr_matrix(M), np.array(ub, float)


def resolver(inst, dep=True, inc=True, recursos=(0, 1, 2), entero=True, limite=120):
    """Resuelve el modelo. Devuelve valor, cota dual, brecha MIP, estado y la solucion x.
    optimo=True solo si HiGHS certifica optimalidad (status 0 y brecha nula)."""
    M, ub = construir(inst, dep, inc, recursos)
    t = time.perf_counter()
    res = milp(-inst.v, constraints=LinearConstraint(M, -np.inf, ub),
               integrality=np.ones(inst.n) if entero else np.zeros(inst.n),
               bounds=Bounds(0, 1), options={"time_limit": limite})
    dt = time.perf_counter() - t
    x = None
    if res.x is not None and entero:
        x = np.round(res.x).astype(bool)
        obj = float(x @ inst.v)              # valor exacto (entero), sin ruido de punto flotante
    else:
        obj = -res.fun if res.fun is not None else None
    cota = getattr(res, "mip_dual_bound", None)
    cota = -cota if cota is not None else None
    gap = getattr(res, "mip_gap", None)
    return dict(obj=obj, cota=cota, gap=gap, optimo=(res.status == 0), estado=res.message,
                tiempo=dt, x=x)


def precios_sombra(inst):
    """Valor dual (beneficio por unidad extra) de cada recurso en la relajacion lineal."""
    M, ub = construir(inst)
    r = linprog(-inst.v, A_ub=M, b_ub=ub, bounds=(0, 1), method="highs")
    return -r.ineqlin.marginals[:3], -r.fun
