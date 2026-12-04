"""Local Search, VNS y variantes de VNS para el Problema C (codigo propio, solo NumPy).

Algoritmos:
  LS     busqueda local de mejor mejora desde una solucion aleatoria (un solo descenso)
  LS-MI  LS reiniciado (multi-inicio) hasta agotar el presupuesto (referencia de igual esfuerzo)
  VNS    VNS basico: agitacion aleatoria en N_k (sacar k proyectos y rellenar al azar) + LS
  VNS-G  intento previo de mejora: agitacion sesgada por eficiencia con pesos iguales (no mejoro)
  VNS-L  mejora propuesta: agitacion de "ruina y reconstruccion lagrangiana"; se sacan k proyectos
         al azar, se prohibe reingresarlos en esa agitacion (memoria tabu de corto plazo) y se
         rellena de forma voraz por beneficio / (lambda . consumo) del cierre de dependencias,
         con lambda = multiplicadores lagrangianos de los recursos (subgradiente propio).

Representacion: vector binario x (bool, largo n), x[i] = True si el proyecto i esta en la cartera.
Presupuesto computacional comun: numero maximo de "barridos" del vecindario completo (1 barrido =
evaluar todos los movimientos agregar/intercambiar). El tiempo de reloj se registra aparte.
Nota: si un "agregar" y un "intercambiar" empatan exactamente en mejora, se prefiere agregar
(regla deliberada: conserva la cartera actual); los empates dentro de cada tipo se rompen al azar.
"""
import time
import numpy as np

EPS = 0.5  # beneficios enteros: una mejora real es >= 1


class Contador:
    """Cuenta barridos y guarda la mejor solucion hallada (traza de convergencia)."""
    def __init__(self, inst, max_barridos):
        self.inst, self.max = inst, max_barridos
        self.barridos = 0
        self.t0 = time.perf_counter()
        self.mejor, self.mejor_x = -1.0, None
        self.traza = []                      # (barridos, segundos, mejor valor)

    def registrar(self, x):
        val = float(x @ self.inst.v)
        if val > self.mejor:
            self.mejor, self.mejor_x = val, x.copy()
            self.traza.append((self.barridos, time.perf_counter() - self.t0, val))

    def agotado(self):
        return self.barridos >= self.max


# ------------------------------------------------------------------ solucion inicial
def construir_aleatoria(inst, rng):
    """Orden aleatorio de proyectos; se agrega cada uno (con sus requeridos) si es factible."""
    n = inst.n
    x = np.zeros(n, bool)
    uso = np.zeros(3)
    conf = np.zeros(n)                       # conf = I @ x, se actualiza incrementalmente
    for j in rng.permutation(n):
        if x[j] or inst.autoconf[j]:
            continue
        nuevo = inst.R[j] & ~x
        u = uso + inst.A[nuevo].sum(0)
        if (u > inst.B).any() or conf[nuevo].sum() > 0:
            continue
        x |= nuevo
        uso = u
        conf += inst.I[:, nuevo].sum(1)
    return x


# ------------------------------------------------------------------ vecindario
def mejor_movimiento(inst, x, rng):
    """Evalua en bloque TODO el vecindario (agregar proyecto + intercambiar 1 por 1, con cierres de
    dependencias) y devuelve el movimiento de mayor mejora, o None si x es optimo local."""
    xf = x.astype(float)
    nx = ~x
    uso = xf @ inst.A
    new = inst.Rf * nx                       # fila j: proyectos que habria que agregar para elegir j
    add_res, add_val = new @ inst.A, new @ inst.v
    confx = new @ (inst.I @ xf)              # choques de lo agregado con la cartera actual
    ok_base = nx & ~inst.autoconf

    mejor, cand = EPS, []
    # (a) agregar j
    ok_add = ok_base & (confx == 0) & ((uso + add_res) <= inst.B).all(1)
    if ok_add.any():
        d = np.where(ok_add, add_val, -np.inf)
        m = d.max()
        if m > mejor:
            mejor, cand = m, [("add", j, -1) for j in np.flatnonzero(d == m)]
    # (b) intercambio: sale i (con sus dependientes) y entra j (con sus requeridos)
    sel = np.flatnonzero(x)
    if sel.size:
        Rem = inst.Df[sel] * xf              # fila k: proyectos que salen si se quita sel[k]
        rem_res, rem_val = Rem @ inst.A, Rem @ inst.v
        resuelto = new @ (inst.I @ Rem.T)    # choques que desaparecen al sacar Rem
        ok = (ok_base[:, None]
              & ((uso - rem_res)[None, :, :] + add_res[:, None, :] <= inst.B).all(2)
              & ((confx[:, None] - resuelto) == 0)
              & ~inst.D[sel].T)              # j no debe depender del proyecto que sale
        if ok.any():
            d = np.where(ok, add_val[:, None] - rem_val[None, :], -np.inf)
            m = d.max()
            if m > mejor:
                js, ks = np.nonzero(d == m)
                mejor, cand = m, [("swap", j, sel[k]) for j, k in zip(js, ks)]
    if not cand:
        return None
    return cand[rng.integers(len(cand))]     # desempate aleatorio


def aplicar(inst, x, mov):
    tipo, j, i = mov
    x = x.copy()
    if tipo == "swap":
        x[inst.D[i]] = False                 # sale i y todo lo que depende de i
    x[inst.R[j]] = True                      # entra j y todo lo que requiere
    return x


def busqueda_local(inst, x, rng, ctr):
    """Descenso de mejor mejora sobre agregar + intercambiar. Termina en optimo local
    (o al agotar el presupuesto)."""
    while not ctr.agotado():
        mov = mejor_movimiento(inst, x, rng)
        ctr.barridos += 1
        if mov is None:
            break
        x = aplicar(inst, x, mov)
        ctr.registrar(x)
    return x


# ------------------------------------------------------------------ agitacion (shaking)
def _agregables(inst, x):
    xf = x.astype(float)
    uso = xf @ inst.A
    new = inst.Rf * (~x)
    ok = (~x) & ~inst.autoconf & (new @ (inst.I @ xf) == 0) & ((uso + new @ inst.A) <= inst.B).all(1)
    return np.flatnonzero(ok)


def agitar(inst, x, k, rng, guiado=False, gamma=1.0):
    """Vecindad N_k: se sacan k proyectos de la cartera (con sus dependientes) y luego se agregan
    proyectos factibles hasta que no quepa ninguno.
    Estandar: sale y entra al azar (uniforme).  Guiado (mejora): sale con prob. ~ 1/eficiencia^gamma
    y entra con prob. ~ eficiencia^gamma."""
    x = x.copy()
    for _ in range(k):
        sel = np.flatnonzero(x)
        if sel.size == 0:
            break
        if guiado:
            w = inst.efic[sel] ** (-gamma)
            i = rng.choice(sel, p=w / w.sum())
        else:
            i = rng.choice(sel)
        x[inst.D[i]] = False
    while True:
        cand = _agregables(inst, x)
        if cand.size == 0:
            break
        if guiado:
            w = inst.efic[cand] ** gamma
            j = rng.choice(cand, p=w / w.sum())
        else:
            j = rng.choice(cand)
        x[inst.R[j]] = True
    return x


# ------------------------------------------------------------------ mejora: reconstruccion lagrangiana
def multiplicadores_lagrange(inst, iters=3000):
    """Multiplicadores lambda >= 0 de los 3 recursos por subgradiente proyectado (codigo propio).
    Minimiza la funcion dual L(lambda) = lambda.B + sum_i max(0, v_i - lambda.a_i) de la relajacion
    lagrangiana de las restricciones de recursos (x_i en [0,1]). lambda_r estima el beneficio que se
    pierde por cada unidad consumida del recurso r (equivale al precio sombra de esa relajacion)."""
    A, v, B = inst.A, inst.v, inst.B
    lam = np.full(3, v.sum() / A.sum())       # punto inicial: beneficio medio por unidad consumida
    mejor, mejor_lam = np.inf, lam.copy()
    for t in range(iters):
        red = v - A @ lam                     # beneficio reducido de cada proyecto
        L = lam @ B + np.maximum(0.0, red).sum()
        if L < mejor:
            mejor, mejor_lam = L, lam.copy()
        g = B - A[red > 0].sum(0)             # subgradiente de L en lambda
        nrm = np.linalg.norm(g)
        if nrm == 0:
            break
        lam = np.maximum(0.0, lam - (0.05 * lam.mean() / np.sqrt(t + 1)) * g / nrm)
    return mejor_lam


def _agregables_sin(inst, x, bloq):
    """Proyectos agregables (con su cierre) que no estan bloqueados (bloq[j] = el cierre de j
    contiene algun proyecto prohibido)."""
    xf = x.astype(float)
    uso = xf @ inst.A
    new = inst.Rf * (~x)
    ok = ((~x) & ~inst.autoconf & ~bloq & (new @ (inst.I @ xf) == 0)
          & ((uso + new @ inst.A) <= inst.B).all(1))
    return np.flatnonzero(ok)


def agitar_lagrange(inst, x, k, rng, lam, tabu_activa=True):
    """Vecindad N_k de VNS-L: se sacan k proyectos al azar (con sus dependientes), quedan prohibidos
    durante esta agitacion, y se rellena agregando siempre el proyecto (con sus requeridos) de mayor
    cociente beneficio / (lambda . consumo) hasta que no quepa ninguno.
    tabu_activa=False solo se usa en la calibracion piloto (ablacion de la memoria tabu)."""
    x = x.copy()
    tabu = np.zeros(inst.n, bool)
    for _ in range(k):
        sel = np.flatnonzero(x)
        if sel.size == 0:
            break
        i = rng.choice(sel)
        sale = inst.D[i] & x
        x[sale] = False
        if tabu_activa:
            tabu |= sale
    costo = inst.A @ lam                      # costo lagrangiano de cada proyecto
    bloq = (inst.Rf @ tabu.astype(float)) > 0 # candidatos cuyo cierre reingresaria un proyecto tabu
    while True:
        cand = _agregables_sin(inst, x, bloq)
        if cand.size == 0:
            break
        new = inst.Rf[cand] * (~x)            # lo que realmente entra con cada candidato
        ratio = (new @ inst.v) / (new @ costo + 1e-12)
        j = cand[np.argmax(ratio)]
        x[inst.R[j]] = True
    return x


# ------------------------------------------------------------------ algoritmos completos
def _resultado(inst, ctr, nombre, semilla):
    ok, uso, vd, vi = inst.verificar(ctr.mejor_x)
    assert ok, f"solucion infactible en {nombre} semilla {semilla}"
    return dict(algoritmo=nombre, semilla=semilla, valor=ctr.mejor, barridos=ctr.barridos,
                tiempo=time.perf_counter() - ctr.t0, traza=ctr.traza,
                proyectos=np.flatnonzero(ctr.mejor_x).tolist())


def local_search(inst, semilla):
    """LS: una sola construccion aleatoria + un descenso hasta optimo local."""
    rng = np.random.default_rng(semilla)
    ctr = Contador(inst, max_barridos=10**9)
    x = construir_aleatoria(inst, rng)
    ctr.registrar(x)
    busqueda_local(inst, x, rng, ctr)
    return _resultado(inst, ctr, "LS", semilla)


def local_search_multiinicio(inst, semilla, max_barridos):
    """Referencia: LS reiniciado desde nuevas soluciones aleatorias hasta agotar el presupuesto."""
    rng = np.random.default_rng(semilla)
    ctr = Contador(inst, max_barridos)
    while not ctr.agotado():
        x = construir_aleatoria(inst, rng)
        ctr.registrar(x)
        busqueda_local(inst, x, rng, ctr)
    return _resultado(inst, ctr, "LS-MI", semilla)


def vns(inst, semilla, max_barridos, kmax=3, guiado=False, gamma=1.0, lagrange=False, tabu=True):
    """VNS basico: agitar en N_k, descenso local, mover si mejora (k=1) o pasar a N_{k+1}.
    guiado=True  -> VNS-G (agitacion sesgada por eficiencia).
    lagrange=True -> VNS-L (agitacion de ruina y reconstruccion lagrangiana; el calculo de lambda
                     se incluye en el tiempo medido de la ejecucion)."""
    rng = np.random.default_rng(semilla)
    ctr = Contador(inst, max_barridos)
    lam = multiplicadores_lagrange(inst) if lagrange else None
    x = construir_aleatoria(inst, rng)
    ctr.registrar(x)
    x = busqueda_local(inst, x, rng, ctr)
    fx = float(x @ inst.v)
    while not ctr.agotado():
        k = 1
        while k <= kmax and not ctr.agotado():
            if lagrange:
                y = agitar_lagrange(inst, x, k, rng, lam, tabu)
            else:
                y = agitar(inst, x, k, rng, guiado, gamma)
            ctr.registrar(y)
            y = busqueda_local(inst, y, rng, ctr)
            fy = float(y @ inst.v)
            if fy > fx + EPS:
                x, fx, k = y, fy, 1
            else:
                k += 1
    nombre = "VNS-L" if lagrange else ("VNS-G" if guiado else "VNS")
    return _resultado(inst, ctr, nombre, semilla)
