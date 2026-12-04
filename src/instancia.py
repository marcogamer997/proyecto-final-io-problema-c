"""Datos de la instancia, estructuras precalculadas y verificador de factibilidad.

Convenciones (todas las matrices son n x n sobre los proyectos 0..n-1):
  R[i, j] = True  si seleccionar i obliga (directa o transitivamente) a seleccionar j  (incluye i)
  D[i, j] = True  si quitar i obliga a quitar j (j depende de i)                         (D = R.T)
  I[i, j] = 1     si i y j son incompatibles (matriz simetrica)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datos"))
from Leer_instancias_C import leer_instancia  # lector entregado por el curso (sin modificar)


class Instancia:
    def __init__(self, nombre):
        A, v, B, dep, inc = leer_instancia(nombre)
        self.nombre = nombre
        self.A = A.astype(float)          # consumo de cada proyecto (n x 3)
        self.v = v.astype(float)          # beneficio (n)
        self.B = B.astype(float)          # disponibilidad (3)
        self.dep, self.inc = dep, inc     # listas originales de pares
        self.n = n = len(v)
        self.recursos = ["Inversion", "Horas", "Capacidad"]

        # cierre transitivo de las dependencias
        R = np.eye(n, dtype=bool)
        for i, j in dep:
            R[i, j] = True
        while True:
            R2 = R | ((R.astype(np.int32) @ R.astype(np.int32)) > 0)
            if (R2 == R).all():
                break
            R = R2
        self.R, self.Rf = R, R.astype(float)
        self.D = R.T.copy()
        self.Df = self.D.astype(float)

        I = np.zeros((n, n))
        for i, j in inc:
            I[i, j] = I[j, i] = 1.0
        self.I = I
        # proyectos cuyo propio cierre contiene un par incompatible (nunca seleccionables)
        self.autoconf = np.einsum("ij,jk,ik->i", self.Rf, I, self.Rf) > 0

        # eficiencia: beneficio por fraccion de recursos consumida (usada solo en la mejora)
        self.efic = self.v / (self.A / self.B).sum(1)

    def verificar(self, x):
        """Verificacion independiente (desde cero, con las listas originales)."""
        x = np.asarray(x, bool)
        uso = self.A[x].sum(0)
        viol_dep = [(i, j) for i, j in self.dep if x[i] and not x[j]]
        viol_inc = [(i, j) for i, j in self.inc if x[i] and x[j]]
        ok = bool((uso <= self.B).all()) and not viol_dep and not viol_inc
        return ok, uso, viol_dep, viol_inc
