"""Lectura de instancias C1 y C2 desde Excel.
Instalar dependencias: pip install pandas numpy openpyxl
Mantener este archivo junto al libro Excel.
"""
from pathlib import Path
import pandas as pd
import numpy as np


def leer_instancia(instancia):
    """Devuelve los datos numéricos de la instancia solicitada."""
    if instancia not in ("C1", "C2"):
        raise ValueError("Seleccione C1 o C2")
    archivo = Path(__file__).resolve().parent / "Instancias_C.xlsx"
    proyectos = pd.read_excel(archivo, sheet_name=f"{instancia}_Proyectos")
    recursos = pd.read_excel(archivo, sheet_name=f"{instancia}_Recursos")
    dep = pd.read_excel(archivo, sheet_name=f"{instancia}_Dependencias")
    inc = pd.read_excel(archivo, sheet_name=f"{instancia}_Incompatibilidades")
    columnas = ["Inversion", "Horas", "Capacidad"]
    A = proyectos[columnas].to_numpy(dtype=int)
    v = proyectos["Beneficio"].to_numpy(dtype=int)
    B = recursos.set_index("Recurso").loc[columnas, "Disponibilidad"].to_numpy(dtype=int)
    dependencias = list(dep[["Proyecto", "Requiere"]].itertuples(index=False, name=None))
    incompatibilidades = list(inc[["Proyecto_A", "Proyecto_B"]].itertuples(index=False, name=None))
    return A, v, B, dependencias, incompatibilidades


if __name__ == "__main__":
    for instancia in ("C1", "C2"):
        datos = leer_instancia(instancia)
        print(instancia, ":", [d.shape if hasattr(d, "shape") else len(d) for d in datos])
