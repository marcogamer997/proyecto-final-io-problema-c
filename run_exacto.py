"""Optimo de referencia (HiGHS), relajacion lineal con precios sombra e influencia de las restricciones.
Uso: python run_exacto.py   ->  resultados/exacto.json"""
import sys, json
from pathlib import Path
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import numpy as np
from instancia import Instancia
import exacto as E

SALIDA = RAIZ / "resultados"
SALIDA.mkdir(exist_ok=True)

# familias de restricciones que se eliminan (una configuracion a la vez) para medir su influencia
ESCENARIOS = {"sin_dependencias": dict(dep=False), "sin_incompatibilidades": dict(inc=False),
              "sin_ambas": dict(dep=False, inc=False),
              "solo_inversion": dict(recursos=(0,)), "solo_horas": dict(recursos=(1,)),
              "solo_capacidad": dict(recursos=(2,)), "sin_recursos": dict(recursos=())}

salida = {}
for nom in ("C1", "C2"):
    inst = Instancia(nom)
    s = {}
    ref = E.resolver(inst)
    ok, uso, vd, vi = inst.verificar(ref["x"])
    assert ok, f"la solucion del optimizador no es factible en {nom}"
    s["completo"] = dict(obj=ref["obj"], cota=ref["cota"], gap=ref["gap"], optimo=ref["optimo"],
                         estado=ref["estado"], tiempo=ref["tiempo"],
                         proyectos=np.flatnonzero(ref["x"]).tolist(),
                         uso=uso.tolist(), holgura=(inst.B - uso).tolist(), B=inst.B.tolist())
    sombra, lp = E.precios_sombra(inst)
    s["relajacion_lineal"] = dict(obj=lp, precios_sombra=sombra.tolist())
    for clave, kw in ESCENARIOS.items():
        r = E.resolver(inst, limite=60, **kw)
        s[clave] = dict(obj=r["obj"], cota=r["cota"], optimo=r["optimo"], tiempo=r["tiempo"])
    salida[nom] = s
    print(nom, {k: (round(v["obj"], 1) if v["obj"] is not None else None, v.get("optimo")) for k, v in s.items()})

with open(SALIDA / "exacto.json", "w", encoding="utf-8") as f:
    json.dump(salida, f, indent=1)
