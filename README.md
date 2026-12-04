# Proyecto Final IO – Problema C (selección de proyectos con restricciones múltiples)

Requisitos: Python 3.10+, `pip install numpy scipy pandas matplotlib openpyxl`

## Estructura
- `datos/` `Instancias_C.xlsx` y `Leer_instancias_C.py` (entregados por el curso, sin modificar)
- `src/instancia.py` lectura de datos, cierres de dependencias y verificador independiente de factibilidad (`inst.verificar(x)`)
- `src/exacto.py` modelo matemático PLE resuelto con HiGHS (`scipy.optimize.milp`), cota dual y precios sombra LP
- `src/heuristicas.py` código propio (solo NumPy): Local Search (`LS`), Local Search multi-inicio (`LS-MI`), `VNS`, `VNS-G` (agitación guiada por eficiencia) y `VNS-L` (mejora propuesta: ruina y reconstrucción lagrangiana con memoria tabú temporal)
- `run_exacto.py` óptimo certificado de referencia, relajación lineal y análisis de influencia de restricciones (`resultados/exacto.json`)
- `run_piloto.py` calibración piloto reproducible con semillas `1000..1009` (`resultados/piloto.csv`, `resultados/piloto.txt`)
- `run_experimentos.py` 20 ejecuciones por algoritmo e instancia (semillas `0..19`): `python run_experimentos.py todo` o `python run_experimentos.py C1 VNS-L`
- `diagnostico.py` diagnóstico de agitación y retorno a la misma cartera (semillas `500..504`, `resultados/diagnostico.txt`)
- `analisis.py` verificación de todas las soluciones, tablas resumen, pruebas Mann-Whitney y Wilcoxon pareado, control a igual tiempo de reloj y figuras (`resultados/`)

## Reproducción
1. `python run_exacto.py`
2. `python run_experimentos.py todo`
3. `python diagnostico.py`
4. `python run_piloto.py`
5. `python analisis.py`

Parámetros: `kmax = 3` y `gamma = 1.0` (calibrados con semillas piloto `1000..1009`); presupuesto común: `1500` barridos (`C1`) y `3000` barridos (`C2`).
