# Feature: Integración de Motor Estocástico Espacio-Temporal y Refactorización Vectorizada (Irriblend-DSW v2.0)

## Descripción Técnica
Este Pull Request transforma `irriblend-dsw` de una herramienta iterativa de cálculo lineal a un motor de simulación matricial espacio-temporal completo, capaz de evaluar el riesgo agronómico y medioambiental bajo incertidumbre, preparado para validación empírica y publicación científica (JCR).

Las modificaciones abarcan desde la eliminación de deuda técnica hasta la inyección de motores estocásticos de Monte Carlo calibrados con datos reales.

## Changelog / Mejoras Implementadas

### 1. Refactorización Vectorizada (Core)
- **Resolución de Deuda Técnica**: Sustitución de bucles `for` condicionales rígidos (límite de 3 aguas) por operaciones matriciales `np.sum` de NumPy en `water_blend`. Ahora el simulador escala a un número $N$ infinito de fuentes de agua.
- **Gestión de Entorno**: Creación de `requirements.txt` explícito.
- **Rutas Relativas**: Eliminación de dependencias hardcodeadas a Google Drive; migración a sistema `pathlib` local (`output/`).

### 2. Integración Temporal (Clima)
- Incorporación de `irriblend_timeseries.py`.
- Ingesta de datos climatológicos reales (ej. SIAM, 26 años) con pre-cálculo de ET₀ Penman-Monteith FAO-56.
- Implementación de la demanda hídrica fenológica ($K_c$) transitoria.

### 3. Integración Espacial (GIS)
- Incorporación de `irriblend_spatial.py` y `geopandas` en el pipeline.
- Proyección automática de Shapefiles de parcelas a la estación agroclimática más cercana, permitiendo balances volumétricos agregados por sector de riego.

### 4. Motor Estocástico de Monte Carlo (Análisis de Riesgo)
- Incorporación de `irriblend_montecarlo.py` automatizando simulaciones con $n=10.000$ iteraciones.
- Parametrización probabilística fundamentada en calibración real de laboratorio (ej. P3-Lo Gartero) sobre ejes:
  - Distribución climática interanual (Bootstrap).
  - Variabilidad de Calidad Geoquímica (Log-normal).
  - Proporciones de mezcla operativas (Dirichlet).
  - Estados fenológicos Kc (Normal truncada).
- **Nuevo Módulo Medioambiental**: Cálculo automático del **SAR (Sodium Adsorption Ratio - Índice de Adsorción de Sodio FAO-29)** como quinto eje estocástico para auditar riesgos de permeabilidad.

### 5. Validación Visual para Paper JCR
- Creación de suite gráfica integrada que exporta automáticamente a `output/figures/`:
  - Fig 1. Análisis de Convergencia Iterativa.
  - Fig 2. Distribuciones KDE Asimétricas de Salida.
  - Fig 3. Matrices de Correlación de Fuentes.
  - Fig 4. Rango de ET₀ Histórico subyacente.
  - Fig 5. Dispersión paramétrica por Fuente.
  - Fig 6. Panel Ejecutivo de Resumen.

## Checklist de Revisión
- [x] El código pasa las pruebas unitarias/smoke tests locales.
- [x] Las nuevas dependencias (`pandas`, `numpy`, `geopandas`, `scipy`) están en `requirements.txt`.
- [x] La ejecución iterativa original no ha perdido retrocompatibilidad de inputs (`user_input.xlsx`).
- [x] Se han documentado las nuevas firmas de función (docstrings).
- [x] Revisión arquitectónica de las fases estocásticas y gráficas completada.
- [x] Calibración empírica con analíticas reales de laboratorio (P3-Lo Gartero, 5 fuentes, 11 muestras 2022–2025).
- [x] SAR validado contra umbrales FAO-29 (resultado: riesgo bajo, SAR μ=3.69).
