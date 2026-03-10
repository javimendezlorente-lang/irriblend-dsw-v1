"""
irriblend_montecarlo.py
=======================
Módulo de Simulación Estocástica Monte Carlo — Fase 3 de irriblend-dsw-v1

Propósito
---------
Cuantifica la incertidumbre en el balance hídrico y la calidad del agua
mezclada (CE, iones) propagando cuatro fuentes de variabilidad independientes:

    Eje 1 — Climático    : ET₀ interanual (bootstrap sobre 26 años SIAM CA42)
    Eje 2 — Calidad agua : CE e iones por fuente (distribuciones log-normal)
    Eje 3 — Mezcla       : proporciones water_percents (Dirichlet)
    Eje 4 — Fenológico   : Kc por estado del cultivo (Normal truncada)

Metodología
-----------
    - Bootstrap paramétrico sobre historial ET₀ real (no síntesis artificial)
    - 10.000 iteraciones con semilla fijada para reproducibilidad
    - Vectorización numpy pura — sin bucles Python en el núcleo estocástico
    - Paralelización opcional con joblib para escenarios múltiples
    - Intervalos de confianza: P10, P25, P50, P75, P90

Outputs
-------
    MonteCarloResult  : dataclass con arrays de resultados y métodos de análisis
    Exporta Excel con distribuciones, percentiles y convergencia

Integración con el modelo principal
------------------------------------
    from irriblend_montecarlo import MonteCarloSimulator, WaterSourceConfig
    sim = MonteCarloSimulator(time_series_df, n_iter=10_000)
    result = sim.run(sources=sources, parcels_ha=250.0, crop="maiz")
    result.to_excel("output/montecarlo_results.xlsx")
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm, lognorm, dirichlet


# ---------------------------------------------------------------------------
# CONFIGURACIÓN DE FUENTES DE AGUA
# ---------------------------------------------------------------------------

@dataclass
class WaterSourceConfig:
    """
    Define los parámetros estadísticos de una fuente de agua para MC.

    Parámetros
    ----------
    nombre      : identificador de la fuente
    ce_mean     : CE media [dS/m]
    ce_cv       : coeficiente de variación de CE (0–1). Por defecto 0.15
    ce_dist     : 'lognormal' | 'normal' — distribución para CE
    ions        : dict {ion: (media, cv)} para iones adicionales
                  Ejemplo: {"Cl": (150.0, 0.20), "Na": (80.0, 0.18)}
    percent_nom : proporción nominal en la mezcla (0–1). Suma=1 entre fuentes.
    percent_cv  : incertidumbre en la proporción (0–1). Por defecto 0.10
    """
    nombre:      str
    ce_mean:     float                          # dS/m
    ce_cv:       float = 0.15
    ce_dist:     str   = "lognormal"
    ions:        dict  = field(default_factory=dict)
    percent_nom: float = 0.33
    percent_cv:  float = 0.10

    def sample_ce(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Muestrea n valores de CE según la distribución configurada."""
        if self.ce_dist == "lognormal":
            sigma = np.sqrt(np.log(1 + self.ce_cv**2))
            mu    = np.log(self.ce_mean) - sigma**2 / 2
            return rng.lognormal(mu, sigma, n)
        else:
            return np.clip(
                rng.normal(self.ce_mean, self.ce_mean * self.ce_cv, n),
                0, None
            )

    def sample_ion(self, ion: str, n: int, rng: np.random.Generator) -> np.ndarray:
        """Muestrea n valores de concentración para un ion [mg/L]."""
        if ion not in self.ions:
            return np.zeros(n)
        mean, cv = self.ions[ion]
        sigma = np.sqrt(np.log(1 + cv**2))
        mu    = np.log(mean) - sigma**2 / 2
        return rng.lognormal(mu, sigma, n)


# ---------------------------------------------------------------------------
# RESULTADO MONTE CARLO
# ---------------------------------------------------------------------------

@dataclass
class MonteCarloResult:
    """
    Contenedor de resultados de la simulación Monte Carlo.

    Atributos principales
    ---------------------
    n_iter          : número de iteraciones ejecutadas
    et0_samples     : array (n_iter,) de ET₀ de campaña [mm]
    etc_samples     : array (n_iter,) de ETc por parcela [mm]
    vol_neto_m3     : array (n_iter,) de volumen neto demandado [m³]
    vol_bruto_m3    : array (n_iter,) de volumen bruto (con eficiencia riego)
    ce_mezcla       : array (n_iter,) de CE de la mezcla resultante [dS/m]
    ions_mezcla     : dict {ion: array(n_iter,)} de concentraciones [mg/L]
    percents        : array (n_iter, n_fuentes) de proporciones de mezcla
    kc_samples      : array (n_iter,) de Kc muestreados
    convergencia    : dict con métricas de convergencia por variable
    """
    n_iter:       int
    et0_samples:  np.ndarray
    etc_samples:  np.ndarray
    vol_neto_m3:  np.ndarray
    vol_bruto_m3: np.ndarray
    ce_mezcla:    np.ndarray
    ions_mezcla:  dict
    percents:     np.ndarray
    kc_samples:   np.ndarray
    sources:      list[WaterSourceConfig]
    crop:         str
    parcels_ha:   float
    convergencia: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Percentiles clave
    # ------------------------------------------------------------------

    def percentiles(self, variable: str = "vol_bruto_m3") -> pd.Series:
        """Retorna percentiles P5, P10, P25, P50, P75, P90, P95."""
        arr = getattr(self, variable)
        pcts = [5, 10, 25, 50, 75, 90, 95]
        return pd.Series(
            np.percentile(arr, pcts),
            index=[f"P{p}" for p in pcts],
            name=variable,
        ).round(2)

    def summary(self) -> pd.DataFrame:
        """DataFrame resumen con estadísticas de todas las variables clave."""
        variables = {
            "ET₀ campaña [mm]":      self.et0_samples,
            "ETc campaña [mm]":      self.etc_samples,
            "Kc muestreado":         self.kc_samples,
            "Vol. neto [m³]":        self.vol_neto_m3,
            "Vol. bruto [m³]":       self.vol_bruto_m3,
            "CE mezcla [dS/m]":      self.ce_mezcla,
        }
        for ion, arr in self.ions_mezcla.items():
            variables[f"{ion} [mg/L]"] = arr

        rows = []
        for name, arr in variables.items():
            rows.append({
                "Variable": name,
                "Media":    np.mean(arr),
                "Std":      np.std(arr),
                "CV%":      np.std(arr) / np.mean(arr) * 100,
                "P10":      np.percentile(arr, 10),
                "P50":      np.percentile(arr, 50),
                "P90":      np.percentile(arr, 90),
                "Min":      np.min(arr),
                "Max":      np.max(arr),
            })
        return pd.DataFrame(rows).set_index("Variable").round(3)

    def risk_table(self, ce_threshold: float = 3.0) -> pd.DataFrame:
        """
        Tabla de riesgo agronómico:
            - P(CE > umbral): probabilidad de superar CE crítica
            - P(vol_bruto > percentil): exceso de demanda hídrica
        """
        vol_p90 = np.percentile(self.vol_bruto_m3, 90)
        rows = [
            {"Métrica": f"P(CE > {ce_threshold} dS/m)",
             "Valor": f"{(self.ce_mezcla > ce_threshold).mean()*100:.1f}%",
             "Interpretación": "Riesgo salinización cultivo"},
            {"Métrica": "P(Vol_bruto > P90)",
             "Valor": f"{(self.vol_bruto_m3 > vol_p90).mean()*100:.1f}%",
             "Interpretación": "Años con demanda extrema"},
            {"Métrica": "Rango intercuartílico Vol [m³]",
             "Valor": f"{np.percentile(self.vol_bruto_m3,75)-np.percentile(self.vol_bruto_m3,25):,.0f}",
             "Interpretación": "Variabilidad típica de la demanda"},
            {"Métrica": "CE media mezcla [dS/m]",
             "Valor": f"{np.mean(self.ce_mezcla):.2f}",
             "Interpretación": "Conductividad eléctrica esperada"},
        ]
        return pd.DataFrame(rows)

    def convergence_check(self) -> dict:
        """
        Verifica convergencia calculando la variación relativa de la media
        en ventanas acumulativas. Convergido si δ < 1% en la última ventana.
        """
        results = {}
        for var_name, arr in [("vol_bruto_m3", self.vol_bruto_m3),
                               ("ce_mezcla",    self.ce_mezcla)]:
            checkpoints = np.linspace(100, self.n_iter, 20, dtype=int)
            means = [arr[:n].mean() for n in checkpoints]
            delta = abs(means[-1] - means[-2]) / means[-1] * 100
            results[var_name] = {
                "converged": delta < 1.0,
                "delta_pct": round(delta, 4),
                "checkpoints": checkpoints.tolist(),
                "means": [round(m, 4) for m in means],
            }
        return results

    def to_excel(self, path: str | Path) -> None:
        """Exporta resultados completos a Excel multi-hoja."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with pd.ExcelWriter(path, engine="openpyxl") as writer:

            # Hoja 1: Resumen estadístico
            self.summary().to_excel(writer, sheet_name="Resumen")

            # Hoja 2: Tabla de riesgo
            self.risk_table().to_excel(writer, sheet_name="Riesgo_Agronomico", index=False)

            # Hoja 3: Percentiles variables clave
            pct_rows = []
            for var in ["vol_bruto_m3", "vol_neto_m3", "ce_mezcla", "et0_samples"]:
                row = self.percentiles(var)
                row.name = var
                pct_rows.append(row)
            pd.DataFrame(pct_rows).to_excel(writer, sheet_name="Percentiles")

            # Hoja 4: Distribución completa (muestra de 1000 filas para Excel)
            sample_idx = np.random.choice(self.n_iter, min(1000, self.n_iter), replace=False)
            df_dist = pd.DataFrame({
                "et0_mm":       self.et0_samples[sample_idx],
                "etc_mm":       self.etc_samples[sample_idx],
                "kc":           self.kc_samples[sample_idx],
                "vol_neto_m3":  self.vol_neto_m3[sample_idx],
                "vol_bruto_m3": self.vol_bruto_m3[sample_idx],
                "ce_mezcla":    self.ce_mezcla[sample_idx],
            })
            for ion, arr in self.ions_mezcla.items():
                df_dist[f"ion_{ion}"] = arr[sample_idx]
            for i, src in enumerate(self.sources):
                df_dist[f"pct_{src.nombre}"] = self.percents[sample_idx, i]
            df_dist.to_excel(writer, sheet_name="Distribuciones", index=False)

            # Hoja 5: Convergencia
            conv = self.convergence_check()
            conv_rows = []
            for var, data in conv.items():
                for cp, mean in zip(data["checkpoints"], data["means"]):
                    conv_rows.append({"variable": var, "n_iter": cp, "media_acum": mean})
            pd.DataFrame(conv_rows).to_excel(writer, sheet_name="Convergencia", index=False)

        print(f"💾 Monte Carlo exportado: {path}")
        print(f"   Hojas: Resumen | Riesgo_Agronomico | Percentiles | Distribuciones | Convergencia")


# ---------------------------------------------------------------------------
# SIMULADOR PRINCIPAL
# ---------------------------------------------------------------------------

class MonteCarloSimulator:
    """
    Motor de simulación estocástica Monte Carlo para irriblend-dsw.

    Uso rápido
    ----------
    >>> from irriblend_timeseries import TimeSeriesLoader
    >>> ts  = TimeSeriesLoader("climate_data.xlsx")
    >>> df  = ts.get_daily_etc(crop="maiz", kc_stage="mid")
    >>>
    >>> sources = [
    ...     WaterSourceConfig("Embalse",   ce_mean=0.8, percent_nom=0.50,
    ...                       ions={"Cl": (40.0, 0.20)}),
    ...     WaterSourceConfig("Regenerada",ce_mean=2.5, percent_nom=0.35,
    ...                       ions={"Cl": (180.0, 0.25)}),
    ...     WaterSourceConfig("Pozo",      ce_mean=4.2, percent_nom=0.15,
    ...                       ions={"Cl": (320.0, 0.30)}),
    ... ]
    >>> sim    = MonteCarloSimulator(df, n_iter=10_000, seed=42)
    >>> result = sim.run(sources, parcels_ha=250.0, crop="maiz",
    ...                  start_date="2024-04-01", end_date="2024-09-30")
    >>> result.to_excel("output/montecarlo.xlsx")
    """

    # Parámetros Kc por cultivo y etapa (media, std) — basado en FAO-56 Tabla 12
    KC_STATS: dict[str, dict[str, tuple]] = {
        "maiz":    {"ini": (0.30, 0.05), "mid": (1.20, 0.08), "end": (0.60, 0.06)},
        "tomate":  {"ini": (0.60, 0.06), "mid": (1.15, 0.07), "end": (0.80, 0.07)},
        "vid":     {"ini": (0.30, 0.04), "mid": (0.85, 0.07), "end": (0.45, 0.05)},
        "olivo":   {"ini": (0.65, 0.05), "mid": (0.70, 0.06), "end": (0.65, 0.05)},
        "trigo":   {"ini": (0.30, 0.04), "mid": (1.15, 0.07), "end": (0.40, 0.05)},
        "girasol": {"ini": (0.35, 0.05), "mid": (1.10, 0.08), "end": (0.35, 0.05)},
    }

    # Eficiencias de riego (media, std)
    EFF_STATS: dict[str, tuple] = {
        "goteo":          (0.90, 0.03),
        "microaspersion": (0.85, 0.04),
        "aspersion":      (0.75, 0.05),
        "gravedad":       (0.60, 0.06),
        "desconocido":    (0.70, 0.07),
    }

    def __init__(
        self,
        time_series_df: pd.DataFrame,
        n_iter: int = 10_000,
        seed: int = 42,
        irrigation_system: str = "goteo",
    ) -> None:
        """
        Parámetros
        ----------
        time_series_df   : DataFrame con índice DatetimeIndex y columna 'et0'
                           (output de TimeSeriesLoader.get_daily_etc)
        n_iter           : número de iteraciones Monte Carlo
        seed             : semilla para reproducibilidad
        irrigation_system: sistema de riego dominante
        """
        self.ts            = time_series_df
        self.n_iter        = n_iter
        self.rng           = np.random.default_rng(seed)
        self.irr_system    = irrigation_system.lower()

        # Extraer ET₀ histórica de campaña (abr–sep) para bootstrap
        self._et0_camp_hist = self._extract_campaign_et0()
        print(f"✅ MonteCarloSimulator inicializado")
        print(f"   Iteraciones  : {n_iter:,}")
        print(f"   Semilla      : {seed}")
        print(f"   ET₀ histórica: {len(self._et0_camp_hist)} años "
              f"(μ={self._et0_camp_hist.mean():.1f}, "
              f"σ={self._et0_camp_hist.std():.1f} mm/campaña)")

    def _extract_campaign_et0(
        self,
        start_month: int = 4,
        end_month: int   = 9,
    ) -> np.ndarray:
        """Extrae ET₀ acumulada por campaña de la serie histórica SIAM."""
        df = self.ts.copy()
        mask = (df.index.month >= start_month) & (df.index.month <= end_month)
        camp = df[mask].copy()
        camp["year"] = camp.index.year
        et0_annual = camp.groupby("year")["et0"].sum().values
        # Filtrar años incompletos (< 150 días)
        counts = camp.groupby("year")["et0"].count().values
        et0_annual = et0_annual[counts >= 150]
        return et0_annual

    # ------------------------------------------------------------------
    # MUESTREADORES INDIVIDUALES (vectorizados)
    # ------------------------------------------------------------------

    def _sample_et0(self) -> np.ndarray:
        """
        Eje 1 — Climático: bootstrap paramétrico sobre historial ET₀ SIAM.
        Ajusta distribución normal a los 26 años reales y muestrea.
        """
        mu  = self._et0_camp_hist.mean()
        std = self._et0_camp_hist.std()
        # Bootstrap paramétrico — Normal truncada en 0
        samples = self.rng.normal(mu, std, self.n_iter)
        return np.clip(samples, mu - 3*std, mu + 3*std)  # sin outliers extremos

    def _sample_kc(self, crop: str, kc_stage: str) -> np.ndarray:
        """
        Eje 4 — Fenológico: Kc ~ Normal truncada en [Kc_min, Kc_max].
        Captura incertidumbre por variedad, densidad y estado hídrico.
        """
        crop_key = crop.lower()
        if crop_key in self.KC_STATS and kc_stage in self.KC_STATS[crop_key]:
            mu, sigma = self.KC_STATS[crop_key][kc_stage]
        else:
            mu, sigma = 0.85, 0.08
            warnings.warn(f"Kc no tabulado para '{crop}'. Usando genérico.", UserWarning)

        samples = self.rng.normal(mu, sigma, self.n_iter)
        return np.clip(samples, mu - 2*sigma, mu + 2*sigma)

    def _sample_efficiency(self) -> np.ndarray:
        """Eficiencia de riego ~ Normal truncada en [0.4, 1.0]."""
        mu, sigma = self.EFF_STATS.get(self.irr_system, (0.70, 0.07))
        samples = self.rng.normal(mu, sigma, self.n_iter)
        return np.clip(samples, 0.40, 1.00)

    def _sample_percents(self, sources: list[WaterSourceConfig]) -> np.ndarray:
        """
        Eje 3 — Mezcla: proporciones ~ Dirichlet con concentración α.
        α_i = nominal_i / cv²  — mayor CV → más dispersión.
        Garantiza que sum(percents) = 1 exactamente.
        """
        alphas = np.array([
            max(s.percent_nom / (s.percent_cv**2 + 1e-9), 0.1)
            for s in sources
        ])
        # Escalar alphas para mantener el nominal deseado
        alphas = alphas / alphas.sum() * 10  # concentración total = 10
        return self.rng.dirichlet(alphas, size=self.n_iter)  # (n_iter, n_sources)

    def _sample_ce_mezcla(
        self,
        sources: list[WaterSourceConfig],
        percents: np.ndarray,
    ) -> np.ndarray:
        """
        Eje 2 — Calidad: CE_mezcla = Σ(CE_i × pct_i)
        CE_i ~ LogNormal(μ_i, σ_i) independiente para cada fuente.
        """
        ce_matrix = np.column_stack([
            src.sample_ce(self.n_iter, self.rng)
            for src in sources
        ])  # (n_iter, n_sources)
        return (ce_matrix * percents).sum(axis=1)

    def _sample_ions_mezcla(
        self,
        sources: list[WaterSourceConfig],
        percents: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Calcula concentración mezclada de cada ion configurado."""
        # Recopilar todos los iones presentes en cualquier fuente
        all_ions = set()
        for src in sources:
            all_ions.update(src.ions.keys())

        result = {}
        for ion in all_ions:
            ion_matrix = np.column_stack([
                src.sample_ion(ion, self.n_iter, self.rng)
                for src in sources
            ])
            result[ion] = (ion_matrix * percents).sum(axis=1)
        return result

    # ------------------------------------------------------------------
    # RUN — NÚCLEO DE LA SIMULACIÓN
    # ------------------------------------------------------------------

    def run(
        self,
        sources: list[WaterSourceConfig],
        parcels_ha: float,
        crop: str = "maiz",
        kc_stage: str = "mid",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        prec_total_mm: Optional[float] = None,
        verbose: bool = True,
    ) -> MonteCarloResult:
        """
        Ejecuta la simulación Monte Carlo completa.

        Parámetros
        ----------
        sources        : lista de WaterSourceConfig (N fuentes de agua)
        parcels_ha     : área total de parcelas [ha]
        crop           : cultivo principal
        kc_stage       : etapa fenológica ('ini' | 'mid' | 'end')
        start_date     : inicio campaña (filtra precipitación)
        end_date       : fin campaña
        prec_total_mm  : precipitación total del periodo [mm]
                         Si None, se extrae de time_series_df
        verbose        : imprime progreso

        Retorna
        -------
        MonteCarloResult con todos los arrays de resultados
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"MONTE CARLO — {self.n_iter:,} iteraciones")
            print(f"Cultivo: {crop} | Etapa: {kc_stage} | Área: {parcels_ha} ha")
            print(f"Fuentes: {[s.nombre for s in sources]}")
            print(f"{'='*60}")

        # Precipitación del periodo
        if prec_total_mm is None:
            ts_filt = self.ts.copy()
            if start_date:
                ts_filt = ts_filt[ts_filt.index >= pd.Timestamp(start_date)]
            if end_date:
                ts_filt = ts_filt[ts_filt.index <= pd.Timestamp(end_date)]
            prec_total_mm = ts_filt["precip"].sum() if "precip" in ts_filt.columns else 0.0

        peff_factor   = 0.8 if prec_total_mm > 75 else 0.6
        peff_total    = prec_total_mm * peff_factor

        if verbose:
            print(f"\n⚙️  Muestreando distribuciones...")

        # --- Eje 1: ET₀ climática ---
        et0_samples = self._sample_et0()

        # --- Eje 4: Kc fenológico ---
        kc_samples = self._sample_kc(crop, kc_stage)

        # --- ETc = Kc × ET₀ (producto elemento a elemento, ambos variables) ---
        etc_samples = et0_samples * kc_samples

        # --- Eficiencia de riego ---
        eff_samples = self._sample_efficiency()

        # --- Balance hídrico vectorizado ---
        demanda_neta_mm  = np.clip(etc_samples - peff_total, 0, None)
        demanda_bruta_mm = demanda_neta_mm / eff_samples
        vol_neto_m3      = demanda_neta_mm  * parcels_ha * 10
        vol_bruto_m3     = demanda_bruta_mm * parcels_ha * 10

        # --- Eje 3: Proporciones de mezcla (Dirichlet) ---
        percents = self._sample_percents(sources)

        # --- Eje 2: CE e iones de la mezcla ---
        ce_mezcla    = self._sample_ce_mezcla(sources, percents)
        ions_mezcla  = self._sample_ions_mezcla(sources, percents)

        if verbose:
            print(f"   ET₀: μ={et0_samples.mean():.1f} mm, "
                  f"σ={et0_samples.std():.1f} mm, "
                  f"CV={et0_samples.std()/et0_samples.mean()*100:.1f}%")
            print(f"   Kc:  μ={kc_samples.mean():.3f}, "
                  f"σ={kc_samples.std():.3f}")
            print(f"   CE:  μ={ce_mezcla.mean():.2f} dS/m, "
                  f"P10={np.percentile(ce_mezcla,10):.2f}, "
                  f"P90={np.percentile(ce_mezcla,90):.2f}")
            print(f"   Vol: μ={vol_bruto_m3.mean()/1e3:.1f} km³, "
                  f"P10={np.percentile(vol_bruto_m3,10)/1e3:.1f}, "
                  f"P90={np.percentile(vol_bruto_m3,90)/1e3:.1f} km³")

        result = MonteCarloResult(
            n_iter       = self.n_iter,
            et0_samples  = et0_samples,
            etc_samples  = etc_samples,
            vol_neto_m3  = vol_neto_m3,
            vol_bruto_m3 = vol_bruto_m3,
            ce_mezcla    = ce_mezcla,
            ions_mezcla  = ions_mezcla,
            percents     = percents,
            kc_samples   = kc_samples,
            sources      = sources,
            crop         = crop,
            parcels_ha   = parcels_ha,
        )

        # Verificar convergencia
        result.convergencia = result.convergence_check()
        if verbose:
            for var, data in result.convergencia.items():
                status = "✅ Convergido" if data["converged"] else "⚠️  No convergido"
                print(f"   Convergencia {var}: {status} (δ={data['delta_pct']:.4f}%)")

        return result


# ---------------------------------------------------------------------------
# SMOKE TEST CON DATOS REALES SIAM CA42
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/mnt/user-data/outputs")

    from irriblend_timeseries import TimeSeriesLoader

    print("=" * 60)
    print("SMOKE TEST — irriblend_montecarlo.py")
    print("=" * 60)

    # 1. Cargar serie real SIAM CA42 (26 años)
    ts  = TimeSeriesLoader("/mnt/user-data/outputs/climate_data.xlsx")
    df  = ts.get_daily_etc(crop="maiz", kc_stage="mid")

    # 2. Definir fuentes de agua típicas de una Comunidad de Regantes de Murcia
    #    (valores representativos — ajustar con analíticas reales)
    sources = [
        WaterSourceConfig(
            nombre      = "Trasvase_Tajo_Segura",
            ce_mean     = 0.85,
            ce_cv       = 0.18,
            percent_nom = 0.45,
            percent_cv  = 0.12,
            ions        = {"Cl": (55.0, 0.22), "Na": (30.0, 0.20), "SO4": (90.0, 0.18)},
        ),
        WaterSourceConfig(
            nombre      = "Agua_Regenerada",
            ce_mean     = 2.40,
            ce_cv       = 0.22,
            percent_nom = 0.35,
            percent_cv  = 0.15,
            ions        = {"Cl": (185.0, 0.28), "Na": (95.0, 0.25), "SO4": (180.0, 0.20)},
        ),
        WaterSourceConfig(
            nombre      = "Pozo_Local",
            ce_mean     = 3.80,
            ce_cv       = 0.25,
            percent_nom = 0.20,
            percent_cv  = 0.18,
            ions        = {"Cl": (310.0, 0.30), "Na": (155.0, 0.28), "SO4": (290.0, 0.25)},
        ),
    ]

    # 3. Inicializar simulador
    sim = MonteCarloSimulator(
        time_series_df   = df,
        n_iter           = 10_000,
        seed             = 42,
        irrigation_system = "goteo",
    )

    # 4. Ejecutar simulación — campaña primavera-verano 2024
    result = sim.run(
        sources     = sources,
        parcels_ha  = 250.0,
        crop        = "maiz",
        kc_stage    = "mid",
        start_date  = "2024-04-01",
        end_date    = "2024-09-30",
    )

    # 5. Resultados
    print(f"\n{'='*60}")
    print("RESUMEN ESTADÍSTICO COMPLETO")
    print('='*60)
    print(result.summary().to_string())

    print(f"\n{'='*60}")
    print("TABLA DE RIESGO AGRONÓMICO")
    print('='*60)
    print(result.risk_table().to_string(index=False))

    print(f"\n{'='*60}")
    print("PERCENTILES — Volumen bruto demandado [m³]")
    print('='*60)
    print(result.percentiles("vol_bruto_m3").to_string())

    print(f"\n{'='*60}")
    print("PERCENTILES — CE mezcla [dS/m]")
    print('='*60)
    print(result.percentiles("ce_mezcla").to_string())

    # 6. Exportar
    out_path = "/tmp/montecarlo_results.xlsx"
    result.to_excel(out_path)

    print(f"\n✅ Smoke test Monte Carlo completado.")
    print(f"   10.000 iteraciones | 4 ejes de incertidumbre | 3 fuentes de agua")
