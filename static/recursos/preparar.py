#!/usr/bin/env python3
"""Prepara los conjuntos de entrenamiento de BiciTuria para el módulo de modelos.

Hace, de forma resumida, lo mismo que la tarea final de «Depuración, limpieza y
clasificación de datos»: parte de los datos LIMPIOS de bicituria.py (--limpio)
y escribe en la carpeta de salida:

    demanda_entrenamiento.parquet   ene-ago   una fila por estación y hora
    demanda_validacion.parquet      sep-oct
    demanda_test.parquet            nov-dic
    personas.parquet                una fila por persona abonada (para agrupar)

Uso:
    python preparar.py --datos datos/bruto --salida datos/modelo
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FESTIVOS = ["2026-01-01", "2026-01-06", "2026-01-22", "2026-03-19", "2026-04-03", "2026-04-06",
            "2026-04-13", "2026-05-01", "2026-06-24", "2026-08-15", "2026-10-09", "2026-10-12",
            "2026-11-01", "2026-12-08", "2026-12-25"]   # lista orientativa para el aula


def demanda(datos: Path) -> pd.DataFrame:
    v = pd.read_csv(datos / "viajes.csv", parse_dates=["inicio", "fin"])
    est = pd.read_csv(datos / "estaciones.csv")
    v["hora"] = v["inicio"].dt.floor("h")
    horas = pd.date_range(f"{v['hora'].min():%Y-01-01}", f"{v['hora'].max():%Y-12-31} 23:00", freq="h")
    rej = pd.MultiIndex.from_product([est["id"], horas], names=["estacion", "hora"])
    h = (v.groupby(["origen", "hora"]).size().rename("viajes")
         .rename_axis(["estacion", "hora"]).reindex(rej, fill_value=0).reset_index())
    h = h.sort_values(["estacion", "hora"]).reset_index(drop=True)

    # calendario
    h["hora_dia"] = h["hora"].dt.hour
    h["dia_semana"] = h["hora"].dt.day_of_week
    h["mes"] = h["hora"].dt.month
    h["finde"] = (h["dia_semana"] >= 5).astype(int)
    h["festivo"] = h["hora"].dt.strftime("%Y-%m-%d").isin(FESTIVOS).astype(int)
    h["hora_sen"] = np.sin(2 * np.pi * h["hora_dia"] / 24)
    h["hora_cos"] = np.cos(2 * np.pi * h["hora_dia"] / 24)

    # tiempo
    t = pd.DataFrame(json.loads((datos / "tiempo.json").read_text(encoding="utf-8"))["datos"])
    t["hora"] = pd.to_datetime(t["hora"])
    h = h.merge(t, on="hora", how="left")

    # estación
    h = h.merge(est[["id", "barrio", "capacidad"]].rename(columns={"id": "estacion"}), on="estacion", how="left")

    # retardos y medias móviles por estación, siempre con el pasado
    g = h.groupby("estacion")["viajes"]
    for k in (1, 24, 168):
        h[f"lag_{k}"] = g.shift(k)
    h["media_24h"] = g.transform(lambda s: s.shift(1).rolling(24, min_periods=12).mean())
    h["media_7d_misma_hora"] = (h.groupby(["estacion", "hora_dia"])["viajes"]
                                .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean()))

    # objetivos
    h["viajes_siguiente_hora"] = g.shift(-1)
    ocup = pd.read_json(datos / "ocupacion.jsonl", lines=True)
    ocup["hora"] = pd.to_datetime(ocup["ts"])
    ocup = ocup.rename(columns={"estacion": "estacion"})[["estacion", "hora", "bicis"]]
    ocup["vacia"] = (ocup["bicis"] == 0).astype(int)
    ocup["vacia_siguiente_hora"] = ocup.groupby("estacion")["vacia"].shift(-1)
    ocup["bicis_ahora"] = ocup["bicis"]
    h = h.merge(ocup[["estacion", "hora", "bicis_ahora", "vacia_siguiente_hora"]], on=["estacion", "hora"], how="left")
    return h.dropna(subset=["lag_168", "viajes_siguiente_hora"])


def personas(datos: Path) -> pd.DataFrame:
    v = pd.read_csv(datos / "viajes.csv", parse_dates=["inicio"])
    u = pd.read_csv(datos / "usuarios.csv", dtype={"cp": str}, parse_dates=["alta"])
    v["punta"] = v["inicio"].dt.hour.isin([7, 8, 9, 17, 18, 19])
    v["finde"] = v["inicio"].dt.day_of_week >= 5
    p = (v.groupby("usuario")
         .agg(viajes=("id", "size"), minutos_medianos=("minutos", "median"), km_medianos=("km", "median"),
              prop_punta=("punta", "mean"), prop_finde=("finde", "mean"),
              estaciones=("origen", "nunique"), dias_activos=("inicio", lambda s: s.dt.date.nunique()))
         .reset_index().rename(columns={"usuario": "id"}))
    p = p.merge(u[["id", "abono", "nacimiento", "genero", "alta"]], on="id", how="left")
    p["antiguedad_dias"] = (pd.Timestamp("2026-12-31") - p["alta"]).dt.days
    return p.drop(columns=["alta"])


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--datos", default="datos/bruto")
    a.add_argument("--salida", default="datos/modelo")
    args = a.parse_args()
    datos, salida = Path(args.datos), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    h = demanda(datos)
    mes = h["hora"].dt.month
    h[mes <= 8].to_parquet(salida / "demanda_entrenamiento.parquet", index=False)
    h[(mes >= 9) & (mes <= 10)].to_parquet(salida / "demanda_validacion.parquet", index=False)
    h[mes >= 11].to_parquet(salida / "demanda_test.parquet", index=False)
    personas(datos).to_parquet(salida / "personas.parquet", index=False)
    print(f"Escrito en {salida}: {len(h)} filas de demanda y {len(personas(datos))} personas")


if __name__ == "__main__":
    main()
