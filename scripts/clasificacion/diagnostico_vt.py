#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostico de la caida de VT y del rechazo en la traza continua. Por red, tramo y clase: acierto con el
recorte de referencia y con el del sistema (promedio de los 5 modelos), a que clase van los VT y el rechazo
con el recorte de referencia, y la duracion de cada VT del catalogo de la traza comparada con el rango de los
VT del conjunto publicado. Solo lee resultados ya guardados; no clasifica de nuevo.

Uso: python diagnostico_vt.py   (requiere referencia_traza.py; deja diagnostico_vt.txt en resultados/clasificacion)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "fre3c"))
import fre3c_lib as lib

RES = os.path.join(lib.DIR_TESIS, "resultados")
REFERENCIA = os.path.join(RES, "sistema", "referencia_traza_eventos.csv")
SALIDA = os.path.join(RES, "clasificacion", "diagnostico_vt.txt")
# Rango de duracion de los VT del conjunto publicado (Espinosa-Curilem et al., 2026, Tabla I)
VT_MIN_S, VT_MAX_S = 7.5, 32.1


def tramo(muestra, limites=lib.LIMITES_TRAMO):
    """Numero de tramo (1, 2 o 3) de una muestra de la traza; 0 si cae fuera."""
    for k, (a, b) in enumerate(limites, start=1):
        if a <= muestra < b:
            return k
    return 0


def eventos_incluidos(ruta):
    """Eventos evaluados, en el mismo orden que usa referencia_traza.py, con su tramo y duracion."""
    ev = pd.read_csv(ruta)
    inc = ev[ev.incluido].reset_index(drop=True)
    return inc.assign(tramo=inc.ini.map(tramo), duracion_s=(inc.fin - inc.ini) / lib.FS)


def unir(ref, inc):
    """Agrega tramo y duracion a cada fila de referencia_traza_eventos.csv y comprueba que la clase coincida."""
    d = ref.merge(inc[["clase", "tramo", "duracion_s"]], left_on="evento", right_index=True,
                  suffixes=("", "_catalogo"))
    if not (d.clase == d.clase_catalogo).all():
        raise SystemExit("DETENIDO: el orden de los eventos no coincide con referencia_traza_eventos.csv")
    return d.drop(columns="clase_catalogo")


def acierto_por_tramo(d):
    """Por red, conjunto, tramo y clase del catalogo: eventos y acierto promedio de los 5 modelos."""
    g = d.groupby(["modelo", "conjunto", "tramo", "clase"])
    return pd.DataFrame(dict(eventos=g.evento.nunique(), referencia=g.referencia_bien.mean(),
                             sistema=g.automatico_bien.mean())).reset_index()


def destino(d, clases):
    """Fraccion de predicciones con el recorte de referencia que va a cada clase, por red y tramo."""
    x = d[d.clase.isin(clases)]
    return pd.crosstab([x.modelo, x.conjunto, x.tramo], x.pred_referencia, normalize="index")


def vt_por_duracion(d):
    """Cada VT con su tramo, duracion, si cae dentro del rango publicado y el acierto de referencia por red."""
    x = d[d.clase == "VT"]
    t = x.pivot_table(index=["evento", "tramo", "duracion_s"], columns=["modelo", "conjunto"],
                      values="referencia_bien", aggfunc="mean")
    t.columns = [f"{m}_{c}" for m, c in t.columns]
    t = t.reset_index()
    t["en_rango"] = t.duracion_s.between(VT_MIN_S, VT_MAX_S)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eventos", default=lib.RUTA_EVENTOS)
    ap.add_argument("--referencia", default=REFERENCIA)
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()
    d = unir(pd.read_csv(args.referencia), eventos_incluidos(args.eventos))
    vt = vt_por_duracion(d)
    cols = [c for c in vt.columns if c not in ("evento", "tramo", "duracion_s", "en_rango")]
    partes = [
        "1) Acierto por tramo y clase (promedio de los 5 modelos; sistema = recorte automatico que calza y acierta)",
        acierto_por_tramo(d).round(3).to_string(index=False),
        "\n2) A que clase van los VT con el recorte de referencia, por tramo",
        destino(d, ["VT"]).round(3).to_string(),
        "\n3) A que clase van AV e IC con el recorte de referencia, por tramo",
        destino(d, ["AV", "IC"]).round(3).to_string(),
        f"\n4) Duracion de los VT del catalogo de la traza por tramo (rango publicado: {VT_MIN_S} a {VT_MAX_S} s)",
        vt.groupby("tramo").duracion_s.describe()[["count", "min", "50%", "max"]].round(1).to_string(),
        "\n5) Acierto de referencia de los VT dentro y fuera del rango publicado de duracion",
        vt.groupby("en_rango")[cols].agg(["count", "mean"]).round(3).to_string(),
        "\n6) Cada VT: tramo, duracion y acierto de referencia por red",
        vt.sort_values(["tramo", "duracion_s"]).round(3).to_string(index=False),
    ]
    texto = "\n".join(partes)
    print(texto)
    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with open(args.salida, "w") as f:
        f.write(texto + "\n")
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
