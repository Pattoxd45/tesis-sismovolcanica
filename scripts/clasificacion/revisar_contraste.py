#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Contraste de la imagen que recibe la red con el recorte de referencia, para cada evento de la traza: cuanto
queda el maximo del evento bajo el maximo de su ventana de 300 s (que fija el color), en que segundo esta ese
maximo, que parte del evento queda bajo el minimo de color y si la ventana tiene huecos del crudo (ceros).
Lo cruza con el acierto de referencia de referencia_traza_eventos.csv.

Uso: python revisar_contraste.py [--salida ~/tesis/resultados/clasificacion/contraste]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "sistema"))
import diagnostico_vt as dv
import sistema_traza as st

lib, er = st.lib, st.er
# tramos de la distancia al maximo de la ventana, en dB (el color cubre RANGO_DB bajo ese maximo)
CORTES_DB = [-np.inf, 10, 20, 30, 40, np.inf]
TRAMOS_DB = ["<10", "10-20", "20-30", "30-40", "40+"]


def medir(crudo, inc, sos):
    filas = []
    for e, r in inc.iterrows():
        lim_a, lim_b = next((x, y) for x, y in lib.LIMITES_TRAMO if x <= r.ini < y)
        w0 = st.ventana_centrada(int(r.ini), int(r.fin), lim_a, lim_b)
        fila = dict(evento=e, id=int(r.id), clase=r.clase, tramo=int(r.tramo), duracion_s=round(r.duracion_s, 1))
        for c in ("Z", "N", "E"):
            x = crudo[c][w0:w0 + st.N_VENTANA]
            db, vmin, vmax = er.espectrograma(x, sos)
            k = er.columnas(r.ini - w0, min(r.fin, w0 + st.N_VENTANA) - w0, db.shape[1])
            col_max = int(np.argmax(db.max(axis=0)))
            centro = er.NPERSEG // 2 + (er.NPERSEG - er.NOVERLAP) * col_max
            fila[f"{c}_bajo_max_db"] = round(vmax - db[:, k].max(), 1)
            fila[f"{c}_parte_bajo_min"] = round(float((db[:, k] < vmin).mean()), 3)
            fila[f"{c}_max_en_s"] = round((w0 + centro - r.ini) / lib.FS, 1)
            fila[f"{c}_ceros"] = round(float((x == 0).mean()), 4)
        filas.append(fila)
    d = pd.DataFrame(filas)
    d["bajo_max_db"] = d[["Z_bajo_max_db", "N_bajo_max_db", "E_bajo_max_db"]].mean(axis=1).round(1)
    d["con_hueco"] = d[["Z_ceros", "N_ceros", "E_ceros"]].max(axis=1) > 0
    d["max_dentro"] = d.Z_max_en_s.between(0, d.duracion_s)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--referencia", default=os.path.join(lib.DIR_TESIS, "resultados", "sistema", "referencia_traza_eventos.csv"))
    ap.add_argument("--salida", default=os.path.join(lib.DIR_TESIS, "resultados", "clasificacion", "contraste"))
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)

    inc = dv.eventos_incluidos(lib.RUTA_EVENTOS)
    sos = butter(er.ORDEN_FILTRO, list(er.BANDA_FILTRO), btype="bandpass", fs=st.FS, output="sos")
    d = medir(st.crudo_alineado(), inc, sos)
    ref = pd.read_csv(args.referencia, keep_default_na=False)
    ref = ref[ref.conjunto == "recorte"]
    ref["bien"] = ref.referencia_bien.astype(str).str.lower().eq("true")
    d = d.merge(ref.groupby("evento").bien.mean().rename("acierto_referencia").reset_index(), on="evento")
    d.to_csv(os.path.join(args.salida, "contraste_eventos.csv"), index=False)

    d["tramo_db"] = pd.cut(d.bajo_max_db, CORTES_DB, labels=TRAMOS_DB)
    t = d.groupby(["clase", "tramo_db"], observed=True).agg(eventos=("evento", "size"),
                                                            acierto=("acierto_referencia", "mean")).round(2)
    h = d.groupby(["clase", "con_hueco"]).agg(eventos=("evento", "size"), acierto=("acierto_referencia", "mean")).round(2)
    texto = "\n".join([
        "Acierto de referencia (15 modelos) por clase y dB del evento bajo el maximo de su ventana (promedio Z, N, E):",
        t.to_string(),
        "\nPor clase, con o sin ceros (huecos del crudo) en la ventana:", h.to_string(),
        f"\nEventos con el maximo de la ventana fuera del evento: {int((~d.max_dentro).sum())} de {len(d)}",
        "\nVT, del peor contraste al mejor:",
        d[d.clase == "VT"].sort_values("bajo_max_db", ascending=False)[
            ["evento", "id", "tramo", "duracion_s", "bajo_max_db", "Z_parte_bajo_min", "Z_max_en_s", "con_hueco",
             "acierto_referencia"]].to_string(index=False)])
    print(texto)
    with open(os.path.join(args.salida, "contraste.txt"), "w") as f:
        f.write(texto + "\n")
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
