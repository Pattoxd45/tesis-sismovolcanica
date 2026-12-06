#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Indice para entrenar con los recortes de los analistas: en desarrollo, una fila por caja del catalogo (inicio y
fin exactos, recortados a la ventana de 300 s, si dentro queda al menos el 30 % de la caja); en test, los recortes automaticos de siempre, para medir como rinde
una red entrenada con cajas al recibir recortes del detector. Aparte, las cajas de test, para el cuadro 2x2. Usa
las mismas columnas del paquete en dB, que en el servidor se reutiliza (carpeta ventanas/).

Uso: python indice_cajas.py   (deja ~/Descargas/clasificacion_cajas.zip)
"""

import argparse
import os
import sys
import zipfile

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "sistema"))
import entrenar_cnn as ec
import paquete_colab as pc
import paquete_db as pdb
import recorte_ventanas_jose as rv

SALIDA = os.path.expanduser("~/Descargas/clasificacion_cajas.zip")
# largo de cada ventana etiquetada
VENTANA_S = 300.0
# parte minima de la caja que debe quedar dentro de la ventana: el IoU con que un recorte toma la clase de su caja
FRACCION_MINIMA = 0.3


def filas_cajas(cajas, ventanas):
    """Una fila por caja de las ventanas usadas, recortada a la ventana, con sus columnas del espectrograma."""
    filas = []
    for v, split in ventanas.items():
        if v not in cajas:
            continue
        for k, r in enumerate(cajas[v].itertuples()):
            if r.clase not in ec.MAPA:
                continue
            a, b = max(0.0, float(r.inicio_rel_s)), min(VENTANA_S, float(r.fin_rel_s))
            if b <= a:
                continue
            c0, c1 = pdb.rango_columnas(a, b, ec.ANCHO_VENTANA)
            total = float(r.fin_rel_s) - float(r.inicio_rel_s)
            filas.append(dict(archivo=f"{v}_caja{k:02d}", ventana=v, split=split, etiqueta=r.clase, tipo_caja=r.tipo_marca,
                              ini_s=a, fin_s=b, dur_s=b - a, dur_caja_s=total, fraccion_dentro=(b - a) / total,
                              recortada=bool(a > r.inicio_rel_s or b < r.fin_rel_s), col_ini=c0, col_fin=c1))
    return pd.DataFrame(filas)


def automaticos_test(idx):
    """Recortes automaticos de test con las mismas columnas que les da paquete_db.py."""
    t = idx[idx.split == "test"].copy()
    cols = [pdb.rango_columnas(a, b, ec.ANCHO_VENTANA) for a, b in zip(t.ini_s, t.fin_s)]
    t["col_ini"], t["col_fin"] = [c[0] for c in cols], [c[1] for c in cols]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indice", default=pc.INDICE)
    ap.add_argument("--splits", default=pc.DIR_SPLITS)
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()

    idx = pd.read_csv(os.path.expanduser(args.indice))
    ventanas = idx.drop_duplicates("ventana").set_index("ventana").split
    todas = pc.indice_con_folds(filas_cajas(rv.cargar_cajas(), ventanas), pc.folds_jose(args.splits))
    poca = todas[todas.fraccion_dentro < FRACCION_MINIMA]
    cajas = todas[todas.fraccion_dentro >= FRACCION_MINIMA].reset_index(drop=True)
    sin_cajas = sorted(set(ventanas.index) - set(cajas.ventana))
    auto = automaticos_test(idx)

    entrenar = pd.concat([cajas[cajas.split == "desarrollo"], auto], ignore_index=True)
    test_cajas = cajas[cajas.split == "test"].reset_index(drop=True)
    print(f"{len(ventanas)} ventanas; {len(todas)} cajas, {int(todas.recortada.sum())} de ellas recortadas al borde de la "
          f"ventana; {len(poca)} quedan fuera por tener dentro menos del {FRACCION_MINIMA:.0%} de su duracion; "
          f"quedan {len(cajas)} ({len(sin_cajas)} ventanas sin cajas)")
    print("\nCajas que quedan fuera por tener poco dentro de la ventana:")
    print(pd.crosstab(poca.etiqueta, poca.split, margins=True, margins_name="total").to_string() if len(poca) else "  ninguna")
    print("\nCajas por clase y parte (desarrollo por fold):")
    print(pd.crosstab(cajas.etiqueta, cajas.fold.astype("object").fillna("test"), margins=True, margins_name="total").to_string())
    print("\nCajas de menos de 5 s (quedan fuera con la duracion minima del protocolo):")
    print(pd.crosstab(cajas.etiqueta, cajas.split, values=(cajas.dur_s < 5).astype(int), aggfunc="sum").to_string())
    print("\nDuracion de las cajas (s), mediana por clase:")
    print(cajas.groupby("etiqueta").dur_s.median().round(1).to_string())
    print(f"\nTest automatico: {len(auto)} recortes ({', '.join(f'{k} {v}' for k, v in auto.etiqueta.value_counts().items())})")

    salida = os.path.expanduser(args.salida)
    raiz = pc.raiz(salida)
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    with zipfile.ZipFile(salida, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{raiz}/indice.csv", entrenar.to_csv(index=False))
        z.writestr(f"{raiz}/indice_test_cajas.csv", test_cajas.to_csv(index=False))
    print(f"\nPaquete en {salida}; en el servidor falta enlazar {raiz}/ventanas a las ventanas del paquete en dB")


if __name__ == "__main__":
    main()
