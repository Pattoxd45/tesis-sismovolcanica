#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprueba si las ventanas de test comparten tiempo con las de desarrollo. Las ventanas de 300 s se
separaron por ventana, no por fecha: si una ventana de test se cruza en el tiempo con una de desarrollo,
parte de su senal se vio al entrenar. Cuenta, para las ventanas que tienen recortes, cuantas de test se
cruzan con alguna de desarrollo y en cuantas el evento principal de test (al centro) cae dentro de una
ventana de desarrollo, por clase. Solo lee archivos ya guardados.

Uso: python solape_particion.py   (deja solape_particion.txt en resultados/clasificacion)
"""

import argparse
import os

import numpy as np
import pandas as pd

RES = os.path.expanduser("~/tesis/resultados")
COBERTURA = os.path.join(RES, "sistema", "cobertura_jose.csv")
INDICE = os.path.join(RES, "sistema", "espectrogramas_recortes.csv")
SALIDA = os.path.join(RES, "clasificacion", "solape_particion.txt")


def ventanas_usadas(cobertura, indice):
    """Ventanas con recortes, con su inicio, fin, clase principal y parte del conjunto."""
    c = cobertura.set_index("evento_principal")
    usadas = indice.drop_duplicates("ventana").set_index("ventana")
    v = c.loc[c.index.intersection(usadas.index), ["inicio_ventana_w", "fin_ventana_w", "clase_principal"]]
    v["split"] = usadas.loc[v.index, "split"]
    return v


def cruces(test, dev):
    """Por ventana de test: si se cruza con alguna de desarrollo y si su centro cae dentro de una."""
    a, b = test.inicio_ventana_w.to_numpy(), test.fin_ventana_w.to_numpy()
    c, d = dev.inicio_ventana_w.to_numpy(), dev.fin_ventana_w.to_numpy()
    centro = (a + b) / 2
    toca, dentro, minimo = [], [], []
    for i in range(len(a)):
        solape = np.minimum(b[i], d) - np.maximum(a[i], c)
        toca.append(bool((solape > 0).any()))
        dentro.append(bool(((c <= centro[i]) & (centro[i] <= d)).any()))
        # separacion al inicio o fin de desarrollo mas cercano (negativa si se cruzan)
        minimo.append(float(np.min(np.maximum(c - b[i], a[i] - d))))
    return test.assign(cruza=toca, centro_en_desarrollo=dentro, separacion_s=minimo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cobertura", default=COBERTURA)
    ap.add_argument("--indice", default=INDICE)
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()
    v = ventanas_usadas(pd.read_csv(args.cobertura), pd.read_csv(args.indice))
    test, dev = v[v.split == "test"], v[v.split != "test"]
    r = cruces(test, dev)
    por_clase = r.groupby("clase_principal").agg(ventanas=("cruza", "size"), se_cruzan=("cruza", "sum"),
                                                 centro_en_desarrollo=("centro_en_desarrollo", "sum"))
    lineas = [
        f"Ventanas con recortes: {len(v)} (desarrollo {len(dev)}, test {len(test)}); valores de split: "
        f"{sorted(v.split.unique())}",
        f"Test que se cruzan con alguna de desarrollo: {int(r.cruza.sum())} ({r.cruza.mean():.3f})",
        f"Test cuyo evento principal cae dentro de una ventana de desarrollo: {int(r.centro_en_desarrollo.sum())} "
        f"({r.centro_en_desarrollo.mean():.3f})",
        "Separacion con la ventana de desarrollo mas cercana (s; negativa si se cruzan), percentiles 5, 25, 50:",
        str(np.percentile(r.separacion_s, [5, 25, 50]).round(1)),
        "\nPor clase del evento principal de test:",
        por_clase.to_string(),
    ]
    texto = "\n".join(lineas)
    print(texto)
    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with open(args.salida, "w") as f:
        f.write(texto + "\n")
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
