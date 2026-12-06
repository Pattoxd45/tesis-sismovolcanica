#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cuadro 2x2 del experimento de las cajas: evalua los modelos guardados de una carpeta de folds_cnn.py (los entrenados
con recortes automaticos o con las cajas de los analistas) sobre las cajas de test, y junta ese resultado con el de
los recortes automaticos de test que ya guardo cada JSON. Solo usa los modelos del recorte (no la ventana fija).

Uso: python evaluar_test_cajas.py --datos ~/cnn/clasificacion_cajas --folds ~/cnn/resultados/folds --nombre automatico
     (deja test_cajas_<nombre>.csv y su resumen en la carpeta de folds)
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import entrenar_cnn as ec


def modelos(carpeta):
    """(configuracion, metricas de test automatico, ruta de pesos) de cada modelo del recorte con JSON y pesos."""
    out = []
    for ruta in sorted(glob.glob(os.path.join(carpeta, "*.json"))):
        r = json.load(open(ruta))
        if "test" in r and r["configuracion"].get("conjunto") == "recorte" and os.path.exists(ruta[:-5] + ".pt"):
            out.append((r["configuracion"], r["test"], ruta[:-5] + ".pt"))
    return out


def plano(m):
    """F1 macro y sensibilidad y F1 de cada clase, en columnas."""
    d = dict(f1_macro_volcanicas=m["f1_macro_volcanicas"])
    for k in ec.CLASES:
        d[f"{k}_sensibilidad"], d[f"{k}_f1"] = m[k]["sensibilidad"], m[k]["f1"]
    return d


def evaluar_modelo(cfg, pesos, datos, cajas, disp, trabajadores):
    sub = cajas[cajas.dur_s >= cfg["duracion_minima"]] if cfg.get("duracion_minima") else cajas
    red = ec.construir(cfg["modelo"], len(ec.CLASES), False, cfg.get("dropout"))[0]
    red.load_state_dict(torch.load(pesos, map_location="cpu"))
    red.to(disp)
    prob = torch.sigmoid if cfg.get("probabilidad") == "sigmoide" else (lambda z: torch.softmax(z, 1))
    carga = DataLoader(ec.RecortesDB(os.path.join(datos, "ventanas"), sub, ("col_ini", "col_fin"), cfg["tamano"],
                                     cfg["mean"], cfg["std"]), batch_size=64, shuffle=False, num_workers=trabajadores)
    return ec.evaluar(ec.predecir(red, carga, disp, prob), sub), len(cajas) - len(sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True, help="carpeta con ventanas/ e indice_test_cajas.csv")
    ap.add_argument("--folds", required=True, help="carpeta con los JSON y pesos de folds_cnn.py")
    ap.add_argument("--nombre", required=True, help="como se entrenaron esos modelos: automatico o cajas")
    ap.add_argument("--trabajadores", type=int, default=3)
    args = ap.parse_args()

    cajas = pd.read_csv(os.path.join(args.datos, "indice_test_cajas.csv"))
    cajas = cajas[cajas.etiqueta.isin(ec.MAPA)].copy()
    cajas["y"] = cajas.etiqueta.map(ec.MAPA).map({k: i for i, k in enumerate(ec.CLASES)})
    lista = modelos(args.folds)
    if not lista:
        raise SystemExit(f"DETENIDO: no hay modelos del recorte con JSON y pesos en {args.folds}")
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(lista)} modelos; {len(cajas)} cajas de test ({', '.join(f'{k} {v}' for k, v in cajas.etiqueta.value_counts().items())}); {disp}")

    filas = []
    for cfg, test_auto, pesos in lista:
        m, cortas = evaluar_modelo(cfg, pesos, args.datos, cajas, disp, args.trabajadores)
        base = dict(entrenado=args.nombre, modelo=cfg["modelo"], fold=cfg["fold"])
        filas.append(dict(base, prueba="automatico", **plano(test_auto)))
        filas.append(dict(base, prueba="cajas", cajas_cortas_fuera=cortas, **plano(m)))
        print(f"  {cfg['modelo']} fold {cfg['fold']}: F1 macro con recortes automaticos {test_auto['f1_macro_volcanicas']:.3f}, "
              f"con cajas {m['f1_macro_volcanicas']:.3f}", flush=True)

    d = pd.DataFrame(filas)
    met = [c for c in d.columns if c.endswith(("_sensibilidad", "_f1")) or c == "f1_macro_volcanicas"]
    g = d.groupby(["entrenado", "modelo", "prueba"])[met]
    resumen = pd.concat({"promedio": g.mean(), "desviacion": g.std(ddof=1), "minimo": g.min(), "maximo": g.max()},
                        names=["estadistico"]).reset_index()
    d.to_csv(os.path.join(args.folds, f"test_cajas_{args.nombre}.csv"), index=False)
    resumen.to_csv(os.path.join(args.folds, f"test_cajas_{args.nombre}_resumen.csv"), index=False)
    cols = ["f1_macro_volcanicas"] + [f"{k}_sensibilidad" for k in ec.CLASES]
    print("\nPromedio (desviacion) de los 5 modelos:")
    p = resumen[resumen.estadistico == "promedio"].set_index(["modelo", "prueba"])[cols]
    s = resumen[resumen.estadistico == "desviacion"].set_index(["modelo", "prueba"])[cols]
    print(p.round(3).astype(str).add(" (").add(s.round(3).astype(str)).add(")").to_string())
    print(f"\nGuardado en {args.folds}/test_cajas_{args.nombre}.csv y _resumen.csv")


if __name__ == "__main__":
    main()
