#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento extra 2: configuracion de PhaseNet elegida contando una deteccion con un aviso a 10 s o menos del
inicio del evento (criterio anterior a la interseccion) y su efecto en el sistema completo.

1. Grilla de la tesis (overlap, blinding, stacking y los umbrales de P y S) contada con 10 s.
2. Misma regla de eleccion de la tesis: solo umbrales contra umbrales y ventanas por la rotacion de tramos; dentro,
   la combinacion con menos FP/h que llega a 0,95.
3. La elegida y la de la tesis contadas con 10 s y por interseccion.
4. Recorte por energia, espectrogramas y los 15 modelos de la tesis (sin reentrenar) con la elegida y con la de la
   tesis (control: debe repetir las cifras de la Seccion 3.5).

Uso: python tolerancia_10s.py [--tolerancia 10] [--rehacer-grilla] [--modelos efficientnet_b0] [--sin-clasificar]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import variantes_lib as vl
sys.path.insert(0, os.path.join(AQUI, "..", "fre3c"))
import grilla_fre3c as gr
import interseccion_fre3c as ix

lib, rc, an, st = vl.lib, vl.rc, vl.an, vl.st
FS = vl.FS
FILTRO = "f1_15"
FLUJO = "PhaseNet P y S"
CLAVES = ["overlap", "blinding", "stacking", "P_threshold", "S_threshold", "detection_threshold"]


def datos_traza():
    eventos = pd.read_csv(lib.RUTA_EVENTOS)
    inc = eventos[eventos.incluido].reset_index(drop=True)
    con_senal = eventos[eventos.estado_crudo != "no_coincide"]
    z = np.load(lib.ruta_datos(FILTRO))
    return eventos, inc, con_senal, z["valida"], {c: z[c] for c in ("Z", "N", "E")}


def onsets(picos_p, picos_s, valida):
    # misma union de avisos a 5 s que la tesis (rd.onsets_ps)
    o = lib.agrupar_anclado(np.concatenate([picos_p, picos_s]), rc.TOL)
    return o[valida[o]]


def grilla(tol_s, inc, con_senal, valida, datos):
    """Cada combinacion de ventanas y umbrales contada con +-tol_s del inicio, por tramo y en la traza completa."""
    horas = ix.horas_por_tramo(valida)
    zi, zf = con_senal.ini.to_numpy() - int(tol_s * FS), con_senal.fin.to_numpy()
    m = an.cargar_modelo("phasenet")
    dflt = gr.por_defecto(m)
    dentro, _ = gr.combinaciones("phasenet", dflt)
    guardadas = dict(np.load(lib.ruta_anot("phasenet", FILTRO)))
    filas, t0 = [], time.time()
    for n, (o, b, s) in enumerate(dentro, 1):
        es_def = (o, b, s) == (int(dflt["overlap"]), dflt["blinding"][0], dflt["stacking"])
        curvas = guardadas if es_def else gr.anotar(m, datos, o, b, s)
        pp = {u: lib.disparos_por_tramo(curvas["P"], u)[2] for u in lib.UMBRALES}
        ps = {u: lib.disparos_por_tramo(curvas["S"], u)[2] for u in lib.UMBRALES}
        base = dict(detector=FLUJO, modelo="phasenet", overlap=o, blinding=b, stacking=s, por_defecto=es_def,
                    detection_threshold=np.nan)
        for up in lib.UMBRALES:
            for us in lib.UMBRALES:
                r = lib.evaluar(onsets(pp[up], ps[us], valida), inc, zi, zf, valida, tol_s)
                filas += ix.filas_por_tramo(r, inc, horas, dict(base, P_threshold=up, S_threshold=us))
        print(f"  {n}/{len(dentro)} overlap {o}, blinding {b}, stacking {s} ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(filas)


def elegir(df):
    """Regla de la tesis (configuracion_fre3c.py) para PhaseNet."""
    opciones = {"solo umbrales": df[df.por_defecto], "umbrales y ventanas": df}
    rot = {}
    for nombre, h in opciones.items():
        dr = ix.rotar(h, CLAVES)
        s = dr[(dr.criterio == "meta") & (dr.tramo_medido.astype(str) == "suma")].iloc[0]
        rot[nombre] = (s.k_medido / s.n_medido, s.fp_h_medido, int(s.k_medido), int(s.n_medido))
    opcion = sorted(rot, key=lambda n: (-rot[n][0], rot[n][1], n != "solo umbrales"))[0]
    todos = opciones[opcion]
    e = ix.elegir(todos[todos.tramo.astype(str) == "todos"], "meta")
    cfg = dict(overlap=int(e.overlap), blinding=int(e.blinding), stacking=e.stacking,
               P_threshold=float(e.P_threshold), S_threshold=float(e.S_threshold), por_defecto=bool(e.por_defecto))
    return cfg, opcion, rot, e


def fila_de(df, cfg):
    t = df[df.tramo.astype(str) == "todos"]
    m = ((t.overlap == cfg["overlap"]) & (t.blinding == cfg["blinding"]) & (t.stacking == cfg["stacking"])
         & np.isclose(t.P_threshold, cfg["P_threshold"]) & np.isclose(t.S_threshold, cfg["S_threshold"]))
    return t[m].iloc[0]


def por_interseccion(cfg, inc, con_senal, valida, datos):
    """Deteccion por interseccion de una configuracion en la traza completa, como en la tesis."""
    if cfg.get("por_defecto"):
        curvas = dict(np.load(lib.ruta_anot("phasenet", FILTRO)))
    else:
        curvas = gr.anotar(an.cargar_modelo("phasenet"), datos, cfg["overlap"], cfg["blinding"], cfg["stacking"])
    pi, pf = ix.intervalos_ps(curvas, cfg["P_threshold"], cfg["S_threshold"], {})
    zona = ix.unir(con_senal.ini.to_numpy(), con_senal.fin.to_numpy())
    r = ix.evaluar_interseccion(pi, pf, inc, zona, valida)
    return [f for f in ix.filas_por_tramo(r, inc, ix.horas_por_tramo(valida), {}) if f["tramo"] == "todos"][0]


def texto(nombre, cfg):
    return (f"{nombre}: P {cfg['P_threshold']:.2f}, S {cfg['S_threshold']:.2f}, overlap {cfg['overlap']}, "
            f"blinding {cfg['blinding']}, {cfg['stacking']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerancia", type=float, default=10.0, help="segundos antes o despues del inicio")
    ap.add_argument("--rehacer-grilla", action="store_true", help="vuelve a calcular la grilla aunque este guardada")
    ap.add_argument("--folds", default=st.FOLDS, help="carpeta con los modelos de la tesis")
    ap.add_argument("--modelos", nargs="*", default=None, help="solo estas redes")
    ap.add_argument("--sin-clasificar", action="store_true", help="solo deteccion y recorte")
    args = ap.parse_args()
    tol = args.tolerancia
    eventos, inc, con_senal, valida, datos = datos_traza()

    ruta = os.path.join(lib.DIR_SALIDA, f"grilla_tolerancia_{tol:g}s.csv")
    if os.path.exists(ruta) and not args.rehacer_grilla:
        df = pd.read_csv(ruta)
        print(f"1. GRILLA con +-{tol:g} s: leida de {ruta}")
    else:
        print(f"1. GRILLA con +-{tol:g} s (PhaseNet, todas las combinaciones de ventanas y umbrales)")
        df = grilla(tol, inc, con_senal, valida, datos)
        df.to_csv(ruta, index=False)

    cfg, opcion, rot, e = elegir(df)
    tesis = vl.config_tesis()
    print(f"\n2. ELECCION con la regla de la tesis, contando con +-{tol:g} s")
    for n, (s, fp, k, nn) in rot.items():
        print(f"   rotacion de tramos, {n}: {k}/{nn} = {s:.3f}, {fp:.1f} FP/h")
    print(f"   opcion: {opcion}; {texto('elegida', cfg)}")

    print("\n3. DETECCION EN LA TRAZA COMPLETA (125 volcanicos)")
    f10_t, f10_e = fila_de(df, tesis), fila_de(df, cfg)
    fi_t, fi_e = (por_interseccion(c, inc, con_senal, valida, datos) for c in (tesis, cfg))
    for nombre, c, f10, fi in (("tesis", tesis, f10_t, fi_t), ("elegida con 10 s", cfg, f10_e, fi_e)):
        print(f"   {texto(nombre, c)}\n      con +-{tol:g} s: {f10.k_volc}/{f10.n_volc} = {f10.sens_volc:.3f}, "
              f"{f10.fp_h:.1f} FP/h (VT {f10.k_VT}, LP {f10.k_LP}, TR {f10.k_TR})\n      por interseccion: "
              f"{fi['k_volc']}/{fi['n_volc']} = {fi['sens_volc']:.3f}, {fi['fp_h']:.1f} FP/h "
              f"(VT {fi['k_VT']}, LP {fi['k_LP']}, TR {fi['k_TR']})")

    print("\n4. RECORTE Y SISTEMA COMPLETO EN LA TRAZA (ventanas de 5 minutos, como la tesis)")
    import torch

    disp = torch.device("cpu")
    modelos = None if args.sin_clasificar else vl.modelos_recorte(args.folds, args.modelos)
    crudo = st.crudo_alineado() if modelos is not None else None
    sos = vl.sos_espectrograma()
    horas = valida.sum() / FS / 3600
    filas_r, filas_s, cache = [], [], {}
    for nombre, c in (("tesis", tesis), ("elegida con 10 s", cfg)):
        o, es_s, env, val, t_det = vl.avisos_traza(c)
        ivs, _ = vl.recortes_reglas(o, es_s, env, val)
        filas_r.append(dict(configuracion=nombre, recortes=len(ivs), **vl.iou_traza(ivs, inc)))
        x = filas_r[-1]
        print(f"   {nombre}: {len(ivs)} recortes; IoU >= 0,3: VT {x['VT_k30']}/{x['VT_n']}, LP {x['LP_k30']}/{x['LP_n']}, "
              f"TR {x['TR_k30']}/{x['TR_n']}, volcanicos {x['volcanico_k30']}/{x['volcanico_n']}", flush=True)
        if modelos is not None:
            f, _, seg = vl.sistema(ivs, crudo, con_senal, inc, horas, modelos, sos, disp, cache)
            filas_s += [dict(variante=nombre, **{k: v for k, v in y.items() if k != "matriz"}) for y in f]
            print(f"      clasificacion {seg / 60:.1f} min", flush=True)
    if filas_s:
        cols = (["f1_macro_volcanicas"] + [f"{k}_completo" for k in lib.VOLCANICAS + ["volcanico"]]
                + ["falsas_volcanicas_por_hora"])
        print("\n   Sistema completo; promedio y desviacion de los 5 modelos (la fila 'tesis' debe repetir la Seccion 3.5):")
        print(vl.resumen_redes(filas_s, cols).round(3).to_string())

    os.makedirs(vl.DIR_SALIDA, exist_ok=True)
    with open(os.path.join(vl.DIR_SALIDA, f"configuracion_tolerancia_{tol:g}s.json"), "w") as f:
        json.dump(dict(cfg, opcion=opcion), f, indent=1)
    pd.DataFrame(filas_r).to_csv(os.path.join(vl.DIR_SALIDA, f"tolerancia_{tol:g}s_recorte.csv"), index=False)
    if filas_s:
        pd.DataFrame(filas_s).to_csv(os.path.join(vl.DIR_SALIDA, f"tolerancia_{tol:g}s_sistema.csv"), index=False)
    print(f"\nTablas en {vl.DIR_SALIDA} y {ruta}")


if __name__ == "__main__":
    main()
