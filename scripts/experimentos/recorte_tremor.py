#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento extra 3: propuesta de recorte de tremores (reglas A y B sobre el recorte por energia de la tesis).

--etapa diseno: solo ventanas de desarrollo. Recorte actual, regla A, regla B con limite de 10, 20, 30 y 60 s, y
las dos juntas; IoU por clase, recortes por ventana y recortes de avisos de la S que empiezan tarde. Elige la
variante con mas volcanicos principales con IoU >= 0,3 (empate: menos recortes).
--etapa evaluacion --variante X: una sola vez, recorte actual y la variante X en las ventanas de test y en la traza;
IoU y clasificacion con los 15 modelos de la tesis (sin reentrenar). El recorte actual sirve de control: debe
repetir las cifras de la tesis.

Uso: python recorte_tremor.py --etapa diseno [--limite 50]
     python recorte_tremor.py --etapa evaluacion --variante A+B30 [--modelos efficientnet_b0] [--sin-clasificar]
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import variantes_lib as vl

lib, rv, rc, st = vl.lib, vl.rv, vl.rc, vl.st
FS = vl.FS
ETIQUETAS_CLASIFICADAS = ["VT", "LP", "TR", "AV", "IC", "sin caja"]
# imagenes por tanda de clasificacion
TANDA = 4000


def resumen_cajas(c, v, variante):
    """Una fila por variante: cajas principales con IoU >= 0,3 por clase, volcanicos con 0,3 y 0,5, todas las cajas,
    recortes y sin caja por ventana, y avisos de la S que empiezan tarde."""
    pr = c[c.tipo == "PRINCIPAL"]
    vol, vol_t = pr[pr.clase.isin(lib.VOLCANICAS)], c[c.clase.isin(lib.VOLCANICAS)]
    out = dict(variante=variante)
    for k in lib.CLASES:
        x = pr[pr.clase == k]
        out[f"{k}_k30"], out[f"{k}_n"] = int((x.iou >= 0.3).sum()), len(x)
    out.update(volc_k30=int((vol.iou >= 0.3).sum()), volc_k50=int((vol.iou >= 0.5).sum()), volc_n=len(vol),
               todas_volc_k30=int((vol_t.iou >= 0.3).sum()), todas_volc_n=len(vol_t),
               recortes=int(v.recortes.sum()), recortes_por_ventana=float(v.recortes.mean()),
               sin_caja_por_ventana=float(v.sin_caja.sum() / len(v)), absorbidos=int(v.absorbidos.sum()),
               de_s=int((vol.de_s & (vol.iou > 0)).sum()), de_s_tarde=int((vol.de_s & vol.empieza_tarde).sum()))
    return out


def imprimir(r):
    print(f"   {'variante':<8} {'VT':>9} {'LP':>9} {'TR':>9} {'AV':>9} {'IC':>9} {'volc 0,3':>12} {'volc 0,5':>9} "
          f"{'todas 0,3':>11} {'rec/vent':>8} {'sin caja/v':>10} {'absorb':>6} {'S tarde':>9}")
    for x in r.itertuples():
        kn = lambda k: f"{getattr(x, f'{k}_k30')}/{getattr(x, f'{k}_n')}"
        print(f"   {x.variante:<8} {kn('VT'):>9} {kn('LP'):>9} {kn('TR'):>9} {kn('AV'):>9} {kn('IC'):>9} "
              f"{x.volc_k30:>5}/{x.volc_n:<4}={x.volc_k30 / x.volc_n:.3f} {x.volc_k50 / x.volc_n:>9.3f} "
              f"{x.todas_volc_k30 / x.todas_volc_n:>11.3f} {x.recortes_por_ventana:>8.2f} {x.sin_caja_por_ventana:>10.2f} "
              f"{x.absorbidos:>6} {x.de_s_tarde:>4}/{x.de_s:<4}")


def recorrer(ev, variantes, cajas, cfg, por_ventana=None):
    """PhaseNet una vez por ventana y todas las variantes de recorte. por_ventana(e, x, ivs_por_variante, etq) se
    llama en cada ventana (para clasificar). Comprueba que el recorte actual sea el de la tesis."""
    kw, up, us = vl.kw_de(cfg), cfg["P_threshold"], cfg["S_threshold"]
    m = vl.an.cargar_modelo("phasenet")
    sos = lib.sos_filtro(lib.FILTROS[rv.FILTRO])
    filas_c, filas_v, distintas, t0 = [], [], 0, time.time()
    for k, e in enumerate(ev, 1):
        w = np.load(os.path.join(vl.ej.DIR_SALIDA, f"{e}_zne.npz"))
        x = {c: w[c] for c in ("Z", "N", "E")}
        n = x["Z"].size
        _, _, o, es_s, env = vl.procesar_ventana(x, m, kw, up, us, sos)
        valida = np.ones(n, dtype=bool)
        ref = rc.recortes(o, env, valida, rc.K_RUIDO, corte=True, limites=[(0, n)])
        ivs_var = {}
        for nombre, (ra, L) in variantes.items():
            ivs, info = vl.recortes_reglas(o, es_s, env, valida, ra, L, limites=[(0, n)])
            if nombre == "actual" and [tuple(map(int, iv)) for iv in ref] != ivs:
                distintas += 1
            fc, sin_par = vl.evaluar_cajas(cajas[e], ivs, info)
            filas_c += [dict(variante=nombre, ventana=e, **f) for f in fc]
            filas_v.append(dict(variante=nombre, ventana=e, recortes=len(ivs), sin_caja=sin_par,
                                absorbidos=sum(i["absorbidos"] for i in info)))
            ivs_var[nombre] = ivs
        if por_ventana is not None:
            por_ventana(e, x, ivs_var)
        if k % 500 == 0:
            print(f"  {k}/{len(ev)} ventanas en {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"  {len(ev)} ventanas en {(time.time() - t0) / 60:.1f} min; recorte actual distinto del de la tesis en "
          f"{distintas} ventanas (debe ser 0)")
    return pd.DataFrame(filas_c), pd.DataFrame(filas_v)


def diseno(args):
    cfg = vl.config_tesis()
    ev = vl.ventanas("desarrollo")
    if args.limite:
        ev = ev[:args.limite]
    var = vl.variantes()
    print(f"DISENO en {len(ev)} ventanas de desarrollo; PhaseNet P {cfg['P_threshold']}, S {cfg['S_threshold']}; "
          f"variantes: {', '.join(var)}")
    c, v = recorrer(ev, var, rv.cargar_cajas(), cfg)
    r = pd.DataFrame([resumen_cajas(c[c.variante == n], v[v.variante == n], n) for n in var])
    print("\nCajas principales con IoU >= 0,3 por clase; volcanicos con 0,3 y 0,5; todas las cajas volcanicas con 0,3;")
    print("recortes y sin caja por ventana; avisos absorbidos por la regla A; recortes de avisos de la S que empiezan tarde")
    imprimir(r)
    e = r.sort_values(["volc_k30", "recortes"], ascending=[False, True]).iloc[0]
    a = r[r.variante == "actual"].iloc[0]
    print(f"\nVariante elegida: {e.variante} ({e.volc_k30}/{e.volc_n} volcanicos con IoU >= 0,3; actual {a.volc_k30}). "
          f"VT {e.VT_k30 - a.VT_k30:+d}, LP {e.LP_k30 - a.LP_k30:+d}, TR {e.TR_k30 - a.TR_k30:+d} respecto del actual")
    os.makedirs(vl.DIR_SALIDA, exist_ok=True)
    c.to_csv(os.path.join(vl.DIR_SALIDA, "recorte_tremor_diseno_cajas.csv"), index=False)
    r.to_csv(os.path.join(vl.DIR_SALIDA, "recorte_tremor_diseno.csv"), index=False)
    print(f"Tablas en {vl.DIR_SALIDA}")


def evaluacion(args):
    import torch

    cfg = vl.config_tesis()
    var = {"actual": vl.variante("actual"), args.variante: vl.variante(args.variante)}
    disp = torch.device("cpu")
    modelos = None if args.sin_clasificar else vl.modelos_recorte(args.folds, args.modelos)
    sos_esp = vl.sos_espectrograma()
    cajas = rv.cargar_cajas()

    # 1. ventanas de test
    ev = vl.ventanas("test")
    if args.limite:
        ev = ev[:args.limite]
    print(f"1. VENTANAS DE TEST ({len(ev)}): actual y {args.variante}")
    pendientes, buf, cache, t_clas = [], {}, {}, [0.0]

    def vaciar():
        # se clasifica por tandas: cargar los pesos de cada modelo por ventana seria muy lento
        if buf:
            k = list(buf)
            _, seg = vl.predecir(modelos, k, [buf[x] for x in k], cache, disp)
            t_clas[0] += seg
            buf.clear()

    n_mod = vl.nombres(modelos) if modelos is not None else []

    def clasificar_ventana(e, x, ivs_var):
        if modelos is None:
            return
        esp = vl.espectro_ventana(x, sos_esp)
        for nombre, ivs in ivs_var.items():
            if not ivs:
                continue
            etq = pd.DataFrame(vl.er.etiquetar(cajas[e], ivs))
            etq["dur_s"] = [(b - a) / FS for a, b in ivs]
            usar = (etq.etiqueta.isin(ETIQUETAS_CLASIFICADAS) & (etq.dur_s >= vl.DURACION_MINIMA_S)).to_numpy()
            idx = np.flatnonzero(usar)
            claves = [(e, *ivs[i]) for i in idx]
            for i, k in zip(idx, claves):
                if k not in buf and not all(k in cache.get(n, {}) for _, _, n in n_mod):
                    buf[k] = vl.imagen_recorte(esp, *ivs[i])
            pendientes.append((nombre, len(ivs), idx, claves, etq))
        if len(buf) >= TANDA:
            vaciar()

    c, v = recorrer(ev, var, cajas, cfg, clasificar_ventana)
    r = pd.DataFrame([resumen_cajas(c[c.variante == n], v[v.variante == n], n) for n in var])
    imprimir(r)
    filas_t = []
    if modelos is not None:
        vaciar()
        print(f"   clasificacion: {t_clas[0] / 60:.1f} min")
        rechazo = vl.ec.CLASES.index("rechazo")
        for nombre in var:
            mine = [p for p in pendientes if p[0] == nombre]
            etq = pd.concat([p[4] for p in mine], ignore_index=True)
            for modelo, fold, n in vl.nombres(modelos):
                partes = []
                for _, largo, idx, claves, _ in mine:
                    # lo que no se clasifica (cortos y "fuera") no entra en las metricas
                    full = np.full(largo, rechazo, dtype=np.int64)
                    full[idx] = [cache[n][k] for k in claves]
                    partes.append(full)
                filas_t.append(dict(variante=nombre, modelo=modelo, fold=fold,
                                    **vl.metricas_test(etq, np.concatenate(partes))))
        cols = ["f1_macro_volcanicas"] + [f"{k}_sensibilidad" for k in vl.ec.CLASES] + ["sin_caja_volcanicos"]
        print("\n   Test (eventos de Jose con IoU >= 0,3 y 5 s o mas); promedio y desviacion de los 5 modelos:")
        print(vl.resumen_redes(filas_t, cols).round(3).to_string())
        n = pd.DataFrame(filas_t).groupby("variante")[[f"{k}_n" for k in vl.ec.CLASES] + ["n_sin_caja"]].first()
        print("\n   Recortes evaluados por clase (la tesis: VT 336, LP 676, TR 244, rechazo 320; sin caja 2.420):")
        print(n.to_string())

    # 2. traza continua
    print(f"\n2. TRAZA CONTINUA: actual y {args.variante}")
    o, es_s, env, valida, t_det = vl.avisos_traza(cfg)
    eventos = pd.read_csv(lib.RUTA_EVENTOS)
    con_senal = eventos[eventos.estado_crudo != "no_coincide"]
    inc = eventos[eventos.incluido].reset_index(drop=True)
    horas = valida.sum() / FS / 3600
    filas_r, filas_s, cache_traza = [], [], {}
    crudo = st.crudo_alineado() if modelos is not None else None
    for nombre, (ra, L) in var.items():
        ivs, info = vl.recortes_reglas(o, es_s, env, valida, ra, L)
        if nombre == "actual":
            ruta = os.path.join(st.SALIDA, "ventanas_recortes.csv")
            if os.path.exists(ruta):
                prev = pd.read_csv(ruta)
                print(f"   recorte actual igual al de la tesis: {'si' if list(zip(prev.ini, prev.fin)) == ivs else 'NO'}")
        filas_r.append(dict(variante=nombre, recortes=len(ivs), absorbidos=sum(i["absorbidos"] for i in info),
                            **vl.iou_traza(ivs, inc)))
        if modelos is not None:
            f, _, seg = vl.sistema(ivs, crudo, con_senal, inc, horas, modelos, sos_esp, disp, cache_traza)
            filas_s += [dict(variante=nombre, **x) for x in f]
            print(f"   {nombre}: clasificacion {seg / 60:.1f} min", flush=True)
    rt = pd.DataFrame(filas_r)
    for x in rt.itertuples():
        print(f"   {x.variante:<8} {x.recortes} recortes ({x.absorbidos} avisos absorbidos); IoU >= 0,3: VT {x.VT_k30}/{x.VT_n}, "
              f"LP {x.LP_k30}/{x.LP_n}, TR {x.TR_k30}/{x.TR_n}, volcanicos {x.volcanico_k30}/{x.volcanico_n}; "
              f"IoU >= 0,5: volcanicos {x.volcanico_k50}")
    if filas_s:
        cols = (["f1_macro_volcanicas"] + [f"{k}_completo" for k in lib.VOLCANICAS + ["volcanico"]]
                + ["falsas_volcanicas_por_hora"])
        print("\n   Sistema completo en la traza; promedio y desviacion de los 5 modelos:")
        print(vl.resumen_redes([{k: v for k, v in x.items() if k != "matriz"} for x in filas_s], cols).round(3).to_string())

    os.makedirs(vl.DIR_SALIDA, exist_ok=True)
    base = os.path.join(vl.DIR_SALIDA, "recorte_tremor_evaluacion")
    r.to_csv(base + "_test_iou.csv", index=False)
    rt.to_csv(base + "_traza_iou.csv", index=False)
    if filas_t:
        pd.DataFrame(filas_t).to_csv(base + "_test_clasificacion.csv", index=False)
    if filas_s:
        pd.DataFrame(filas_s).drop(columns=["matriz"]).to_csv(base + "_traza_sistema.csv", index=False)
    print(f"\nTablas en {vl.DIR_SALIDA} (recorte_tremor_evaluacion_*.csv)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", required=True, choices=["diseno", "evaluacion"])
    ap.add_argument("--variante", help="la elegida en el diseno, por ejemplo A+B30")
    ap.add_argument("--limite", type=int, default=None, help="solo las primeras N ventanas, para probar")
    ap.add_argument("--folds", default=st.FOLDS, help="carpeta con los modelos de la tesis")
    ap.add_argument("--modelos", nargs="*", default=None, help="solo estas redes")
    ap.add_argument("--sin-clasificar", action="store_true", help="solo recortes e IoU")
    args = ap.parse_args()
    if args.etapa == "diseno":
        diseno(args)
    else:
        if not args.variante:
            raise SystemExit("DETENIDO: --variante es obligatoria en la evaluacion")
        evaluacion(args)


if __name__ == "__main__":
    main()
