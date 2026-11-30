#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Funciones comunes de los experimentos extra (recorte_tremor.py y tolerancia_10s.py): avisos de PhaseNet con
la onda que dio cada uno, recorte por energia con las reglas A y B de la propuesta de tremores, y
clasificacion con los 15 modelos de la tesis en las ventanas de test y en la traza continua.
No se corre solo.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "sistema"))
sys.path.insert(0, os.path.join(AQUI, "..", "clasificacion"))
import recorte_ventanas_jose as rv
import sistema_traza as st

lib, ed, iu, rc, vf, an, ej, ep = rv.lib, rv.ed, rv.iu, rv.rc, rv.vf, rv.an, rv.ej, rv.ep
er, ec = st.er, st.ec
FS = lib.FS
M = int(rc.MARGEN_PREVIO_S * FS)
H = int(rc.CALMA_S * FS)
DIR_SALIDA = rv.DIR_SALIDA
DURACION_MINIMA_S = 5.0


def config_tesis():
    import json

    with open(os.path.join(lib.DIR_SALIDA, "configuracion_elegida.json")) as f:
        return json.load(f)[rv.FLUJO]


def kw_de(cfg):
    return dict(overlap=int(cfg["overlap"]), blinding=(int(cfg["blinding"]), int(cfg["blinding"])),
                stacking=cfg["stacking"])


def avisos_con_onda(av):
    """Avisos agrupados como vf.juntar y, para cada uno, si el pico mas temprano del grupo es de la S."""
    pi, pf, o = vf.juntar(av)
    if not o.size:
        return pi, pf, o, np.zeros(0, dtype=bool)
    p = set(av.pico[av.fase == "P"].tolist())
    # si un pico de P y uno de S caen en la misma muestra, manda la P
    es_s = np.array([int(x) not in p for x in o], dtype=bool)
    return pi, pf, o, es_s


# ---------------- recorte con las reglas A y B ----------------

def evento_nuevo(env, valida, t1, tr):
    """Regla A: la mediana de la envolvente en los 5 s siguientes al aviso es al menos el doble que en los 5 s
    anteriores. Sin datos para comparar se corta, como en el recorte actual."""
    a, b = max(tr[0], t1 - H), min(tr[1], t1 + H)
    antes, despues = env[a:t1][valida[a:t1]], env[t1:b][valida[t1:b]]
    if antes.size < FS or despues.size < FS:
        return True
    return bool(np.median(despues) >= rc.K_RUIDO * np.median(antes))


def inicio_hacia_atras(env, valida, t0, tr, limite_s, fin_prev, k=rc.K_RUIDO):
    """Regla B: fin del ultimo tramo de 5 s bajo el umbral antes del aviso, menos el margen de 2,5 s; la busqueda
    no pasa de limite_s, del inicio del tramo ni del fin del recorte anterior. Sin tramo de calma, el limite."""
    actual = max(tr[0], t0 - M)
    umbral = rc.umbral_ruido(env, valida, t0, k, tr[0])
    if umbral is None:
        return actual
    lo = max(tr[0], t0 - int(round(limite_s * FS)))
    if fin_prev is not None and fin_prev > lo:
        lo = fin_prev
    if t0 - lo < H:
        return actual
    calma = (env[lo:t0] < umbral) & valida[lo:t0]
    c = np.concatenate(([0], np.cumsum(calma)))
    idx = np.flatnonzero(c[H:] - c[:-H] == H)
    ini = lo + int(idx[-1]) + H - M if idx.size else lo
    return min(actual, max(tr[0], ini))


def recortes_reglas(o, es_s, env, valida, regla_a=False, limite_s=None, limites=lib.LIMITES_TRAMO, k=rc.K_RUIDO):
    """Recorte por energia con corte en el aviso siguiente (rc.recortes con corte=True) y, si se piden, la regla A
    (el aviso siguiente corta solo si trae un evento nuevo) y la regla B (inicio hacia atras para avisos de la S).
    Sin reglas da exactamente los recortes de la tesis. Devuelve los recortes y, por recorte, si su aviso es de la S
    y cuantos avisos absorbio."""
    orden = np.argsort(np.asarray(o), kind="stable")
    o = np.asarray(o, dtype=np.int64)[orden]
    es_s = np.asarray(es_s, dtype=bool)[orden]
    ivs, info, fin_prev, i = [], [], None, 0
    while i < o.size:
        t0 = int(o[i])
        tr = rc.tramo_de(t0, limites)
        if tr is None:
            i += 1
            continue
        fin = rc.fin_por_energia(env, valida, t0, k, limites)
        if fin is None:
            i += 1
            continue
        ini = max(tr[0], t0 - M)
        if limite_s is not None and es_s[i]:
            fp = fin_prev if fin_prev is not None and fin_prev >= tr[0] else None
            ini = inicio_hacia_atras(env, valida, t0, tr, limite_s, fp, k)
        j = i + 1
        # mismo alcance que el corte de la tesis: el aviso siguiente corta si llega antes del fin mas el margen
        while j < o.size and o[j] < tr[1] and o[j] - M < fin:
            if regla_a and not evento_nuevo(env, valida, int(o[j]), tr):
                j += 1
                continue
            fin = min(fin, int(o[j]) - M)
            break
        ivs.append((int(ini), int(fin)))
        info.append(dict(aviso=t0, de_s=bool(es_s[i]), absorbidos=int(j - i - 1)))
        fin_prev = fin
        i = j
    return ivs, info


VARIANTES_BASE = {"actual": (False, None), "A": (True, None)}
LIMITES_B_S = [10, 20, 30, 60]


def variantes():
    """Recorte actual, regla A, regla B con cada limite y las dos reglas juntas con cada limite."""
    v = dict(VARIANTES_BASE)
    for L in LIMITES_B_S:
        v[f"B{L}"] = (False, float(L))
    for L in LIMITES_B_S:
        v[f"A+B{L}"] = (True, float(L))
    return v


def variante(nombre):
    v = variantes()
    if nombre not in v:
        raise SystemExit(f"DETENIDO: variante {nombre}; las posibles son {', '.join(v)}")
    return v[nombre]


# ---------------- ventanas de Jose ----------------

def ventanas(split):
    """Ventanas completas de un grupo: 'test' o 'desarrollo' (todo lo que no es test)."""
    reg = pd.read_csv(ej.REGISTRO).set_index("evento")
    ev = ep.completas(ej.REGISTRO)
    return [e for e in ev if (reg.loc[e, "split"] == "test") == (split == "test")]


def procesar_ventana(x, m, kw, up, us, sos):
    """PhaseNet sobre la ventana: intervalos de P y S, avisos con su onda y envolvente (todo dentro de la ventana)."""
    f = {c: sosfiltfilt(sos, np.asarray(x[c], dtype=np.float64)).astype(np.float32) for c in ("Z", "N", "E")}
    n = f["Z"].size
    av = pd.DataFrame(vf.avisos_de_ventana(m.annotate(an.stream_tramo(f, 0, n), **kw), up, us))
    if av.empty:
        av = pd.DataFrame(columns=["fase", "ini", "fin", "pico", "valor"])
    pi, pf, o, es_s = avisos_con_onda(av)
    return pi, pf, o, es_s, rc.envolvente(f["Z"], f["N"], f["E"])


def evaluar_cajas(cajas, ivs, info):
    """Por caja: IoU del recorte que le toca (uno a uno), si ese recorte viene de un aviso de la S y si empieza
    despues de la caja. Ademas, recortes que no quedan emparejados con ninguna caja."""
    cat = [ed.Intervalo(int(a), int(b), c) for a, b, c in zip(cajas.ini, cajas.fin, cajas.clase)]
    det = [ed.Intervalo(int(a), int(b)) for a, b in ivs]
    pares, _, sin_par = ed.emparejar(cat, det, iu.TOCA)
    pos = {id(d): k for k, d in enumerate(det)}
    par = {id(g): (d, v) for g, d, v in pares}
    filas = []
    for g, r in zip(cat, cajas.itertuples()):
        d, v = par.get(id(g), (None, 0.0))
        k = pos[id(d)] if d is not None else None
        filas.append(dict(tipo=r.tipo_marca, clase=r.clase, iou=float(v),
                          de_s=bool(info[k]["de_s"]) if k is not None else False,
                          empieza_tarde=bool(d.ini > g.ini) if d is not None else False))
    return filas, len(sin_par)


def espectro_ventana(x, sos_esp):
    """Espectrograma de Z, N y E de la ventana completa y su rango de color, como espectrogramas_recortes.py."""
    esp = {c: er.espectrograma(x[c], sos_esp) for c in ("Z", "N", "E")}
    return {c: v[0] for c, v in esp.items()}, {c: (v[1], v[2]) for c, v in esp.items()}


def imagen_recorte(esp, a, b):
    dbs, lims = esp
    return er.imagen(dbs, lims, er.columnas(a, b, dbs["Z"].shape[1]))


def sos_espectrograma():
    return butter(er.ORDEN_FILTRO, list(er.BANDA_FILTRO), btype="bandpass", fs=FS, output="sos")


# ---------------- clasificacion con cache ----------------

def modelos_recorte(folds, redes=None):
    """Los 5 modelos de cada red entrenados con el recorte (sin los de ventana fija)."""
    m = st.modelos_guardados(folds, redes)
    m = {k: v for k, v in m.items() if not k[1].startswith("fijo")}
    incompletos = {k: len(v) for k, v in m.items() if len(v) != 5}
    if not m or incompletos:
        raise SystemExit(f"DETENIDO: faltan modelos en {folds}: {incompletos or 'ninguno'}")
    return m


def nombres(modelos):
    """(red, fold, nombre en la cache) de cada modelo."""
    return [(m, cfg["fold"], f"{m}_fold{cfg['fold']}") for (m, _), lista in sorted(modelos.items())
            for cfg, _ in sorted(lista, key=lambda x: x[0]["fold"])]


def predecir(modelos, claves, imgs, cache, disp):
    """Clase predicha por cada modelo para cada imagen; una imagen con la misma clave que una ya clasificada no se
    vuelve a clasificar (mismo recorte en la misma ventana da la misma imagen)."""
    out, t = {}, time.perf_counter()
    for (modelo, conjunto), lista in sorted(modelos.items()):
        for cfg, pesos in sorted(lista, key=lambda x: x[0]["fold"]):
            nombre = f"{modelo}_fold{cfg['fold']}"
            c = cache.setdefault(nombre, {})
            nuevos = [i for i, kk in enumerate(claves) if kk not in c]
            if nuevos:
                p = st.clasificar(cfg, pesos, [imgs[i] for i in nuevos], disp).argmax(1)
                c.update({claves[i]: int(v) for i, v in zip(nuevos, p)})
            out[(modelo, cfg["fold"])] = np.array([c[kk] for kk in claves], dtype=np.int64)
    return out, time.perf_counter() - t


def metricas_test(etq, pred):
    """Como la evaluacion de test de la tesis: eventos de Jose con IoU >= 0,3 y 5 s o mas (VT, LP, TR y rechazo);
    los sin caja de 5 s o mas, por la parte que se llama volcanica."""
    largo = (etq.dur_s >= DURACION_MINIMA_S).to_numpy()
    evento = etq.etiqueta.isin(["VT", "LP", "TR", "AV", "IC"]).to_numpy() & largo
    sin = (etq.etiqueta == "sin caja").to_numpy() & largo
    y = etq.etiqueta[evento].map(ec.MAPA).map({k: i for i, k in enumerate(ec.CLASES)}).to_numpy()
    m = ec.metricas(ec.matriz(y, pred[evento]))
    vol = np.isin(pred, [ec.CLASES.index(k) for k in ec.VOLCANICAS])
    out = dict(f1_macro_volcanicas=m["f1_macro_volcanicas"], sin_caja_volcanicos=float(vol[sin].mean()) if sin.any() else np.nan,
               n_sin_caja=int(sin.sum()))
    for k in ec.CLASES:
        out[f"{k}_sensibilidad"], out[f"{k}_f1"], out[f"{k}_n"] = m[k]["sensibilidad"], m[k]["f1"], m[k]["n"]
    return out


def resumen_redes(filas, columnas):
    """Promedio y desviacion de los 5 modelos de cada red."""
    d = pd.DataFrame(filas)
    g = d.groupby(["variante", "modelo"])[columnas]
    return pd.concat({"promedio": g.mean(), "desviacion": g.std(ddof=1)}, axis=1)


# ---------------- traza continua ----------------

def avisos_traza(cfg):
    """PhaseNet en ventanas de 5 minutos sobre la traza, como sistema_traza.py, con la onda de cada aviso."""
    kw = kw_de(cfg)
    z = np.load(lib.ruta_datos(vf.FILTRO))
    valida, datos = z["valida"], {c: z[c] for c in ("Z", "N", "E")}
    m = an.cargar_modelo("phasenet")
    t = time.perf_counter()
    filas = []
    for a, b in vf.br.generar_ventanas(lib.N_TOTAL, lib.CORTES):
        filas += vf.avisos_de_ventana(m.annotate(vf.an.stream_tramo(datos, a, b), **kw), cfg["P_threshold"],
                                      cfg["S_threshold"])
    _, _, o, es_s = avisos_con_onda(pd.DataFrame(filas))
    ok = valida[o]
    env = rc.envolvente(datos["Z"], datos["N"], datos["E"])
    return o[ok], es_s[ok], env, valida, time.perf_counter() - t


def iou_traza(ivs, inc):
    """Volcanicos de la traza con IoU >= 0,3 y >= 0,5, por clase, como en la Seccion 3.2."""
    pe = pd.DataFrame(iu.por_evento("x", ivs, inc))
    out = {}
    for c in lib.VOLCANICAS + ["volcanico"]:
        v = pe[pe.clase.isin(lib.VOLCANICAS)] if c == "volcanico" else pe[pe.clase == c]
        out[f"{c}_k30"], out[f"{c}_k50"], out[f"{c}_n"] = int((v.iou >= 0.3).sum()), int((v.iou >= 0.5).sum()), len(v)
    return out


def sistema(ivs, crudo, eventos, inc, horas, modelos, sos, disp, cache):
    """Sistema completo en la traza con los recortes dados: por modelo, las metricas de sistema_traza.py."""
    # 60 s: la ventana fija de la tesis; aqui solo se usa la imagen del recorte
    rec, _, info = st.imagenes(crudo, ivs, lib.LIMITES_TRAMO, sos, 60.0)
    etq = pd.concat([st.etiquetas(eventos, ivs), pd.DataFrame(info)], axis=1)
    pred, seg = predecir(modelos, [(a, b) for a, b in ivs], rec, cache, disp)
    filas = [dict(modelo=mo, fold=fo, **st.metricas(p, etq, inc, ivs, horas)) for (mo, fo), p in pred.items()]
    return filas, etq, seg
