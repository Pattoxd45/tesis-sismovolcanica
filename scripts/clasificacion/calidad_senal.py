#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calidad de la senal de los eventos en test y en la traza, cruzada con el acierto del clasificador. Razon
senal/ruido (SNR) de dos formas, en Z filtrada 1-15 Hz: como en Soto (2016), magnitud media del evento sobre la
de 3 s de ruido, de 4,5 a 1,5 s antes de su inicio; y como en Espinosa-Curilem et al. (2026), potencia del
evento sobre la de una ventana de igual largo justo antes, en dB. Contraste de la imagen del recorte: dB de su maximo bajo el maximo de su
ventana de 300 s (promedio de Z, N y E). En los dos lados la unidad es el recorte automatico que calza con su
evento, con el acierto de los 15 modelos del recorte; en la traza se agrega el recorte de referencia.

Uso: python calidad_senal.py [--salida ~/tesis/resultados/clasificacion/calidad]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "sistema"))
import diagnostico_eventos as de
import sistema_traza as st

lib, er, dv = st.lib, st.er, de.dv
rv = er.rv
FS = lib.FS
N = st.N_VENTANA
# ruido de Soto (2016): las 300 muestras de la -451 a la -150 respecto del inicio del evento
RUIDO = (-451, -150)
# umbral de SNR que eligio Soto (2016) para su detector
UMBRAL_SOTO = 2.0
# Espinosa-Curilem et al. (2026) descartan las estaciones bajo 0,5 dB
UMBRAL_CURILEM_DB = 0.5
CORTES_DB_SNR = [-np.inf, 0.5, 5, 10, 20, np.inf]
TRAMOS_DB_SNR = ["<0,5", "0,5-5", "5-10", "10-20", "20+"]
CORTES_SNR = [0, 1.5, 2, 3, 5, np.inf]
TRAMOS_SNR = ["<1,5", "1,5-2", "2-3", "3-5", "5+"]
CORTES_DB = [-np.inf, 10, 20, np.inf]
TRAMOS_DB = ["<10", "10-20", "20+"]
CLASES = ["VT", "LP", "TR", "AV", "IC"]


def snr_soto(z, ini, fin, ocupado, hueco):
    """SNR de Soto (2016) en la senal filtrada z; NaN si el ruido sale de z, toca otro evento o un hueco."""
    a, b = ini + RUIDO[0], ini + RUIDO[1]
    if a < 0 or b > len(z) or fin <= ini or ocupado[a:b].any() or hueco[a:b].any():
        return np.nan
    ruido = np.abs(z[a:b]).mean()
    return float(np.abs(z[max(ini, 0):min(fin, len(z))]).mean() / ruido) if ruido > 0 else np.nan


def snr_curilem(z, ini, fin, ocupado, hueco):
    """SNR de Espinosa-Curilem et al. (2026), en dB: potencia del evento sobre la de una ventana de igual largo
    justo antes; NaN si esa ventana sale de z, toca otro evento o un hueco."""
    a = ini - (fin - ini)
    if a < 0 or fin <= ini or fin > len(z) or ocupado[a:ini].any() or hueco[a:ini].any():
        return np.nan
    ruido = np.mean(z[a:ini] ** 2)
    return float(10 * np.log10(np.mean(z[ini:fin] ** 2) / ruido)) if ruido > 0 else np.nan


def contraste(x, sos, a, b):
    """dB del maximo del recorte [a, b) bajo el maximo de su ventana x, promedio de Z, N y E."""
    out = []
    for c in ("Z", "N", "E"):
        db, _, vmax = er.espectrograma(x[c], sos)
        out.append(vmax - db[:, er.columnas(a, b, db.shape[1])].max())
    return float(np.mean(out))


def mascara(n, intervalos):
    m = np.zeros(n, dtype=bool)
    for a, b in intervalos:
        m[max(0, a):max(0, min(n, b))] = True
    return m


def test(folds, sos):
    d = de.predicciones_test(folds)
    d = d[d.etiqueta.isin(de.MAPA)]
    acierto = d.assign(bien=d.prediccion == d.etiqueta.map(de.MAPA)).groupby("archivo").bien.mean()
    idx = pd.read_csv(de.INDICE)
    idx = idx[idx.archivo.isin(acierto.index)]
    cajas = rv.cargar_cajas()
    filas = []
    for e, g in idx.groupby("ventana"):
        w = np.load(os.path.join(rv.ej.DIR_SALIDA, f"{e}_zne.npz"))
        x = {c: np.asarray(w[c], dtype=np.float64) for c in ("Z", "N", "E")}
        z, hueco, cj = sosfiltfilt(sos, x["Z"]), x["Z"] == 0, cajas[e]
        for r in g.itertuples():
            a, b = int(round(r.ini_s * FS)), int(round(r.fin_s * FS))
            c = cj[cj.clase == r.etiqueta]
            if c.empty:
                continue
            iou = (np.clip(np.minimum(c.fin, b) - np.maximum(c.ini, a), 0, None)
                   / (np.maximum(c.fin, b) - np.minimum(c.ini, a)))
            j = c.index[int(np.argmax(iou.to_numpy()))]
            ini, fin = int(cj.ini[j]), int(cj.fin[j])
            ocupado = mascara(len(z), [(int(p), int(q)) for k, (p, q) in enumerate(zip(cj.ini, cj.fin)) if k != j])
            filas.append(dict(lado="test", unidad=r.archivo, clase=r.etiqueta, dur_s=(fin - ini) / FS,
                              snr=snr_soto(z, ini, fin, ocupado, hueco),
                              snr_db=snr_curilem(z, ini, fin, ocupado, hueco), contraste_db=contraste(x, sos, a, b),
                              acierto=float(acierto[r.archivo])))
    return pd.DataFrame(filas)


def traza(sos, referencia, recortes):
    inc = dv.eventos_incluidos(lib.RUTA_EVENTOS)
    todos = pd.read_csv(lib.RUTA_EVENTOS)
    ref = pd.read_csv(referencia, keep_default_na=False)
    ref = ref[ref.conjunto == "recorte"].copy()
    for c in ("referencia_bien", "automatico_bien", "calza"):
        ref[c] = ref[c].astype(str).str.lower().eq("true")
    g = ref.groupby("evento").agg(ref=("referencia_bien", "mean"), aut=("automatico_bien", "mean"),
                                  calza=("calza", "first"))
    rec = pd.read_csv(recortes, keep_default_na=False)[["ini", "fin"]].to_numpy()
    crudo = st.crudo_alineado()
    hueco = crudo["Z"] == 0
    filas = []
    for e, r in inc.iterrows():
        ini, fin = int(r.ini), int(r.fin)
        lim_a, lim_b = next((x, y) for x, y in lib.LIMITES_TRAMO if x <= ini < y)
        w0 = st.ventana_centrada(ini, fin, lim_a, lim_b)
        z = sosfiltfilt(sos, crudo["Z"][w0:w0 + N])
        otros = todos[todos.id != r.id]
        ocupado = mascara(len(z), zip(otros.ini.astype(int) - w0, otros.fin.astype(int) - w0))
        fila = dict(lado="traza", unidad=e, clase=r.clase, dur_s=r.duracion_s,
                    snr=snr_soto(z, ini - w0, fin - w0, ocupado, hueco[w0:w0 + N]),
                    snr_db=snr_curilem(z, ini - w0, fin - w0, ocupado, hueco[w0:w0 + N]),
                    acierto_referencia=float(g.ref[e]), calza=bool(g.calza[e]), contraste_db=np.nan, acierto=np.nan)
        if fila["calza"]:
            iou = (np.clip(np.minimum(rec[:, 1], fin) - np.maximum(rec[:, 0], ini), 0, None)
                   / (np.maximum(rec[:, 1], fin) - np.minimum(rec[:, 0], ini)))
            a, b = rec[int(np.argmax(iou))]
            w1 = st.ventana_centrada(int(a), int(b), lim_a, lim_b)
            x = {c: crudo[c][w1:w1 + N] for c in ("Z", "N", "E")}
            fila.update(contraste_db=contraste(x, sos, int(a) - w1, min(int(b), w1 + N) - w1), acierto=float(g.aut[e]))
        filas.append(fila)
    return pd.DataFrame(filas)


def por_tramo(d, col, cortes, tramos, acierto="acierto"):
    """Por clase y tramo: casos y acierto promedio."""
    x = d.dropna(subset=[col, acierto]).assign(tramo=lambda t: pd.cut(t[col], cortes, right=False, labels=tramos))
    x["clase"] = pd.Categorical(x.clase, CLASES, ordered=True)
    t = x.groupby(["clase", "tramo"], observed=True)[acierto].agg(casos="size", acierto="mean")
    return t.round(2)


def junta(tablas, tramos):
    """Une las tablas de test y traza con las clases y los tramos en orden."""
    t = pd.concat(tablas, axis=1)
    t = t.loc[[(c, k) for c in CLASES for k in tramos if (c, k) in t.index]]
    for k in tablas:
        t[(k, "casos")] = t[(k, "casos")].astype("Int64")
    return t.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=de.FOLDS)
    ap.add_argument("--referencia", default=os.path.join(de.SISTEMA, "referencia_traza_eventos.csv"))
    ap.add_argument("--recortes", default=os.path.join(de.SISTEMA, "sistema_traza_recortes.csv"))
    ap.add_argument("--salida", default=os.path.join(lib.DIR_TESIS, "resultados", "clasificacion", "calidad"))
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    sos = butter(er.ORDEN_FILTRO, list(er.BANDA_FILTRO), btype="bandpass", fs=FS, output="sos")

    t = test(args.folds, sos)
    r = traza(sos, args.referencia, args.recortes)
    d = pd.concat([t, r], ignore_index=True)
    d.to_csv(os.path.join(args.salida, "calidad_eventos.csv"), index=False)

    u = d[d.acierto.notna()]
    resumen = u.groupby(["clase", "lado"]).agg(
        casos=("unidad", "size"), snr_mediana=("snr", "median"),
        bajo_2=("snr", lambda s: (s.dropna() < UMBRAL_SOTO).mean()), sin_snr=("snr", lambda s: s.isna().sum()),
        snr_db_mediana=("snr_db", "median"), bajo_0_5db=("snr_db", lambda s: (s.dropna() < UMBRAL_CURILEM_DB).mean()),
        sin_snr_db=("snr_db", lambda s: s.isna().sum()),
        contraste_mediano=("contraste_db", "median"), contraste_10_o_mas=("contraste_db", lambda s: (s >= 10).mean()),
        acierto=("acierto", "mean")).reindex(CLASES, level=0).round(2)
    partes = [
        "1) Recortes automaticos que calzan con su evento: SNR de Soto (2016) en Z (mediana, parte bajo 2 y sin "
        "ruido valido), SNR de Espinosa-Curilem et al. (2026) en dB (mediana, parte bajo 0,5 dB y sin ruido valido), "
        "contraste (dB bajo el maximo de la ventana) y acierto de los 15 modelos",
        resumen.to_string(),
        "\n2) Acierto por clase y SNR, recorte automatico (test y traza) y recorte de referencia (traza, todos)",
        junta({"test": por_tramo(t, "snr", CORTES_SNR, TRAMOS_SNR),
               "traza": por_tramo(r, "snr", CORTES_SNR, TRAMOS_SNR),
               "traza_referencia": por_tramo(r, "snr", CORTES_SNR, TRAMOS_SNR, "acierto_referencia")}, TRAMOS_SNR),
        "\n2b) Lo mismo con la SNR de Espinosa-Curilem et al. (2026), en dB",
        junta({"test": por_tramo(t, "snr_db", CORTES_DB_SNR, TRAMOS_DB_SNR),
               "traza": por_tramo(r, "snr_db", CORTES_DB_SNR, TRAMOS_DB_SNR),
               "traza_referencia": por_tramo(r, "snr_db", CORTES_DB_SNR, TRAMOS_DB_SNR, "acierto_referencia")},
              TRAMOS_DB_SNR),
        "\n3) Acierto por clase y contraste (dB bajo el maximo de la ventana), recorte automatico",
        junta({"test": por_tramo(t, "contraste_db", CORTES_DB, TRAMOS_DB),
               "traza": por_tramo(r, "contraste_db", CORTES_DB, TRAMOS_DB)}, TRAMOS_DB)]
    texto = "\n".join(partes)
    print(texto)
    with open(os.path.join(args.salida, "calidad.txt"), "w") as f:
        f.write(texto + "\n")
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
