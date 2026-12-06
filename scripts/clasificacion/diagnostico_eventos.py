#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostico de los eventos que el clasificador falla (VT del tramo 1, IC): acierto por clase y duracion en test y
en la traza, ficha de cada evento elegido (hora, a que clase va, recorte automatico y eventos a menos de 60 s) y,
con --figuras, Z, N y E con la imagen que recibe la red. Solo lee resultados guardados.

Uso: python diagnostico_eventos.py [--eventos 170 171 178] [--clase VT] [--figuras]
     (sin --eventos elige los de la clase con acierto de referencia menor que 0,5)
"""

import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "fre3c"))
sys.path.insert(0, os.path.join(AQUI, "..", "sistema"))
import diagnostico_vt as dv
import fre3c_lib as lib

RES = os.path.join(lib.DIR_TESIS, "resultados")
FOLDS = os.path.join(RES, "clasificacion", "folds")
INDICE = os.path.join(RES, "sistema", "espectrogramas_recortes.csv")
SISTEMA = os.path.join(RES, "sistema")
SALIDA = os.path.join(RES, "clasificacion", "diagnostico_eventos")
CLASES = ["VT", "LP", "TR", "rechazo"]
MAPA = {"VT": "VT", "LP": "LP", "TR": "TR", "AV": "rechazo", "IC": "rechazo"}
# tramos de duracion; 5 s es el minimo con que se entreno y se evaluo
CORTES_S = [0, 5, 10, 15, 20, 30, 60, np.inf]
TRAMOS_S = ["0-5", "5-10", "10-15", "15-20", "20-30", "30-60", "60+"]
VECINDAD_S = 60.0
REDES = {"efficientnet_b0": "effnet", "resnet50": "resnet", "vgg16": "vgg", "todas": "las_tres"}
COLOR = {"VT": "#d62728", "LP": "#1f77b4", "TR": "#2ca02c", "AV": "#8c564b", "IC": "#9467bd"}


def tramo_duracion(s):
    return pd.cut(s, CORTES_S, right=False, labels=TRAMOS_S)


def destino(x, col):
    """Fraccion de predicciones que va a cada clase."""
    return x[col].value_counts(normalize=True).reindex(CLASES, fill_value=0.0)


def tabla_por_duracion(d, dur, bien, pred, grupos=("modelo",)):
    """Por red, clase y tramo de duracion: casos distintos, acierto promedio y a que clase van."""
    filas = []
    for clave, g in d.groupby(list(grupos) + ["clase", dur], observed=True):
        clave = clave if isinstance(clave, tuple) else (clave,)
        filas.append(dict(zip(list(grupos) + ["clase", "duracion_s"], clave), casos=g.caso.nunique(),
                          acierto=g[bien].mean(), **{f"a_{k}": v for k, v in destino(g, pred).items()}))
    t = pd.DataFrame(filas)
    t["clase"] = pd.Categorical(t.clase, ["VT", "LP", "TR", "AV", "IC"], ordered=True)
    t["duracion_s"] = pd.Categorical(t.duracion_s, TRAMOS_S, ordered=True)
    return t.sort_values(list(grupos) + ["clase", "duracion_s"]).reset_index(drop=True)


def compacta(t, destinos=True):
    """Una fila por clase y duracion: casos, acierto de cada red y de las tres juntas, y a que clase van (las tres)."""
    a = t.pivot_table(index=["clase", "duracion_s"], columns="modelo", values="acierto", observed=True)
    a = a[[m for m in REDES if m in a.columns]].rename(columns=REDES)
    todas = t[t.modelo == "todas"].set_index(["clase", "duracion_s"])
    cols = [c for c in t.columns if c.startswith("a_")] if destinos else []
    return pd.concat([todas[["casos"]], a, todas[cols]], axis=1).round(2).to_string()


# ---------------------------------------------------------------- 1) test

def predicciones_test(folds):
    """Predicciones de test de los modelos del recorte (no la ventana fija), con su red y fold."""
    partes = []
    for ruta in sorted(glob.glob(os.path.join(folds, "*_test_predicciones.csv"))):
        js = ruta[:-len("_test_predicciones.csv")] + ".json"
        if not os.path.exists(js):
            continue
        cfg = json.load(open(js))["configuracion"]
        if cfg.get("conjunto") == "recorte":
            partes.append(pd.read_csv(ruta).assign(modelo=cfg["modelo"], fold=cfg["fold"]))
    if not partes:
        raise SystemExit(f"DETENIDO: no hay predicciones de test del recorte en {folds}")
    d = pd.concat(partes, ignore_index=True)
    malos = {m: sorted(g.fold.unique()) for m, g in d.groupby("modelo") if sorted(g.fold.unique()) != [1, 2, 3, 4, 5]}
    if malos or d.duplicated(["modelo", "fold", "archivo"]).any():
        raise SystemExit(f"DETENIDO: predicciones repetidas o folds incompletos: {malos}")
    return d


def duracion_caja(idx, cajas):
    """Duracion completa de la caja que le toca a cada recorte con clase: la de su clase en la misma ventana con
    mayor IoU; NaN si no hay."""
    out = np.full(len(idx), np.nan)
    for i, r in enumerate(idx.itertuples()):
        c = cajas.get(r.ventana)
        if c is None or r.etiqueta not in MAPA:
            continue
        c = c[c.clase == r.etiqueta]
        if c.empty:
            continue
        a, b = c.inicio_rel_s.to_numpy(), c.fin_rel_s.to_numpy()
        inter = np.clip(np.minimum(b, r.fin_s) - np.maximum(a, r.ini_s), 0, None)
        union = np.maximum(b, r.fin_s) - np.minimum(a, r.ini_s)
        out[i] = (b - a)[int(np.argmax(inter / union))]
    return out


def test_por_duracion(folds, indice, cajas):
    d = predicciones_test(folds)
    d = d[d.etiqueta.isin(MAPA)].copy()
    idx = pd.read_csv(indice)
    idx = idx[idx.archivo.isin(set(d.archivo))].copy()
    if cajas is not None:
        idx["dur_caja_s"] = duracion_caja(idx, cajas)
    d = d.merge(idx[[c for c in ("archivo", "dur_s", "iou", "dur_caja_s") if c in idx]], on="archivo", how="left")
    sin = d.dur_s.isna().sum()
    if sin:
        raise SystemExit(f"DETENIDO: {sin} predicciones sin su recorte en {indice}")
    col = "dur_caja_s" if "dur_caja_s" in d and d.dur_caja_s.notna().all() else "dur_s"
    if "dur_caja_s" in d and col == "dur_s":
        print(f"Aviso: {d.dur_caja_s.isna().sum()} recortes sin caja de su clase; se usa la duracion del recorte")
    d = d.assign(caso=d.archivo, clase=d.etiqueta, bien=d.prediccion == d.etiqueta.map(MAPA),
                 tramo_dur=tramo_duracion(d[col]))
    return d, col


# ---------------------------------------------------------------- 2) y 3) traza

def traza(referencia, eventos):
    inc = dv.eventos_incluidos(eventos)
    d = dv.unir(pd.read_csv(referencia, keep_default_na=False), inc)
    d = d.merge(inc[["id", "ini", "fin"]], left_on="evento", right_index=True)
    d = d[d.conjunto == "recorte"].copy()
    for c in ("referencia_bien", "automatico_bien", "calza"):
        d[c] = d[c].astype(str).str.lower().eq("true")
    return d.assign(caso=d.evento, tramo_dur=tramo_duracion(d.duracion_s))


def hora_utc(muestras):
    """Hora UTC de cada muestra, desde la fila 0 de la traza de Zenodo; vacio si no esta el archivo."""
    if not os.path.exists(lib.NPY_ZENODO):
        return [""] * len(muestras)
    t = np.load(lib.NPY_ZENODO, mmap_mode="r")[0]
    return [datetime.datetime.fromtimestamp(float(t[m]), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            for m in muestras]


def vecinos(ev, todos):
    """Eventos del catalogo a menos de 60 s del evento: clase, id, desfase del inicio y solape en segundos."""
    a, b, v = ev.ini, ev.fin, int(VECINDAD_S * lib.FS)
    x = todos[(todos.fin > a - v) & (todos.ini < b + v) & (todos.id != ev.id)]
    partes = []
    for r in x.sort_values("ini").itertuples():
        solape = max(0, min(b, r.fin) - max(a, r.ini)) / lib.FS
        partes.append(f"{r.clase} {r.id} ({(r.ini - a) / lib.FS:+.0f} s" + (f", solapa {solape:.1f} s)" if solape else ")"))
    return "; ".join(partes)


def fichas(d, todos, elegidos):
    """Una fila por evento elegido: datos del catalogo, a que clase va con cada recorte y sus vecinos."""
    filas = []
    for e in elegidos:
        g = d[d.evento == e]
        r = g.iloc[0]
        cat = todos[todos.id == r.id].iloc[0]
        ref = destino(g, "pred_referencia")
        aut = destino(g[g.calza], "pred_automatico") if g.calza.any() else None
        filas.append(dict(evento=e, id=int(cat.id), clase=r.clase, tramo=int(r.tramo), ini=int(r.ini), fin=int(r.fin),
                          inicio_traza_s=round(r.ini / lib.FS, 1), duracion_s=round(r.duracion_s, 1),
                          acierto_referencia=round(g.referencia_bien.mean(), 3),
                          referencia_va_a=", ".join(f"{k} {v:.2f}" for k, v in ref.items() if v > 0),
                          iou_recorte=round(float(g.iou.iloc[0]), 2), calza=bool(g.calza.iloc[0]),
                          automatico_va_a="" if aut is None else ", ".join(f"{k} {v:.2f}" for k, v in aut.items() if v > 0),
                          vecinos=vecinos(cat, todos)))
    f = pd.DataFrame(filas)
    f.insert(5, "hora_utc", hora_utc(f.ini.to_numpy()) if len(f) else [])
    return f


# ---------------------------------------------------------------- 4) figuras

def dibujar(ficha, senal, img, todos, recortes, ruta):
    """Z, N y E filtradas alrededor del evento, con las cajas del catalogo y los recortes automaticos, y debajo la
    imagen que recibe la red con el recorte de referencia."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, b = ficha.ini, ficha.fin
    pad = int(max(20.0, ficha.duracion_s) * lib.FS)
    lo, hi = max(0, a - pad), min(len(senal["Z"]), b + pad)
    t = (np.arange(lo, hi) - a) / lib.FS
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), gridspec_kw=dict(height_ratios=[1, 1, 1, 1.6]))
    cat = todos[(todos.fin > lo) & (todos.ini < hi)]
    for i, c in enumerate(("Z", "N", "E")):
        ax[i].plot(t, senal[c][lo:hi], color="k", lw=0.5)
        ax[i].set_ylabel(c)
        ax[i].set_xlim(t[0], t[-1])
        for r in cat.itertuples():
            ax[i].axvspan((r.ini - a) / lib.FS, (r.fin - a) / lib.FS, color=COLOR.get(r.clase, "grey"),
                          alpha=0.35 if r.id == ficha.id else 0.15, lw=0)
            if i == 0:
                ax[i].text((r.ini - a) / lib.FS, 1.02, f"{r.clase} {r.id}", transform=ax[i].get_xaxis_transform(),
                           fontsize=8, color=COLOR.get(r.clase, "grey"))
    y = ax[0].get_ylim()
    for r in recortes[(recortes.fin > lo) & (recortes.ini < hi)].itertuples():
        ax[0].plot([(r.ini - a) / lib.FS, (r.fin - a) / lib.FS], [y[1] * 0.9] * 2, color="orange", lw=3)
    ax[2].set_xlabel("Segundos desde el inicio del evento (franjas: cajas del catálogo; naranjo: recortes automáticos)")
    ax[3].imshow(img, aspect="auto", interpolation="nearest")
    ax[3].set_axis_off()
    ax[3].set_title("Imagen que recibe la red con el recorte de referencia (Z, N y E de arriba abajo)", fontsize=9)
    fig.suptitle(f"{ficha.clase} {ficha.id} (evento {ficha.evento}), tramo {ficha.tramo}, {ficha.hora_utc} UTC, "
                 f"{str(ficha.duracion_s).replace('.', ',')} s\nRecorte de referencia: {ficha.referencia_va_a.replace('.', ',')}; "
                 f"IoU del recorte automático {str(ficha.iou_recorte).replace('.', ',')}", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def figuras(f, todos, salida):
    from scipy.signal import butter
    import sistema_traza as st

    z = np.load(lib.ruta_datos("f1_15"))
    senal = {c: z[c] for c in ("Z", "N", "E")}
    recortes = pd.read_csv(os.path.join(SISTEMA, "sistema_traza_recortes.csv"), keep_default_na=False)
    crudo = st.crudo_alineado()
    sos = butter(st.er.ORDEN_FILTRO, list(st.er.BANDA_FILTRO), btype="bandpass", fs=st.FS, output="sos")
    rec, _, _ = st.imagenes(crudo, list(zip(f.ini, f.fin)), lib.LIMITES_TRAMO, sos, 60.0)
    os.makedirs(salida, exist_ok=True)
    for ficha, img in zip(f.itertuples(), rec):
        dibujar(ficha, senal, img, todos, recortes, os.path.join(salida, f"{ficha.clase}_{ficha.id:03d}.png"))
    print(f"{len(f)} figuras en {salida}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=FOLDS)
    ap.add_argument("--indice", default=INDICE, help="espectrogramas_recortes.csv (duracion de cada recorte de test)")
    ap.add_argument("--sin-cajas", action="store_true", help="en test, usar la duracion del recorte y no la de su caja")
    ap.add_argument("--referencia", default=os.path.join(SISTEMA, "referencia_traza_eventos.csv"))
    ap.add_argument("--eventos-catalogo", default=lib.RUTA_EVENTOS)
    ap.add_argument("--eventos", type=int, nargs="*", default=None, help="numero de evento de referencia_traza_eventos.csv")
    ap.add_argument("--clase", default="VT", help="clase de los eventos elegidos por defecto")
    ap.add_argument("--figuras", action="store_true")
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    partes = []

    cajas = None
    if not args.sin_cajas:
        import recorte_ventanas_jose as rv
        c = pd.read_csv(rv.CAJAS, encoding="utf-8-sig")
        cajas = {v: g.reset_index(drop=True) for v, g in c.groupby("ventana_evento_principal")}
    dt, col = test_por_duracion(args.folds, args.indice, cajas)
    tt = pd.concat([tabla_por_duracion(dt, "tramo_dur", "bien", "prediccion"),
                    tabla_por_duracion(dt.assign(modelo="todas"), "tramo_dur", "bien", "prediccion")])
    tt.to_csv(os.path.join(args.salida, "test_por_duracion.csv"), index=False)
    que = "de su caja" if col == "dur_caja_s" else "del recorte"
    partes += [f"1) Test: acierto por clase y duracion {que} (5 modelos del recorte de cada red; casos = recortes;"
               " a_X = parte de las predicciones de las tres redes que va a X)", compacta(tt)]

    d = traza(args.referencia, args.eventos_catalogo)
    tr = pd.concat([tabla_por_duracion(d, "tramo_dur", "referencia_bien", "pred_referencia"),
                    tabla_por_duracion(d.assign(modelo="todas"), "tramo_dur", "referencia_bien", "pred_referencia")])
    ta = pd.concat([tabla_por_duracion(d, "tramo_dur", "automatico_bien", "pred_automatico"),
                    tabla_por_duracion(d.assign(modelo="todas"), "tramo_dur", "automatico_bien", "pred_automatico")])
    tr.to_csv(os.path.join(args.salida, "traza_por_duracion_referencia.csv"), index=False)
    ta.to_csv(os.path.join(args.salida, "traza_por_duracion_sistema.csv"), index=False)
    partes += ["\n2a) Traza: acierto por clase y duracion del evento, recorte de referencia (casos = eventos)",
               compacta(tr),
               "\n2b) Traza: lo mismo con el sistema completo (un evento sin recorte que calce cuenta como error)",
               compacta(ta, destinos=False)]

    todos = pd.read_csv(args.eventos_catalogo)
    if args.eventos:
        elegidos = args.eventos
    else:
        a = d[d.clase == args.clase].groupby("evento").referencia_bien.mean()
        elegidos = a[a < 0.5].index.tolist()
    f = fichas(d, todos, elegidos)
    f.to_csv(os.path.join(args.salida, "fichas_eventos.csv"), index=False)
    partes += [f"\n3) Eventos elegidos ({len(f)}): acierto de referencia de los 15 modelos y a que clase van",
               f.drop(columns=["ini", "fin", "vecinos"]).to_string(index=False),
               "\n   Eventos del catalogo a menos de 60 s (desfase del inicio respecto del evento):"]
    partes += [f"   {r.clase} {r.id}: {r.vecinos or 'ninguno'}" for r in f.itertuples()]

    texto = "\n".join(partes)
    print(texto)
    with open(os.path.join(args.salida, "diagnostico_eventos.txt"), "w") as fh:
        fh.write(texto + "\n")
    if args.figuras and len(f):
        figuras(f, todos, os.path.join(args.salida, "figuras"))
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
