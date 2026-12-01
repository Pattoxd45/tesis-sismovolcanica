#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figuras de la tesis con los datos medidos de FRE y los resultados guardados del sistema. Cada figura queda en
informe/figuras/ y en pantalla se imprimen los datos de cada una para su leyenda.

clases: un evento de cada clase de la traza (senal Z y espectrograma).
linea: linea de tiempo de los tres tramos de la traza con los eventos del catalogo y los huecos.
recorte: recorte por energia paso a paso sobre un LP y los recortes de un TR.
cadena: cadena completa sobre una ventana de 300 s (senal, PhaseNet, recortes, clase y espectrograma).
curvas: F1 macro de validacion y perdida por epoca de los 5 folds de cada red.
ejemplos: imagenes de recortes de la traza bien y mal clasificados.

Uso: python scripts/informe/figuras_tesis.py [--figuras clases linea recorte cadena curvas ejemplos]
     [--red efficientnet_b0] [--inicio-cadena MUESTRA]
"""

import argparse
import glob
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
for carpeta in ("fre3c", "evaluacion", "ventanas", "sistema", "clasificacion", "winston"):
    sys.path.insert(0, os.path.join(AQUI, "..", carpeta))
import fre3c_lib as lib
import recorte_fre3c as rc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FS = lib.FS
DIR_FIG = os.path.normpath(os.path.join(AQUI, "..", "..", "informe", "figuras"))
DIR_SISTEMA = os.path.join(lib.DIR_TESIS, "resultados", "sistema")
DIR_FOLDS = os.path.join(lib.DIR_TESIS, "resultados", "clasificacion", "folds")
COLOR = {"VT": "#2E6FAD", "LP": "#E0802B", "TR": "#3A9A5B", "AV": "#8A63B0", "IC": "#7A7A7A", "rechazo": "#7A7A7A"}
NOMBRE_RED = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "vgg16": "VGG16"}
FECHAS = ["9 de febrero de 2018", "14 de enero de 2020", "10 de enero de 2017"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 200})

_cache = {}

# decimales con coma en los ejes, si el sistema tiene un locale en espanol
for _loc in ("es_CL.UTF-8", "es_ES.UTF-8", "es_CL.utf8", "es_ES.utf8"):
    try:
        import locale
        locale.setlocale(locale.LC_NUMERIC, _loc)
        plt.rcParams["axes.formatter.use_locale"] = True
        break
    except locale.Error:
        continue


def n(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def guardar(fig, nombre):
    os.makedirs(DIR_FIG, exist_ok=True)
    ruta = os.path.join(DIR_FIG, nombre)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"   -> {ruta}")


def datos():
    if "datos" not in _cache:
        z = np.load(lib.ruta_datos("f1_15"))
        _cache["datos"] = (z["valida"], {c: np.asarray(z[c], dtype=np.float64) for c in ("Z", "N", "E")})
    return _cache["datos"]


def eventos():
    if "eventos" not in _cache:
        _cache["eventos"] = pd.read_csv(lib.RUTA_EVENTOS)
    return _cache["eventos"]


def envolvente():
    if "env" not in _cache:
        _, d = datos()
        _cache["env"] = rc.envolvente(d["Z"], d["N"], d["E"])
    return _cache["env"]


def crudo():
    # la senal sin filtrar alineada, la misma con que el sistema hace los espectrogramas
    if "crudo" not in _cache:
        import sistema_traza as st
        _cache["crudo"] = st.crudo_alineado()
    return _cache["crudo"]


def sos_imagen():
    import espectrogramas_recortes as er
    from scipy.signal import butter
    return butter(er.ORDEN_FILTRO, list(er.BANDA_FILTRO), btype="bandpass", fs=FS, output="sos")


def avisos():
    """Avisos del sistema: los de las ventanas de 5 min guardados por ventanas_fre3c.py, unidos con su regla de 5 s."""
    if "avisos" not in _cache:
        import ventanas_fre3c as vf
        av = pd.read_csv(os.path.join(DIR_SISTEMA, "ventanas_avisos.csv"))
        _, _, o = vf.juntar(av)
        valida, _ = datos()
        _cache["avisos"] = (o[valida[o]], av)
    return _cache["avisos"]


def recortes_con_aviso():
    """Cada recorte del sistema con su aviso, el fin por energia y si lo corto el aviso siguiente (rc.recortes)."""
    if "rec" not in _cache:
        o, _ = avisos()
        valida, _ = datos()
        env = envolvente()
        o = np.sort(o)
        m = int(rc.MARGEN_PREVIO_S * FS)
        filas = []
        for i, t0 in enumerate(o):
            tr = rc.tramo_de(int(t0))
            if tr is None:
                continue
            fin_e = rc.fin_por_energia(env, valida, int(t0))
            if fin_e is None:
                continue
            fin, sig = fin_e, None
            if i + 1 < o.size and o[i + 1] < tr[1]:
                sig = int(o[i + 1])
                fin = min(fin_e, sig - m)
            filas.append(dict(aviso=int(t0), ini=max(tr[0], int(t0) - m), fin=int(fin), fin_energia=int(fin_e),
                              siguiente=sig, cortado_aviso=fin < fin_e))
        d = pd.DataFrame(filas)
        ref = rc.recortes(o, env, valida, rc.K_RUIDO, corte=True)
        if [tuple(map(int, x)) for x in ref] != list(zip(d.ini, d.fin)):
            raise SystemExit("DETENIDO: los recortes reconstruidos no son los de rc.recortes")
        sis = pd.read_csv(os.path.join(DIR_SISTEMA, "sistema_traza_recortes.csv"))
        if list(zip(sis.ini, sis.fin)) != list(zip(d.ini, d.fin)):
            raise SystemExit("DETENIDO: los recortes no son los de sistema_traza_recortes.csv")
        _cache["rec"] = pd.concat([d, sis.drop(columns=["ini", "fin"])], axis=1)
    return _cache["rec"]


def prediccion(rec, red):
    """Clase que da la mayoria de los 5 modelos de la red y cuantos la dan."""
    cols = sorted(c for c in rec.columns if c.startswith(f"{red}_recorte_fold"))
    if len(cols) != 5:
        raise SystemExit(f"DETENIDO: {len(cols)} modelos de {red} en sistema_traza_recortes.csv")
    votos = rec[cols].astype(str).to_numpy(dtype=object)
    clase = rec[cols].astype(str).mode(axis=1)[0].astype(str)
    return clase, pd.Series((votos == clase.to_numpy(dtype=object)[:, None]).sum(axis=1), index=rec.index)


def espectro(x, sos):
    import espectrogramas_recortes as er
    db, vmin, vmax = er.espectrograma(x, sos)
    n_col = db.shape[1]
    t = (er.NPERSEG // 2 + (er.NPERSEG - er.NOVERLAP) * np.arange(n_col)) / FS
    f = np.arange(db.shape[0]) * FS / er.NFFT
    return t, f, db, vmin, vmax


def tramo_texto(k):
    a, b = lib.LIMITES_TRAMO[k - 1]
    return f"Tramo {k}: {FECHAS[k - 1]} ({n((b - a) / FS / 3600, 2)} h)"


# ---------------------------------------------------------------- figuras

def fig_clases(args):
    """Un evento de cada clase: el de duracion mas cercana a la mediana de su clase, con la senal valida completa."""
    ev = eventos()
    valida, d = datos()
    cr, sos = crudo(), sos_imagen()
    margen = int(10 * FS)
    fig, ejes = plt.subplots(2, 5, figsize=(10, 3.6), gridspec_kw=dict(height_ratios=[1, 1.3]))
    for j, clase in enumerate(lib.CLASES):
        c = ev[ev.incluido & (ev.clase == clase)].copy()
        c["dist"] = (c.dur_s - c.dur_s.median()).abs()
        for r in c.sort_values(["dist", "id"]).itertuples():
            a, b = int(r.ini) - margen, int(r.fin) + margen
            if a >= 0 and b <= lib.N_TOTAL and valida[a:b].all():
                break
        else:
            raise SystemExit(f"DETENIDO: ningun {clase} con senal valida completa")
        t = (np.arange(a, b) - r.ini) / FS
        z = d["Z"][a:b]
        ax = ejes[0, j]
        ax.plot(t, z / np.abs(z).max(), color="k", lw=0.4)
        ax.axvspan(0, r.dur_s, color=COLOR[clase], alpha=0.18, lw=0)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{clase}, {n(r.dur_s)} s", color=COLOR[clase], fontweight="bold")
        ax.set_xticklabels([])
        ax.set_yticks([] if j else [-1, 0, 1])
        if j == 0:
            ax.set_ylabel("Z normalizada")
        ts, f, db, vmin, vmax = espectro(cr["Z"][a:b], sos)
        ax = ejes[1, j]
        ax.pcolormesh(ts + (a - r.ini) / FS, f, db, cmap="jet", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        for x in (0, r.dur_s):
            ax.axvline(x, color="w", lw=0.8, ls="--")
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("tiempo desde el inicio (s)")
        if j == 0:
            ax.set_ylabel("frecuencia (Hz)")
        else:
            ax.set_yticklabels([])
        print(f"   {clase}: evento {r.id}, tramo {r.tramo}, {r.dur_s:.1f} s (mediana de la clase "
              f"{c.dur_s.median():.1f} s, {len(c)} eventos)")
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    guardar(fig, "tesis_clases.png")


def fig_linea(args):
    ev = eventos()
    valida, _ = datos()
    fig, ejes = plt.subplots(3, 1, figsize=(7.2, 4.2), sharex=True)
    for k, ax in enumerate(ejes, 1):
        a, b = lib.LIMITES_TRAMO[k - 1]
        malo = ~valida[a:b]
        bordes = np.flatnonzero(np.diff(np.concatenate(([0], malo.astype(int), [0]))))
        for x0, x1 in zip(bordes[::2], bordes[1::2]):
            ax.axvspan(x0 / FS / 3600, x1 / FS / 3600, color="0.85", lw=0)
        ax.axvline((b - a) / FS / 3600, color="k", lw=0.8)
        e = ev[ev.tramo == k]
        for y, clase in enumerate(lib.CLASES[::-1]):
            for r in e[e.clase == clase].itertuples():
                x0, x1 = (r.ini - a) / FS / 3600, (r.fin - a) / FS / 3600
                sin = r.estado_crudo == "no_coincide"
                ax.add_patch(Rectangle((x0, y - 0.32), max(x1 - x0, 0.004), 0.64, lw=0.6 if sin else 0,
                                       facecolor="none" if sin else COLOR[clase], edgecolor=COLOR[clase]))
        ax.set_ylim(-0.6, len(lib.CLASES) - 0.4)
        ax.set_yticks(range(len(lib.CLASES)))
        ax.set_yticklabels(lib.CLASES[::-1])
        ax.set_title(tramo_texto(k), loc="left")
    ax.set_xlim(0, 6.05)
    ax.set_xlabel("horas desde el inicio del tramo")
    fig.tight_layout(h_pad=0.6)
    guardar(fig, "tesis_linea_tiempo.png")
    inc = ev[ev.incluido]
    print("   eventos por tramo y clase (todos / con senal):")
    print(pd.crosstab(ev.tramo, ev.clase).to_string())
    print(pd.crosstab(inc.tramo, inc.clase).to_string())
    print(f"   horas validas por tramo: "
          + ", ".join(f"{valida[a:b].sum() / FS / 3600:.2f}" for a, b in lib.LIMITES_TRAMO))


def fig_recorte(args):
    rec = recortes_con_aviso()
    ev = eventos()
    valida, _ = datos()
    env = envolvente()
    fig, ejes = plt.subplots(2, 1, figsize=(7.2, 5.0))

    # a) un LP tipico: recorte no cortado por otro aviso, con el IoU mas cercano a la mediana de los LP
    lp = rec[(rec.etiqueta == "LP") & ~rec.cortado_aviso].copy()
    lp["dist"] = (lp.iou - rec[rec.etiqueta == "LP"].iou.median()).abs()
    r = lp.sort_values(["dist", "aviso"]).iloc[0]
    t0, ini, fin = int(r.aviso), int(r.ini), int(r.fin)
    lo = rc.tramo_de(t0)[0]
    umbral = rc.umbral_ruido(env, valida, t0, rc.K_RUIDO, lo)
    ruido = umbral / rc.K_RUIDO
    cand = ev[(ev.clase == "LP") & (ev.ini < fin) & (ev.fin > ini)]
    caja = cand.iloc[int(np.argmax([(min(fin, x.fin) - max(ini, x.ini)) / (max(fin, x.fin) - min(ini, x.ini))
                                    for x in cand.itertuples()]))]
    a, b = t0 - int(130 * FS), fin + int(40 * FS)
    t = (np.arange(a, b) - t0) / FS
    ax = ejes[0]
    ax.semilogy(t, env[a:b], color="k", lw=0.6)
    ax.axvspan(-rc.RUIDO_S[0], -rc.RUIDO_S[1], color="0.88", lw=0)
    ax.hlines(ruido, -rc.RUIDO_S[0], -rc.RUIDO_S[1], color="0.3", lw=1.2)
    ax.axhline(umbral, color="#C0392B", lw=0.9, ls="--")
    ax.axvspan((ini - t0) / FS, (fin - t0) / FS, color=COLOR["LP"], alpha=0.25, lw=0)
    ax.axvspan((fin - t0) / FS, (fin - t0) / FS + rc.CALMA_S, facecolor="none", edgecolor="#C0392B", hatch="////", lw=0)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    techo = env[a:b].max() * 3
    ax.plot([(caja.ini - t0) / FS, (caja.fin - t0) / FS], [techo, techo], color="k", lw=3, solid_capstyle="butt")
    y_txt = ruido * 0.45
    ax.text(-62.5, y_txt, "ruido: 120 a 5 s antes del aviso", ha="center", va="top", fontsize=7)
    ax.text(-rc.RUIDO_S[0] + 2, umbral * 1.2, "umbral = 2 × ruido", color="#C0392B", fontsize=7)
    ax.text(((ini + fin) / 2 - t0) / FS, techo * 1.5, "caja del catálogo", ha="center", fontsize=7)
    ax.set_ylim(y_txt * 0.35, techo * 3)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("envolvente")
    ax.set_title(f"a) LP: aviso en 0 s; recorte de {n((ini - t0) / FS)} a {n((fin - t0) / FS)} s; IoU {n(r.iou, 2)}",
                 loc="left")
    ax.set_xlabel("tiempo desde el aviso (s)")
    print(f"   a) LP {caja.id} (tramo {caja.tramo}, {caja.dur_s:.1f} s): recorte {(fin - ini) / FS:.1f} s, IoU {r.iou:.2f}; "
          f"mediana del IoU de los LP {rec[rec.etiqueta == 'LP'].iou.median():.2f}; ruido {ruido:.3g}, umbral {umbral:.3g}")

    # b) un TR con varios recortes: el de numero de recortes igual a la mediana entre los TR con dos o mas
    tr = ev[ev.incluido & (ev.clase == "TR")]
    n_rec = {e.id: int(((rec.ini < e.fin) & (rec.fin > e.ini)).sum()) for e in tr.itertuples()}
    varios = {k: v for k, v in n_rec.items() if v >= 2}
    mediana = int(np.median(list(varios.values())))
    eid = sorted(k for k, v in varios.items() if v == mediana)[0]
    e = tr[tr.id == eid].iloc[0]
    sub = rec[(rec.ini < e.fin) & (rec.fin > e.ini)].sort_values("ini")
    a, b = int(min(e.ini, sub.ini.min())) - int(20 * FS), int(max(e.fin, sub.fin.max())) + int(30 * FS)
    t = (np.arange(a, b) - e.ini) / FS
    ax = ejes[1]
    ax.semilogy(t, env[a:b], color="k", lw=0.6)
    techo = env[a:b].max() * 3
    piso = np.percentile(env[a:b], 1) * 0.4
    for i, s in enumerate(sub.itertuples()):
        x0, x1 = (s.ini - e.ini) / FS, (s.fin - e.ini) / FS
        ax.axvspan(x0, x1, color=COLOR["TR"] if i % 2 == 0 else "#9BD3AE", alpha=0.45, lw=0)
        ax.axvline((s.aviso - e.ini) / FS, color="k", lw=0.7, ls=":")
        ax.text((x0 + x1) / 2, piso * 1.6, n(s.iou, 2), ha="center", fontsize=6.5)
    ax.plot([0, e.dur_s], [techo, techo], color="k", lw=3, solid_capstyle="butt")
    ax.text(e.dur_s / 2, techo * 1.5, "caja del catálogo", ha="center", fontsize=7)
    ax.set_ylim(piso, techo * 3)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("envolvente")
    ax.set_xlabel("tiempo desde el inicio del TR (s)")
    ax.set_title(f"b) TR de {e.dur_s:.0f} s cortado en {len(sub)} recortes; el número es el IoU de cada uno",
                 loc="left")
    fig.tight_layout(h_pad=1.0)
    guardar(fig, "tesis_recorte_pasos.png")
    print(f"   b) TR {e.id} (tramo {e.tramo}, {e.dur_s:.1f} s): {len(sub)} recortes, IoU "
          + ", ".join(f"{x:.2f}" for x in sub.iou) + f"; recortes por TR con dos o mas: mediana {mediana}, "
          f"{len(varios)} de {len(tr)} TR")


def ventana_cadena(args):
    """Ventana de 300 s del sistema con mas clases volcanicas enteras dentro y, a igualdad, mas eventos."""
    import barrido as br
    if args.inicio_cadena is not None:
        return int(args.inicio_cadena), int(args.inicio_cadena) + int(br.VENTANA_S * FS)
    ev = eventos()
    inc = ev[ev.incluido]
    valida, _ = datos()
    mejor = None
    for a, b in br.generar_ventanas(lib.N_TOTAL, lib.CORTES):
        if not valida[a:b].all():
            continue
        dentro = inc[(inc.ini >= a) & (inc.fin <= b)]
        clave = (dentro[dentro.clase.isin(lib.VOLCANICAS)].clase.nunique(), len(dentro), -a)
        if mejor is None or clave > mejor[0]:
            mejor = (clave, a, b)
    return mejor[1], mejor[2]


def fig_cadena(args):
    import anotar_fre3c as an
    a, b = ventana_cadena(args)
    ev = eventos()
    valida, d = datos()
    env = envolvente()
    rec = recortes_con_aviso()
    o, _ = avisos()
    clase, votos = prediccion(rec, args.red)
    with open(os.path.join(lib.DIR_SALIDA, "configuracion_elegida.json")) as f:
        cfg = json.load(f)["PhaseNet P y S"]
    kw = dict(overlap=int(cfg["overlap"]), blinding=(int(cfg["blinding"]), int(cfg["blinding"])),
              stacking=cfg["stacking"])
    ann = an.cargar_modelo("phasenet").annotate(an.stream_tramo(d, a, b), **kw)
    t = (np.arange(a, b) - a) / FS
    fig, ejes = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.3, 0.8, 1.0, 1.1]))

    ax = ejes[0]
    for k, c in enumerate(("Z", "N", "E")):
        x = d[c][a:b]
        ax.plot(t, x / np.abs(x).max() * 0.45 + (2 - k), color="k", lw=0.3)
    cajas = ev[(ev.ini < b) & (ev.fin > a)]
    for r in cajas.itertuples():
        x0, x1 = (max(r.ini, a) - a) / FS, (min(r.fin, b) - a) / FS
        ax.axvspan(x0, x1, color=COLOR[r.clase], alpha=0.2, lw=0)
        ax.text((x0 + x1) / 2, 2.62, r.clase, ha="center", color=COLOR[r.clase], fontweight="bold", fontsize=7)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["Z", "N", "E"])
    ax.set_ylim(-0.6, 2.85)
    ax.set_title("1. Señal de FRE (1–15 Hz) y eventos del catálogo", loc="left")

    ax = ejes[1]
    for tr in ann:
        fase = tr.stats.channel.split("_")[-1]
        if fase in ("P", "S"):
            t_tr = tr.stats.starttime.timestamp - a / FS + np.arange(tr.stats.npts) / tr.stats.sampling_rate
            ax.plot(t_tr, tr.data, lw=0.7, color="#1F4E79" if fase == "P" else "#C0392B", label=f"onda {fase}")
    ax.axhline(cfg["P_threshold"], color="#1F4E79", lw=0.6, ls="--")
    ax.axhline(cfg["S_threshold"], color="#C0392B", lw=0.6, ls="--")
    for x in o[(o >= a) & (o < b)]:
        ax.plot((x - a) / FS, 1.02, marker="v", color="k", ms=4, clip_on=False)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("probabilidad")
    ax.legend(loc="upper right", ncol=2, frameon=False)
    ax.set_title(f"2. PhaseNet: umbrales P {n(cfg['P_threshold'], 2)} y S {n(cfg['S_threshold'], 2)}; avisos (▼)",
                 loc="left")

    ax = ejes[2]
    ax.semilogy(t, env[a:b], color="k", lw=0.5)
    sub = rec[(rec.ini < b) & (rec.fin > a)]
    techo = env[a:b].max() * 4
    for i, r in sub.iterrows():
        x0, x1 = (max(r.ini, a) - a) / FS, (min(r.fin, b) - a) / FS
        c = clase[i]
        ax.axvspan(x0, x1, color=COLOR[c], alpha=0.3, lw=0)
        ax.text((x0 + x1) / 2, techo, f"{c}\n{votos[i]}/5", ha="center", va="top", fontsize=6, color=COLOR[c])
    ax.set_ylim(np.percentile(env[a:b], 1) * 0.5, techo * 1.6)
    ax.set_ylabel("envolvente")
    ax.set_title(f"3. Recortes por energía y clase que les da {NOMBRE_RED.get(args.red, args.red)} "
                 "(votos de los 5 modelos)", loc="left")

    ax = ejes[3]
    ts, f, db, vmin, vmax = espectro(crudo()["Z"][a:b], sos_imagen())
    ax.pcolormesh(ts, f, db, cmap="jet", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax.set_ylabel("frecuencia (Hz)")
    ax.set_xlabel("tiempo desde el inicio de la ventana (s)")
    ax.set_title("4. Espectrograma de Z", loc="left")
    ax.set_xlim(0, (b - a) / FS)
    fig.tight_layout(h_pad=0.5)
    guardar(fig, "tesis_cadena.png")
    k = rc.tramo_de(a)
    print(f"   ventana desde la muestra {a} (tramo {lib.LIMITES_TRAMO.index(k) + 1}, "
          f"{(a - k[0]) / FS / 3600:.2f} h desde su inicio)")
    for r in cajas.itertuples():
        print(f"   catalogo: {r.clase} {r.id}, de {(r.ini - a) / FS:.1f} a {(r.fin - a) / FS:.1f} s")
    for i, r in sub.iterrows():
        print(f"   recorte de {(r.ini - a) / FS:.1f} a {(r.fin - a) / FS:.1f} s: etiqueta {r.etiqueta}, IoU {r.iou:.2f}, "
              f"clase {clase[i]} ({votos[i]}/5)")


def fig_curvas(args):
    filas = []
    for ruta in glob.glob(os.path.join(DIR_FOLDS, "*.json")):
        r = json.load(open(ruta))
        c = r.get("configuracion", {}) if isinstance(r, dict) else {}
        if c.get("conjunto") == "recorte" and c.get("fold") in (1, 2, 3, 4, 5) and "historia" in r:
            filas.append((c["modelo"], c["fold"], r["historia"], r["mejor_epoca"]))
    redes = [m for m in NOMBRE_RED if any(f[0] == m for f in filas)]
    fig, ejes = plt.subplots(2, len(redes), figsize=(7.2, 3.8), sharex=True, squeeze=False)
    for j, red in enumerate(redes):
        for _, fold, h, mejor in sorted(f for f in filas if f[0] == red):
            ep = [x["epoca"] for x in h]
            f1 = [x["f1_macro_volcanicas"] for x in h]
            ejes[0, j].plot(ep, f1, lw=0.9, label=f"fold {fold}")
            ejes[0, j].plot(mejor, f1[ep.index(mejor)], "o", ms=3, color=ejes[0, j].lines[-1].get_color())
            ejes[1, j].plot(ep, [x["perdida"] for x in h], lw=0.9)
            print(f"   {red} fold {fold}: {len(h)} epocas, mejor {mejor} con F1 {f1[ep.index(mejor)]:.3f}")
        ejes[0, j].set_title(NOMBRE_RED[red])
        ejes[1, j].set_xlabel("época")
    ejes[0, 0].set_ylabel("F1 macro VT, LP y TR\n(validación)")
    ejes[1, 0].set_ylabel("pérdida de\nentrenamiento")
    fig.legend(*ejes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(h_pad=0.4, rect=(0, 0.04, 1, 1))
    guardar(fig, "tesis_curvas.png")


def fig_ejemplos(args):
    import sistema_traza as st
    rec = recortes_con_aviso()
    clase, votos = prediccion(rec, args.red)
    rec = rec.assign(pred=clase, votos=votos)
    elegidos = []
    for c in lib.VOLCANICAS:
        g = rec[rec.etiqueta == c]
        bien = g[(g.pred == c) & (g.votos == 5)]
        mal = g[g.pred != c]
        for nombre, h in (("bien", bien), ("mal", mal)):
            if len(h) == 0:
                elegidos.append(None)
                continue
            h = h.assign(dist=(h.iou - h.iou.median()).abs()).sort_values(["dist", "ini"])
            elegidos.append((nombre, h.iloc[0]))
        print(f"   {c}: {len(g)} recortes con etiqueta; {len(bien)} bien por los 5 modelos; {len(mal)} mal por mayoria")
    ivs = [(int(x[1].ini), int(x[1].fin)) for x in elegidos if x is not None]
    imgs, _, _ = st.imagenes(crudo(), ivs, lib.LIMITES_TRAMO, sos_imagen(), 60.0)
    fig, ejes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    k = 0
    for j, c in enumerate(lib.VOLCANICAS):
        for i in range(2):
            ax = ejes[i, j]
            x = elegidos[2 * j + i]
            ax.set_xticks([])
            ax.set_yticks([])
            if x is None:
                ax.axis("off")
                continue
            nombre, r = x
            ax.imshow(imgs[k], aspect="auto", interpolation="bilinear")
            k += 1
            ok = nombre == "bien"
            ax.set_title(f"real {c} → {r.pred} ({r.votos}/5)\n{n((r.fin - r.ini) / FS)} s, IoU {n(r.iou, 2)}",
                         color="#1E7B3A" if ok else "#B03A2E")
            print(f"   {c} {nombre}: recorte {int(r.ini)}-{int(r.fin)}, {(r.fin - r.ini) / FS:.1f} s, IoU {r.iou:.2f}, "
                  f"clase {r.pred} ({r.votos}/5)")
            for y in (77, 154):
                ax.axhline(y, color="w", lw=0.6)
    ejes[0, 0].set_ylabel("bien clasificado")
    ejes[1, 0].set_ylabel("mal clasificado")
    fig.tight_layout(h_pad=0.8)
    guardar(fig, "tesis_ejemplos.png")


FIGURAS = dict(clases=fig_clases, linea=fig_linea, recorte=fig_recorte, cadena=fig_cadena, curvas=fig_curvas,
               ejemplos=fig_ejemplos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figuras", nargs="*", default=list(FIGURAS), choices=list(FIGURAS))
    ap.add_argument("--red", default="efficientnet_b0", choices=list(NOMBRE_RED))
    ap.add_argument("--inicio-cadena", type=int, default=None, help="muestra de inicio de la ventana de la cadena")
    args = ap.parse_args()
    fallas = []
    for nombre in args.figuras:
        print(f"\n{nombre.upper()}", flush=True)
        try:
            FIGURAS[nombre](args)
        except SystemExit as e:
            fallas.append(nombre)
            print(f"   {e}")
        except Exception:
            fallas.append(nombre)
            traceback.print_exc()
    print("\nListo" + (f"; fallaron: {', '.join(fallas)}" if fallas else ""))


if __name__ == "__main__":
    main()
