#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cuadros del experimento con las cajas de los analistas. En test: el cuadro 2x2 (redes entrenadas con recortes
automaticos o con cajas, probadas con recortes automaticos o con cajas) y la diferencia por fold. En la traza,
si estan sus resultados: los dos entrenamientos con el recorte automatico (sistema completo) y con el de
referencia, y la diferencia evento a evento con su intervalo del 95 % por bootstrap. Deja CSV y los cuadros en
LaTeX (longtable), con promedio, desviacion, minimo y maximo de los 5 modelos.

Uso: python cuadro_cajas.py --test-automatico <carpeta con test_cajas_automatico.csv>
         --test-cajas <carpeta con test_cajas_cajas.csv> [--datos <carpeta clasificacion_cajas>]
         [--traza-automatico ~/tesis/resultados/sistema --traza-cajas ~/tesis/resultados/sistema_cajas]
         [--salida ~/tesis/resultados/clasificacion/cajas_cuadros]
"""

import argparse
import os

import numpy as np
import pandas as pd

CLASES = ["VT", "LP", "TR", "rechazo"]
VOLCANICAS = ["VT", "LP", "TR"]
GRUPOS = ["VT", "LP", "TR", "volcanico", "AV", "IC"]
MAPA = {"VT": "VT", "LP": "LP", "TR": "TR", "AV": "rechazo", "IC": "rechazo"}
REDES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "vgg16": "VGG16"}
ENTRENADO = ["automatico", "cajas"]
N_BOOTSTRAP = 10000
DURACION_MINIMA = 5.0
MET_TEST = ["f1_macro_volcanicas"] + [f"{k}_sensibilidad" for k in CLASES]
NOMBRE = {"f1_macro_volcanicas": "F1 macro de VT, LP y TR", **{f"{k}_sensibilidad": f"Sensibilidad {k}" for k in CLASES},
          "VT": "VT", "LP": "LP", "TR": "TR", "volcanico": "Volcánicos", "AV": "AV", "IC": "IC"}


def num(x, dec=3):
    """Cifra con coma decimal, como en la tesis."""
    return "--" if pd.isna(x) else f"{x:.{dec}f}".replace(".", ",")


def signo(x, dec=3):
    if pd.isna(x):
        return "--"
    s = num(abs(x), dec)
    return s if round(x, dec) == 0 else ("+" if x > 0 else "$-$") + s


def celda(v, dec=3):
    """promedio $\\pm$ desviacion y, debajo, [minimo; maximo]."""
    v = pd.Series(v, dtype=float).dropna()
    if v.empty:
        return "--"
    return (f"{num(v.mean(), dec)} $\\pm$ {num(v.std(ddof=1), dec)} \\newline "
            f"[{num(v.min(), dec)}; {num(v.max(), dec)}]")


def estadisticos(d, claves, met):
    g = d.groupby(claves)[met]
    return pd.concat({"promedio": g.mean(), "desviacion": g.std(ddof=1), "minimo": g.min(), "maximo": g.max()},
                     names=["estadistico"]).reset_index()


def revisar_folds(d, claves, origen):
    """Detiene si algun grupo no tiene exactamente los folds 1 a 5, una vez cada uno."""
    malos = {k: sorted(g.fold.tolist()) for k, g in d.groupby(claves) if sorted(g.fold.tolist()) != [1, 2, 3, 4, 5]}
    if malos:
        raise SystemExit(f"DETENIDO: {origen} no tiene un modelo por fold (1 a 5): {malos}")


# ---------------------------------------------------------------- test

def leer_test(carpeta_auto, carpeta_cajas):
    partes = []
    for nombre, carpeta in zip(ENTRENADO, (carpeta_auto, carpeta_cajas)):
        ruta = os.path.join(os.path.expanduser(carpeta), f"test_cajas_{nombre}.csv")
        if not os.path.exists(ruta):
            raise SystemExit(f"DETENIDO: falta {ruta} (sale de evaluar_test_cajas.py)")
        partes.append(pd.read_csv(ruta))
    d = pd.concat(partes, ignore_index=True)
    revisar_folds(d, ["entrenado", "modelo", "prueba"], "test")
    return d


def diferencias_test(d):
    """Por red, prueba y medida: cajas menos automatico en el mismo fold (mismas particiones)."""
    filas = []
    for (modelo, prueba), g in d.groupby(["modelo", "prueba"]):
        a = g[g.entrenado == "automatico"].set_index("fold")
        c = g[g.entrenado == "cajas"].set_index("fold")
        for m in MET_TEST:
            dif = (c[m] - a[m]).dropna()
            filas.append(dict(modelo=modelo, prueba=prueba, medida=m, automatico=a[m].mean(), cajas=c[m].mean(),
                              diferencia=dif.mean(), minimo=dif.min(), maximo=dif.max(),
                              folds_sube=int((dif > 0).sum()), folds=len(dif)))
    return pd.DataFrame(filas)


def conteos_test(datos):
    """Eventos de test por clase con recortes automaticos y con cajas, sin los de menos de 5 s."""
    if not datos:
        return None
    datos = os.path.expanduser(datos)
    auto = pd.read_csv(os.path.join(datos, "indice.csv"))
    auto = auto[(auto.split == "test") & auto.etiqueta.isin(MAPA) & (auto.dur_s >= DURACION_MINIMA)]
    cajas = pd.read_csv(os.path.join(datos, "indice_test_cajas.csv"))
    cajas = cajas[cajas.etiqueta.isin(MAPA) & (cajas.dur_s >= DURACION_MINIMA)]
    return {n: x.etiqueta.map(MAPA).value_counts().reindex(CLASES, fill_value=0).to_dict()
            for n, x in (("automatico", auto), ("cajas", cajas))}


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def latex_conteos(datos):
    """Cajas por clase y parte, como el cuadro de los recortes automaticos, y cuantas quedan fuera por durar
    menos de 5 s."""
    datos = os.path.expanduser(datos)
    dev = pd.read_csv(os.path.join(datos, "indice.csv"))
    dev = dev[(dev.split == "desarrollo") & dev.etiqueta.isin(MAPA)]
    test = pd.read_csv(os.path.join(datos, "indice_test_cajas.csv"))
    test = test[test.etiqueta.isin(MAPA)].assign(fold="Test")
    c = pd.concat([dev.assign(fold=dev.fold.astype(int).astype(str)), test], ignore_index=True)
    cols = ["1", "2", "3", "4", "5", "Test"]
    tabla = pd.crosstab(c.etiqueta, c.fold).reindex(index=list(MAPA), columns=cols, fill_value=0)
    cortas = pd.crosstab(c.etiqueta, c.fold, values=(c.dur_s < DURACION_MINIMA).astype(int), aggfunc="sum")
    cortas = cortas.reindex(index=list(MAPA), columns=cols).fillna(0)
    cab = ("\\textbf{Clase} & \\textbf{Fold 1} & \\textbf{Fold 2} & \\textbf{Fold 3} & \\textbf{Fold 4} & "
           "\\textbf{Fold 5} & \\textbf{Test} & \\textbf{Total}")
    t = ["{\\small", "\\begin{longtable}{lrrrrrrr}",
         "\\caption{Cajas de los analistas por clase y por parte del conjunto, recortadas a su ventana y sin las que "
         "dejan dentro menos del 30\\,\\% de su duración. Entre paréntesis, las de menos de 5\\,s, que quedan "
         "fuera como en el protocolo principal.}\\label{tab:cajas-conteos}\\\\", f"\\cabecera{{{cab}}}{{8}}"]
    for k in MAPA:
        celdas = [miles(tabla.loc[k, f]) + (f" ({miles(cortas.loc[k, f])})" if cortas.loc[k, f] else "") for f in cols]
        total, corto = tabla.loc[k].sum(), cortas.loc[k].sum()
        t.append(f"{k} & " + " & ".join(celdas) + f" & {miles(total)}" + (f" ({miles(corto)})" if corto else "") + " \\\\*")
    t[-1] = t[-1][:-1]
    t += ["\\midrule", "Total & " + " & ".join(miles(tabla[f].sum()) for f in cols) + f" & {miles(tabla.values.sum())} \\\\",
          "\\end{longtable}", "}"]
    return t


def cabecera_2x2(a, b):
    """Encabezado de dos niveles: con que se entreno y con que se probo."""
    w = "p{4.7cm}"
    return (f" & \\multicolumn{{2}}{{>{{\\centering\\arraybackslash}}{w}}}{{\\textbf{{Entrenada con recortes "
            f"automáticos}}}} & \\multicolumn{{2}}{{>{{\\centering\\arraybackslash}}{w}}}{{\\textbf{{Entrenada con "
            f"cajas}}}} \\\\ \\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}} \\textbf{{Medida}} & \\textbf{{{a}}} & "
            f"\\textbf{{{b}}} & \\textbf{{{a}}} & \\textbf{{{b}}}")


def inicio_tabla(cols, caption, corto, label, cab, n):
    return ["{\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{longtable}}{{{cols}}}",
            f"\\caption[{corto}]{{{caption}}}\\label{{{label}}}\\\\", f"\\cabecera{{{cab}}}{{{n}}}"]


COLS_2X2 = ">{\\raggedright\\arraybackslash}p{2.8cm}*{4}{>{\\raggedright\\arraybackslash}p{2.4cm}}"


def latex_test(d, conteos):
    texto = ""
    if conteos:
        a, c = conteos["automatico"], conteos["cajas"]
        nombre = {k: k for k in VOLCANICAS} | {"rechazo": "de rechazo"}
        texto = (" En test hay " + ", ".join(f"{a[k]} {nombre[k]}" for k in CLASES) + " con recortes automáticos y "
                 + ", ".join(f"{c[k]} {nombre[k]}" for k in CLASES) + " con cajas, sin los de menos de 5\\,s.")
    t = inicio_tabla(COLS_2X2, "Cuadro 2$\\times$2 en el conjunto de test: redes entrenadas con los recortes "
                     "automáticos o con las cajas de los analistas, probadas con cada uno de los dos recortes. "
                     "Promedio y desviación estándar de los cinco modelos de cada red y, debajo, mínimo y máximo "
                     "entre corchetes." + texto, "Cuadro 2$\\times$2 en test: recortes automáticos y cajas",
                     "tab:cajas-test", cabecera_2x2("Prueba con recortes", "Prueba con cajas"), 5)
    for i, (modelo, nombre) in enumerate((m, REDES[m]) for m in REDES if m in set(d.modelo)):
        if i:
            t.append("\\midrule")
        t.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{nombre}}}}}\\\\*")
        for m in MET_TEST:
            celdas = [celda(d[(d.modelo == modelo) & (d.entrenado == e) & (d.prueba == p)][m])
                      for e in ENTRENADO for p in ("automatico", "cajas")]
            t.append(f"{NOMBRE[m]} & " + " & ".join(celdas) + " \\\\")
    return t + ["\\end{longtable}", "}"]


def latex_dif_test(dif):
    t = inicio_tabla("lrrrr", "Diferencia en test entre entrenar con cajas y con recortes automáticos (cajas menos "
                     "automático), en el mismo fold: promedio de los cinco folds y, entre corchetes, la menor y "
                     "la mayor diferencia.", "Diferencia en test entre entrenar con cajas y con recortes",
                     "tab:cajas-test-dif", " & \\multicolumn{2}{c}{\\textbf{Prueba con recortes}} & "
                     "\\multicolumn{2}{c}{\\textbf{Prueba con cajas}} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5} "
                     "\\textbf{Medida} & \\textbf{Diferencia} & \\textbf{[mín.; máx.]} & \\textbf{Diferencia} & "
                     "\\textbf{[mín.; máx.]}", 5)
    for i, (modelo, nombre) in enumerate((m, REDES[m]) for m in REDES if m in set(dif.modelo)):
        if i:
            t.append("\\midrule")
        t.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{nombre}}}}}\\\\*")
        for m in MET_TEST:
            fila = [NOMBRE[m]]
            for p in ("automatico", "cajas"):
                r = dif[(dif.modelo == modelo) & (dif.prueba == p) & (dif.medida == m)].iloc[0]
                fila += [signo(r.diferencia), f"[{signo(r.minimo)}; {signo(r.maximo)}]"]
            t.append(" & ".join(fila) + " \\\\")
    return t + ["\\end{longtable}", "}"]


# ---------------------------------------------------------------- traza

def leer_traza(carpetas):
    """Por fold: sensibilidad completa (recorte automatico) y acierto con el recorte de referencia, de cada
    entrenamiento; y los eventos para la diferencia pareada. None si falta algun archivo."""
    rutas = {e: os.path.expanduser(c) for e, c in zip(ENTRENADO, carpetas)}
    nombres = ("sistema_traza_modelos.csv", "referencia_traza_modelos.csv", "referencia_traza_eventos.csv")
    faltan = [os.path.join(r, n) for r in rutas.values() for n in nombres if not os.path.exists(os.path.join(r, n))]
    if faltan:
        print("Traza: faltan " + ", ".join(faltan) + "; solo se arma test")
        return None, None
    modelos, eventos = [], []
    for e, r in rutas.items():
        s = pd.read_csv(os.path.join(r, nombres[0]))
        ref = pd.read_csv(os.path.join(r, nombres[1]))
        m = s.merge(ref, on=["modelo", "conjunto", "fold"])
        m = m[m.conjunto == "recorte"].assign(entrenado=e)
        ev = pd.read_csv(os.path.join(r, nombres[2]), keep_default_na=False)
        eventos.append(ev[ev.conjunto == "recorte"].assign(entrenado=e))
        modelos.append(m)
    d = pd.concat(modelos, ignore_index=True)
    revisar_folds(d, ["entrenado", "modelo"], "la traza")
    return d, pd.concat(eventos, ignore_index=True)


def en_grupo(clases, k):
    return np.isin(clases, VOLCANICAS) if k == "volcanico" else clases == k


def bootstrap(x, n=N_BOOTSTRAP, semilla=0):
    """Intervalo del 95 % del promedio de x, sorteando eventos con reemplazo, como en referencia_traza.py."""
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(semilla)
    medias = np.asarray(x, dtype=float)[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def diferencias_traza(ev):
    """Por red, recorte y grupo: acierto de cada evento promediado en los 5 modelos de cada entrenamiento, y la
    diferencia pareada (cajas menos automatico) con su intervalo del 95 %."""
    filas = []
    for modelo, g in ev.groupby("modelo"):
        for recorte, col in (("referencia", "referencia_bien"), ("automatico", "automatico_bien")):
            p = g.assign(bien=g[col].astype(str).str.lower().eq("true")).pivot_table(
                index=["evento", "clase"], columns="entrenado", values="bien", aggfunc="mean").reset_index()
            for k in GRUPOS:
                x = p[en_grupo(p.clase.to_numpy(), k)]
                dif = (x.cajas - x.automatico).to_numpy()
                lo, hi = bootstrap(dif)
                filas.append(dict(modelo=modelo, recorte=recorte, grupo=k, n=len(x), automatico=x.automatico.mean(),
                                  cajas=x.cajas.mean(), diferencia=dif.mean() if len(x) else float("nan"),
                                  ic_inf=lo, ic_sup=hi))
    return pd.DataFrame(filas)


def latex_traza(d, n_eventos):
    t = inicio_tabla(COLS_2X2, "Traza continua con los dos entrenamientos: acierto con el recorte automático "
                     "(sensibilidad completa del sistema) y con el recorte de referencia del catálogo. Promedio y "
                     "desviación estándar de los cinco modelos de cada red y, debajo, mínimo y máximo entre "
                     "corchetes. Entre paréntesis, los eventos de cada clase.",
                     "Traza continua: entrenamiento con recortes automáticos y con cajas", "tab:cajas-traza",
                     cabecera_2x2("Recorte automático", "Recorte de referencia"), 5)
    for i, (modelo, nombre) in enumerate((m, REDES[m]) for m in REDES if m in set(d.modelo)):
        if i:
            t.append("\\midrule")
        t.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{nombre}}}}}\\\\*")
        g = d[d.modelo == modelo]
        for k in GRUPOS:
            celdas = [celda(g[g.entrenado == e][f"{k}_{r}"]) for e in ENTRENADO for r in ("completo", "referencia")]
            t.append(f"{NOMBRE[k]} ({n_eventos.get(k, '--')}) & " + " & ".join(celdas) + " \\\\")
        falsas = [celda(g[g.entrenado == e].falsas_volcanicas_por_hora, 1) for e in ENTRENADO]
        t.append("Recortes sin caja clasificados como volcánicos, por hora & "
                 f"{falsas[0]} & -- & {falsas[1]} & -- \\\\")
    return t + ["\\end{longtable}", "}"]


def latex_dif_traza(dif):
    t = inicio_tabla("lrrrrl", "Traza continua: acierto por evento con cada entrenamiento y diferencia (cajas menos "
                     "recortes automáticos), con su intervalo del 95\\,\\% por \\emph{bootstrap} sobre los "
                     "eventos. Promedio de los cinco modelos de cada red.",
                     "Traza continua: diferencia entre entrenar con cajas y con recortes", "tab:cajas-traza-dif",
                     "\\textbf{Clase} & \\textbf{Eventos} & \\textbf{Recortes} & \\textbf{Cajas} & "
                     "\\textbf{Diferencia} & \\textbf{Intervalo}", 6)
    nombre_rec = {"automatico": "recorte automático", "referencia": "recorte de referencia"}
    primero = True
    for modelo in (m for m in REDES if m in set(dif.modelo)):
        for recorte in ("automatico", "referencia"):
            if not primero:
                t.append("\\midrule")
            primero = False
            t.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{REDES[modelo]}, {nombre_rec[recorte]}}}}}\\\\*")
            for k in GRUPOS:
                r = dif[(dif.modelo == modelo) & (dif.recorte == recorte) & (dif.grupo == k)].iloc[0]
                t.append(f"{NOMBRE[k]} & {r.n} & {num(r.automatico)} & {num(r.cajas)} & {signo(r.diferencia)} & "
                         f"[{signo(r.ic_inf)}; {signo(r.ic_sup)}] \\\\")
    return t + ["\\end{longtable}", "}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-automatico", required=True, help="carpeta con test_cajas_automatico.csv")
    ap.add_argument("--test-cajas", required=True, help="carpeta con test_cajas_cajas.csv")
    ap.add_argument("--datos", default=None, help="carpeta clasificacion_cajas, para contar los eventos de test")
    ap.add_argument("--traza-automatico", default="~/tesis/resultados/sistema")
    ap.add_argument("--traza-cajas", default="~/tesis/resultados/sistema_cajas")
    ap.add_argument("--salida", default="~/tesis/resultados/clasificacion/cajas_cuadros")
    args = ap.parse_args()
    salida = os.path.expanduser(args.salida)
    os.makedirs(salida, exist_ok=True)

    d = leer_test(args.test_automatico, args.test_cajas)
    est = estadisticos(d, ["modelo", "entrenado", "prueba"], MET_TEST)
    dif = diferencias_test(d)
    est.to_csv(os.path.join(salida, "cajas_test.csv"), index=False)
    dif.to_csv(os.path.join(salida, "cajas_test_diferencias.csv"), index=False)
    print("Test, promedio de los 5 modelos (filas: red, entrenada con, probada con):")
    print(est[est.estadistico == "promedio"].set_index(["modelo", "entrenado", "prueba"])[MET_TEST].round(3).to_string())
    print("\nTest, cajas menos automatico en el mismo fold:")
    print(dif.set_index(["modelo", "prueba", "medida"])[["diferencia", "minimo", "maximo", "folds_sube"]].round(3).to_string())
    lineas = (latex_conteos(args.datos) + [""] if args.datos else []) + latex_test(d, conteos_test(args.datos)) \
        + [""] + latex_dif_test(dif)

    t, ev = leer_traza((args.traza_automatico, args.traza_cajas))
    if t is not None:
        cols = [f"{k}_{r}" for k in GRUPOS for r in ("completo", "referencia")] + ["falsas_volcanicas_por_hora"]
        est_t = estadisticos(t, ["modelo", "entrenado"], cols)
        dif_t = diferencias_traza(ev)
        est_t.to_csv(os.path.join(salida, "cajas_traza.csv"), index=False)
        dif_t.to_csv(os.path.join(salida, "cajas_traza_diferencias.csv"), index=False)
        print("\nTraza, promedio de los 5 modelos:")
        print(est_t[est_t.estadistico == "promedio"].set_index(["modelo", "entrenado"])[cols].T.round(3).to_string())
        print("\nTraza, cajas menos automatico por evento [IC 95 %]:")
        print(dif_t.set_index(["modelo", "recorte", "grupo"]).round(3).to_string())
        n_eventos = dif_t[dif_t.recorte == "referencia"].groupby("grupo").n.first().to_dict()
        lineas += [""] + latex_traza(t, n_eventos) + [""] + latex_dif_traza(dif_t)

    with open(os.path.join(salida, "cuadros_cajas.tex"), "w") as f:
        f.write("\n".join(lineas) + "\n")
    print(f"\nCSV y cuadros_cajas.tex en {salida}")


if __name__ == "__main__":
    main()
