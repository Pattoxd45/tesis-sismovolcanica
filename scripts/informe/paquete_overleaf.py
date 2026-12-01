#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arma un zip para subir a Overleaf con lo que usa informe/main.tex: los .tex que incluye, las imagenes de esos .tex
y la bibliografia, tal como estan en la carpeta informe/.

Uso: python scripts/informe/paquete_overleaf.py [--salida ~/Descargas/tesis_overleaf.zip]
"""

import argparse
import os
import re
import sys
import zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
INFORME = os.path.normpath(os.path.join(AQUI, "..", "..", "informe"))
EXTENSIONES = ("", ".png", ".pdf", ".jpg", ".jpeg")


def leer(nombre, con_comentarios=False):
    with open(os.path.join(INFORME, nombre), encoding="utf-8") as f:
        lineas = f.read().splitlines()
    # un % sin barra antes empieza un comentario
    return "\n".join(lineas if con_comentarios else (re.split(r"(?<!\\)%", l, maxsplit=1)[0] for l in lineas))


def incluidos(nombre):
    # tambien los comentados: las paginas de firmas se activan al final y deben estar en el proyecto
    nombres = re.findall(r"\\(?:include|input)\{([^}]+)\}", leer(nombre, con_comentarios=True))
    return [n if n.endswith(".tex") else n + ".tex" for n in nombres]


def imagen(ruta):
    for ext in EXTENSIONES:
        if os.path.isfile(os.path.join(INFORME, ruta + ext)):
            return ruta + ext
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=os.path.expanduser("~/Descargas/tesis_overleaf.zip"))
    args = ap.parse_args()

    archivos, faltan, pendientes = [], [], ["main.tex"]
    while pendientes:
        tex = pendientes.pop(0)
        if tex in archivos:
            continue
        if not os.path.isfile(os.path.join(INFORME, tex)):
            faltan.append(tex)
            continue
        archivos.append(tex)
        pendientes += incluidos(tex)
        texto = leer(tex)
        archivos += re.findall(r"\\addbibresource\{([^}]+)\}", texto)
        for ruta in re.findall(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", texto):
            encontrada = imagen(ruta)
            if encontrada is None:
                faltan.append(ruta)
            elif encontrada not in archivos:
                archivos.append(encontrada)

    if faltan:
        sys.exit("DETENIDO: no estan en informe/: " + ", ".join(faltan))
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    with zipfile.ZipFile(args.salida, "w", zipfile.ZIP_DEFLATED) as z:
        for a in archivos:
            z.write(os.path.join(INFORME, a), a)
    print(f"{len(archivos)} archivos en {args.salida}:")
    for a in archivos:
        print(f"  {a}")


if __name__ == "__main__":
    main()
