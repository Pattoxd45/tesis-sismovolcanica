#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento extra 1: validacion cruzada de una red con los recortes sin caja en la clase de rechazo. Es folds_cnn.py
de la tesis con su mismo protocolo, salvo que no deja fuera los sin caja; solo con el recorte. Las metricas siguen
siendo sobre los eventos de Jose y los sin caja se cuentan aparte.

Uso: python folds_sin_caja.py --datos <carpeta> --modelo efficientnet_b0 --busqueda <carpeta> --salida <carpeta>
     [--jitter-maximo 5 --jitter-ancho 50 70 --elastica 50 0] [--trabajadores 3]
"""

import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "clasificacion"))
import buscar_cnn as bc
import folds_cnn as fc


def main():
    # mismo protocolo de la tesis sin --sin-falsas-alarmas: los sin caja entran al rechazo
    bc.PROTOCOLO = [x for x in bc.PROTOCOLO if x != "--sin-falsas-alarmas"]
    if "--ventanas-fijas" not in sys.argv:
        sys.argv.append("--ventanas-fijas")
    fc.main()


if __name__ == "__main__":
    main()
