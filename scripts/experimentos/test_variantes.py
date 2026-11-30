#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Casos sinteticos de resultado conocido para las reglas de recorte de variantes_lib.py: sin reglas repite
rc.recortes de la tesis; la regla A une los avisos dentro de un tremor y corta ante un salto de energia; la regla B
adelanta el inicio de un aviso de la S hasta el fin del ultimo tramo de calma, sin pasar su limite ni el recorte
anterior.

Uso: python test_variantes.py
"""

import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import variantes_lib as vl

rc, FS = vl.rc, vl.FS
M = vl.M


def senal(n_s, tramos):
    """Envolvente de nivel 1 con tramos (inicio s, fin s, nivel)."""
    env = np.ones(s(n_s))
    for a, b, v in tramos:
        env[s(a):s(b)] = v
    return env


def s(t):
    return int(round(t * FS))


def igual_a_la_tesis():
    rng = np.random.default_rng(0)
    for semilla in range(30):
        n = s(600)
        env = np.abs(rng.normal(1, 0.3, n))
        for _ in range(rng.integers(1, 6)):
            a = int(rng.integers(s(130), s(550)))
            env[a:a + s(rng.integers(3, 120))] += rng.uniform(2, 20)
        o = np.sort(rng.choice(np.arange(s(125), s(590)), size=int(rng.integers(1, 12)), replace=False))
        valida = np.ones(n, dtype=bool)
        valida[int(rng.integers(0, n - s(1))):][:int(rng.integers(0, s(3)))] = False
        lim = [(0, s(300)), (s(300), n)]
        ref = [tuple(map(int, x)) for x in rc.recortes(o, env, valida, rc.K_RUIDO, corte=True, limites=lim)]
        ivs, _ = vl.recortes_reglas(o, rng.random(o.size) < 0.5, env, valida, limites=lim)
        assert ivs == ref, (semilla, ivs, ref)
    print("ok: sin reglas da los mismos recortes que rc.recortes con corte (30 casos al azar)")


def regla_a():
    env = senal(500, [(100, 400, 4.0)])
    o = np.array([s(110), s(200), s(300)])
    v, lim = np.ones(env.size, dtype=bool), [(0, env.size)]
    actual, _ = vl.recortes_reglas(o, np.zeros(3, bool), env, v, limites=lim)
    a, info = vl.recortes_reglas(o, np.zeros(3, bool), env, v, regla_a=True, limites=lim)
    assert len(actual) == 3 and actual[0] == (s(107.5), s(197.5)), actual
    assert len(a) == 1 and a[0][0] == s(107.5) and abs(a[0][1] - s(400)) <= FS and info[0]["absorbidos"] == 2, (a, info)
    # un VT dentro del tremor duplica la energia: ahi si se corta
    env2 = senal(500, [(100, 400, 4.0), (250, 262, 12.0)])
    o2 = np.array([s(110), s(250), s(300)])
    b, _ = vl.recortes_reglas(o2, np.zeros(3, bool), env2, v, regla_a=True, limites=lim)
    assert b[0] == (s(107.5), s(247.5)) and b[1][0] == s(247.5), b
    print("ok: la regla A une los avisos de un tremor y corta en un salto de energia")


def regla_b():
    env = senal(500, [(100, 300, 4.0)])
    o = np.array([s(140)])
    v, lim = np.ones(env.size, dtype=bool), [(0, env.size)]
    largo, _ = vl.recortes_reglas(o, np.array([True]), env, v, limite_s=60, limites=lim)
    corto, _ = vl.recortes_reglas(o, np.array([True]), env, v, limite_s=20, limites=lim)
    de_p, _ = vl.recortes_reglas(o, np.array([False]), env, v, limite_s=60, limites=lim)
    assert largo[0][0] == s(97.5), largo
    assert corto[0][0] == s(120), corto
    assert de_p[0][0] == s(137.5), de_p
    # el recorte anterior termina por energia en 60 s: la busqueda no pasa de ahi
    env2 = senal(500, [(40, 60, 6.0), (100, 300, 4.0)])
    o2 = np.array([s(41), s(140)])
    r, _ = vl.recortes_reglas(o2, np.array([False, True]), env2, v, limite_s=120, limites=lim)
    assert r[0][1] <= r[1][0] and r[1][0] == s(97.5), r
    # el aviso de la S llega justo cuando sube la energia: el inicio no cambia
    env3 = senal(500, [(151, 200, 4.0)])
    q, _ = vl.recortes_reglas(np.array([s(151)]), np.array([True]), env3, v, limite_s=60, limites=lim)
    assert q[0][0] == s(148.5), q
    print("ok: la regla B adelanta el inicio de un aviso de la S sin pasar su limite ni el recorte anterior")


if __name__ == "__main__":
    igual_a_la_tesis()
    regla_a()
    regla_b()
