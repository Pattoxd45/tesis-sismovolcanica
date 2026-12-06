#!/bin/bash
#SBATCH --job-name=eval_cajas
#SBATCH --partition=RunCuda
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x_%j.out
# Cuadro 2x2 en test: los modelos entrenados con recortes automaticos y con cajas, probados con las cajas de
# test (el resultado con recortes automaticos ya esta en cada JSON). Uso: sbatch evaluar_cajas.sbatch
set -euo pipefail
source ~/cnn/.venv/bin/activate
for par in "folds automatico" "cajas cajas"; do
    set -- $par
    python ~/cnn/scripts/clasificacion/evaluar_test_cajas.py --datos ~/cnn/clasificacion_cajas \
        --folds ~/cnn/resultados/$1 --nombre $2 --trabajadores 3
done
