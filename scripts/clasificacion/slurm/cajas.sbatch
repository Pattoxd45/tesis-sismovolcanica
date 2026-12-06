#!/bin/bash
#SBATCH --job-name=cajas
#SBATCH --partition=RunCuda
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
# 5 folds entrenados con las cajas de los analistas (inicio y fin exactos), con la misma combinacion de la
# busqueda y el mismo aumento; solo el recorte, sin ventana fija. El test es con los recortes automaticos.
# Uso: sbatch cajas.sbatch efficientnet_b0. Si se corta, se vuelve a lanzar igual.
# sin --gres: el nodo no tiene gres configurado y sbatch lo rechaza (pendiente con el equipo del cluster)
set -euo pipefail
MODELO="$1"
AUMENTO="--jitter-maximo 5 --jitter-ancho 50 70 --elastica 50 0"
source ~/cnn/.venv/bin/activate
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python ~/cnn/scripts/clasificacion/folds_cnn.py --datos ~/cnn/clasificacion_cajas --modelo "$MODELO" \
    --busqueda ~/cnn/resultados/busqueda --salida ~/cnn/resultados/cajas --ventanas-fijas --trabajadores 3 $AUMENTO
