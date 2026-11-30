#!/bin/bash
#SBATCH --job-name=sin_caja
#SBATCH --partition=RunCuda
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
# Experimento extra: 5 folds de una red con los recortes sin caja en la clase de rechazo, solo con el recorte,
# con la mejor combinacion de su busqueda, y el mejor modelo de cada fold evaluado en test.
# Uso: sbatch folds_sin_caja.sbatch efficientnet_b0. Si se corta, se vuelve a lanzar igual.
# sin --gres: el nodo no tiene gres configurado y sbatch lo rechaza (pendiente con el equipo del cluster)
set -euo pipefail
MODELO="$1"
# los mismos limites del aumento que en la busqueda y en los folds de la tesis
AUMENTO="--jitter-maximo 5 --jitter-ancho 50 70 --elastica 50 0"
source ~/cnn/.venv/bin/activate
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python ~/cnn/scripts/clasificacion/folds_cnn.py --datos ~/cnn/clasificacion_db --modelo "$MODELO" \
    --busqueda ~/cnn/resultados/busqueda --salida ~/cnn/resultados/folds_sin_caja --con-sin-caja \
    --ventanas-fijas --trabajadores 3 $AUMENTO
