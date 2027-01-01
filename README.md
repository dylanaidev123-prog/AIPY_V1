# AIPY_V1

Implementacion minima de un modelo GPT entrenable desde cero.

## Flujo

1. Instalar dependencias:

   ```bash
   ./.venv/bin/python -m pip install -r requirements.txt
   ```

2. Preparar TinyStories:

   ```bash
   ./.venv/bin/python model/prepare.py
   ```

3. Entrenar el tokenizer BPE:

   ```bash
   ./.venv/bin/python model/train.py --train-tokenizer
   ```

4. Entrenar el modelo:

   ```bash
   ./.venv/bin/python model/train.py --train-model --steps 200
   ```

5. Generar texto:

   ```bash
   ./.venv/bin/python model/train.py --generate "Habia una vez"
   ```

6. Ejecutar SFT con una carpeta propia de JSON/JSONL/TXT:

   ```bash
   ./.venv/bin/python model/sft.py --custom-folder data/mio
   ```

   FineWeb-Edu puede añadirse como corpus opcional:

   ```bash
   ./.venv/bin/python model/sft.py \
     --custom-folder data/mio \
     --fineweb-dataset HuggingFaceFW/fineweb-edu \
     --fineweb-limit 5000
   ```

El entrenamiento usa CPU por defecto si no hay GPU. Se puede reducir el uso
de memoria con `--n-embd`, `--n-layer`, `--block-size` y `--batch-size`.

## Reanudar entrenamiento

Para continuar desde `checkpoints/model.pt`:

```bash
./.venv/bin/python model/train.py --train-model --resume --steps 500
```

El comando anterior suma 500 pasos al checkpoint existente y guarda
`optimizer_state`, pesos, configuración y número de pasos completados.

## Notebook de Colab

[AIPY_V1_Colab.ipynb](AIPY_V1_Colab.ipynb) contiene el flujo completo:
restaurar el dataset y el tokenizer desde Google Drive, entrenar una prueba
pequena, ejecutar el entrenamiento completo y guardar los resultados.
