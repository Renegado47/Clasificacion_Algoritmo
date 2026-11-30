# Clasificación de algoritmos de búsqueda en IA

Aplicación en Streamlit con cuatro secciones:

1. **Información**: teoría y ejemplos de búsqueda no informada, informada y evolutiva.
2. **Infográfico PDF**: visualización y descarga del infográfico.
3. **Test**: 10 preguntas aleatorias; las de clasificación se consultan al modelo de Machine Learning for Kids.
4. **Clasificador**: el usuario escribe una definición o una palabra y una red neuronal convolucional (CNN 1D a nivel de carácter) indica a qué familia pertenece (informada, no informada, evolutiva o no es un algoritmo).

## Ejecutar

```
pip install -r requirements.txt
streamlit run app.py
```

El Clasificador funciona sin API key ni PyTorch: la inferencia está en NumPy (`clasificador_cnn.py`) y usa los pesos de `modelo/modelo_cnn.npz`.

## Reentrenar la CNN (opcional)

Requiere PyTorch y scikit-learn (`pip install torch scikit-learn`).

```
cd entrenamiento
python entrenar_cnn.py      # validación cruzada + entrena y guarda modelo.pt
python exportar_pesos.py    # genera modelo_cnn.npz
cp modelo_cnn.npz ../modelo/modelo_cnn.npz
```

Los textos de entrenamiento están en `entrenamiento/datos.py`; agrega o corrige ejemplos ahí para mejorar el modelo.
