"""Inferencia de la CNN 1D a nivel de carácter, implementada solo con NumPy.

El modelo se entrenó con PyTorch (ver entrenamiento/entrenar_cnn.py) y sus pesos se exportaron a
modelo/modelo_cnn.npz. Así la aplicación no necesita instalar PyTorch para clasificar.
"""
import unicodedata
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

RUTA_MODELO = Path(__file__).parent / "modelo" / "modelo_cnn.npz"
MAXLEN = 120
KERNELS = (3, 4, 5)

# Nombre que se muestra al usuario para cada clase del modelo
NOMBRES = {
    "Busqueda_Informada": "Búsqueda informada",
    "Busqueda_No_Informada": "Búsqueda no informada",
    "Busqueda_Evolutiva": "Búsqueda evolutiva",
    "No_Es_algoritmo": "No es un algoritmo de búsqueda",
}


def normalizar(texto: str) -> str:
    """Minúsculas y sin acentos (igual que en el entrenamiento)."""
    t = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


class ClasificadorCNN:
    def __init__(self, ruta=RUTA_MODELO):
        p = np.load(ruta)
        self.alfabeto = str(p["alfabeto"])
        self.clases = [str(c) for c in p["clases"]]
        self.indice = {c: i + 2 for i, c in enumerate(self.alfabeto)}  # 0 = relleno, 1 = desconocido
        self.emb = p["emb"]
        self.conv = {k: (p[f"w{k}"], p[f"b{k}"]) for k in KERNELS}
        self.fc_w, self.fc_b = p["fc_w"], p["fc_b"]

    def codificar(self, texto: str) -> np.ndarray:
        ids = [self.indice.get(c, 1) for c in normalizar(texto)][:MAXLEN]
        return np.array(ids + [0] * (MAXLEN - len(ids)))

    def probabilidades(self, texto: str) -> dict:
        e = self.emb[self.codificar(texto)]                       # (L, E)
        ramas = []
        for k, (w, b) in self.conv.items():
            x = np.pad(e, ((k // 2, k // 2), (0, 0)))             # relleno como Conv1d(padding=k//2)
            ventanas = sliding_window_view(x, k, axis=0)          # (L', E, k)
            h = np.einsum("tek,fek->tf", ventanas, w) + b         # (L', filtros)
            ramas.append(np.maximum(h, 0).max(axis=0))            # ReLU + max pooling global
        z = np.concatenate(ramas) @ self.fc_w.T + self.fc_b       # sin dropout en inferencia
        z = np.exp(z - z.max())
        p = z / z.sum()
        return {c: float(v) for c, v in zip(self.clases, p)}

    def clasificar(self, texto: str):
        """Devuelve (clase_predicha, probabilidades de las 4 clases)."""
        p = self.probabilidades(texto)
        return max(p, key=p.get), p
