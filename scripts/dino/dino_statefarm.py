"""Parte 1 (manos / actividad): DINOv2 congelado + SVM sobre State Farm.

    uv run python scripts/dino/dino_statefarm.py                 # entrena y evalúa
    uv run python scripts/dino/dino_statefarm.py --modelo base   # otra variante de DINOv2

Es la versión en script de notebooks/01_dino_statefarm.ipynb (allí está explicado paso a paso).
Mismo enfoque que la práctica 07 (07_Ejemplos_uso_DINOv2.ipynb, apartado 5): el token CLS de
DINOv2 como descriptor de la imagen y un clasificador ligero encima, sin ajustar la red. Solo se
entrena el SVM.

1. Partición por conductor (26 conductores -> 18 train, 4 validación, 4 test, semilla fija).
2. Embeddings: imágenes de 640x480 a 224x168 (4:3 y múltiplos del parche de 14), normalización de
   ImageNet, token CLS. Se guardan por bloques en data/embeddings/: si se corta, al volver a
   ejecutar solo se calculan los bloques que faltan.
3. SVM (RBF) con C elegido por F1 macro en validación; resultado final en test.
4. El mismo SVM con una partición aleatoria del mismo tamaño: el mismo conductor aparece en train
   y en test, y el acierto sale inflado (data leakage).

Salidas:
    results/particion_statefarm.csv                 partición usada (se sube al repositorio)
    results/dino_statefarm.json                     métricas
    results/figuras/dino_svm_confusion.png          matriz de confusión en test
    data/models/svm_statefarm_dinov2_<modelo>.joblib  SVM entrenado (lo usa demo_actividad.py)
"""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # solo se guardan figuras, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, pairwise_distances_argmin_min
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]  # scripts/dino/ -> raíz del proyecto
DATOS = ROOT / "data" / "statefarm"
RESULTADOS = ROOT / "results"

SEMILLA = 42
CONDUCTORES_VAL, CONDUCTORES_TEST = 4, 4
TAMANO = (168, 224)  # alto x ancho: 4:3 como el original, múltiplos de 14
BLOQUE = 2048  # imágenes por bloque de embeddings guardado
VALORES_C = [0.1, 1, 10]
NOMBRES_DINOV2 = {"small": "dinov2_vits14", "base": "dinov2_vitb14", "large": "dinov2_vitl14"}

CLASES = ["conduce", "escribe dcha.", "llama dcha.", "escribe izda.", "llama izda.",
          "radio", "bebe", "alcanza atrás", "se arregla", "habla copiloto"]  # c0 ... c9

PREPROCESADO = transforms.Compose([
    transforms.Resize(TAMANO, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def gpu_compatible():
    """True si hay GPU y esta versión de torch trae kernels para ella. Las GPU antiguas (p. ej. una
    GTX 1050 Ti, sm_61) ya no vienen en la build por defecto y fallarían con 'no kernel image'."""
    if not torch.cuda.is_available():
        return False
    mayor, menor = torch.cuda.get_device_capability(0)
    return f"sm_{mayor}{menor}" in torch.cuda.get_arch_list()


def particion_por_conductor(tabla):
    """Asigna cada conductor (no cada imagen) a train, val o test."""
    conductores = sorted(tabla["subject"].unique())
    np.random.default_rng(SEMILLA).shuffle(conductores)
    test = conductores[:CONDUCTORES_TEST]
    val = conductores[CONDUCTORES_TEST:CONDUCTORES_TEST + CONDUCTORES_VAL]
    return tabla["subject"].map(lambda c: "test" if c in test else "val" if c in val else "train")


class Imagenes(torch.utils.data.Dataset):
    def __init__(self, rutas):
        self.rutas = rutas

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as imagen:
            return PREPROCESADO(imagen.convert("RGB"))


def embeddings(rutas, modelo):
    """Token CLS de cada imagen, por bloques guardados en data/embeddings/ (los ya hechos se leen)."""
    carpeta = ROOT / "data" / "embeddings" / f"statefarm_dinov2_{modelo}"
    carpeta.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if gpu_compatible() else "cpu")
    red = None  # solo se carga DINOv2 si falta algún bloque

    inicio, bloques = time.perf_counter(), []
    for k in range(0, len(rutas), BLOQUE):
        fichero = carpeta / f"bloque_{k // BLOQUE:03d}.npy"
        if not fichero.exists():
            if red is None:
                red = torch.hub.load("facebookresearch/dinov2", NOMBRES_DINOV2[modelo],
                                     trust_repo=True, skip_validation=True).to(dispositivo).eval()
                print(f"Extrayendo embeddings con {NOMBRES_DINOV2[modelo]} en {dispositivo}...")
            lotes = torch.utils.data.DataLoader(Imagenes(rutas[k:k + BLOQUE]), batch_size=64,
                                                num_workers=min(4, os.cpu_count()))
            t = time.perf_counter()
            with torch.inference_mode():
                X = np.concatenate([red.forward_features(lote.to(dispositivo))["x_norm_clstoken"].cpu().numpy()
                                    for lote in lotes]).astype(np.float32)
            np.save(fichero, X)
            n = min(BLOQUE, len(rutas) - k)
            print(f"  {k + n}/{len(rutas)} ({n / (time.perf_counter() - t):.0f} imágenes/s)")
        bloques.append(np.load(fichero))
    X = np.concatenate(bloques)  # mismo orden de filas que driver_imgs_list.csv
    segundos = time.perf_counter() - inicio
    print(f"Embeddings: {X.shape} ({segundos:.0f} s{', desde la caché' if red is None else ''})")
    return X, segundos


def entrenar_svm(X_train, y_train, X_val, y_val):
    """Prueba varios C y devuelve (F1 en validación, C, modelo) del mejor."""
    mejor = None
    for C in VALORES_C:
        svm = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", random_state=SEMILLA))
        svm.fit(X_train, y_train)
        f1 = f1_score(y_val, svm.predict(X_val), average="macro")
        print(f"  C={C:<4} F1 macro en validación: {f1:.3f}")
        if mejor is None or f1 > mejor[0]:
            mejor = (f1, C, svm)
    return mejor


def distancia_a_soportes(svm, X):
    """Distancia (tras el StandardScaler) de cada fila al vector de soporte más cercano del SVM.

    El kernel RBF compara con los vectores de soporte: si una imagen está muy lejos de todos, el
    kernel vale ~0 y el SVM devuelve siempre la misma clase, sin mirar la imagen. Esta distancia
    sirve para avisar de que una imagen está fuera de lo aprendido (p. ej., la webcam de frente)."""
    escalador, svc = svm[0], svm[-1]
    return pairwise_distances_argmin_min(escalador.transform(X), svc.support_vectors_)[1]


def metricas(y_real, y_pred):
    return {"accuracy": round(accuracy_score(y_real, y_pred), 4),
            "f1_macro": round(f1_score(y_real, y_pred, average="macro"), 4)}


def guardar_matriz(y_real, y_pred, titulo, ruta):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_real, y_pred, display_labels=CLASES, normalize="true",
                                            values_format=".2f", cmap="Blues", colorbar=False, ax=ax,
                                            xticks_rotation=45)
    ax.set_title(titulo)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="small", choices=list(NOMBRES_DINOV2))
    args = ap.parse_args()
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)

    # 1. Datos y partición por conductor
    csv = DATOS / "driver_imgs_list.csv"
    if not csv.exists():
        raise SystemExit(f"No encuentro {csv}. Descomprime State Farm en data/statefarm/ (ver INSTALL.txt).")
    tabla = pd.read_csv(csv)
    tabla["particion"] = particion_por_conductor(tabla)
    RESULTADOS.mkdir(exist_ok=True)
    tabla.to_csv(RESULTADOS / "particion_statefarm.csv", index=False)
    print(tabla.groupby("particion")["subject"].agg(conductores="nunique", imagenes="size"), "\n")

    # 2. Embeddings
    rutas = [DATOS / "imgs" / "train" / c / f for c, f in zip(tabla["classname"], tabla["img"])]
    X, segundos = embeddings(rutas, args.modelo)
    y = tabla["classname"].str[1:].astype(int).to_numpy()
    parte = tabla["particion"].to_numpy()

    # 3. SVM con la partición por conductor
    print("\nPartición por conductor:")
    f1_val, C, svm = entrenar_svm(X[parte == "train"], y[parte == "train"], X[parte == "val"], y[parte == "val"])
    pred = svm.predict(X[parte == "test"])
    por_conductor = metricas(y[parte == "test"], pred)
    print(f"Test (conductores nuevos), C={C}: {por_conductor}")
    # Límite de "imagen conocida": percentil 99 de la distancia en validación (conductores nuevos,
    # mismo coche y cámara). Lo usa demo_actividad.py para avisar de imágenes fuera de lo aprendido.
    distancia_max = float(np.percentile(distancia_a_soportes(svm, X[parte == "val"]), 99))
    distancia_test = float(np.median(distancia_a_soportes(svm, X[parte == "test"])))
    print(f"Distancia a los vectores de soporte: mediana en test {distancia_test:.1f}, "
          f"límite (p99 en validación) {distancia_max:.1f}")

    # 4. El mismo experimento con partición aleatoria (con fuga entre conductores)
    idx_train, idx_resto = train_test_split(np.arange(len(y)), train_size=(parte == "train").sum(),
                                            stratify=y, random_state=SEMILLA)
    idx_val, idx_test = train_test_split(idx_resto, test_size=(parte == "test").sum(),
                                         stratify=y[idx_resto], random_state=SEMILLA)
    print("\nPartición aleatoria (con fuga):")
    _, C_aleatoria, svm_aleatoria = entrenar_svm(X[idx_train], y[idx_train], X[idx_val], y[idx_val])
    aleatoria = metricas(y[idx_test], svm_aleatoria.predict(X[idx_test]))
    print(f"Test (mismos conductores), C={C_aleatoria}: {aleatoria}")

    # 5. Resultados y modelo
    nombre = NOMBRES_DINOV2[args.modelo]
    resultados = {
        "modelo": f"{nombre} (token CLS) + StandardScaler + SVC rbf",
        "dispositivo": "cuda" if gpu_compatible() else "cpu",
        "semilla": SEMILLA,
        "conductores_test": sorted(tabla.loc[parte == "test", "subject"].unique()),
        "por_conductor": {"C": C, "f1_macro_val": round(f1_val, 4), **por_conductor},
        "distancia_soportes": {"mediana_test": round(distancia_test, 2), "limite_p99_val": round(distancia_max, 2)},
        "aleatoria": {"C": C_aleatoria, **aleatoria},
        "segundos_extraccion": round(segundos),
    }
    (RESULTADOS / "dino_statefarm.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    guardar_matriz(y[parte == "test"], pred,
                   f"DINOv2 {args.modelo} + SVM, conductores de test (accuracy {por_conductor['accuracy']:.0%})",
                   RESULTADOS / "figuras" / "dino_svm_confusion.png")

    ruta_svm = ROOT / "data" / "models" / f"svm_statefarm_dinov2_{args.modelo}.joblib"
    ruta_svm.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"svm": svm, "dinov2": nombre, "tamano": TAMANO, "clases": CLASES,
                 "distancia_max": distancia_max}, ruta_svm)
    print(f"\nGuardado: results/dino_statefarm.json, results/figuras/dino_svm_confusion.png "
          f"y {ruta_svm.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
