"""Demo de la parte 1 (manos / actividad): el SVM entrenado sobre DINOv2 aplicado a la webcam.

    uv run python scripts/dino/demo_actividad.py                    # webcam
    uv run python scripts/dino/demo_actividad.py --video clip.mp4   # un vídeo: guarda data/videos/procesados/clip.mp4
    uv run python scripts/dino/demo_actividad.py --guardar actividad.mp4   # webcam, guardando el vídeo anotado

Necesita el modelo que guarda scripts/dino/dino_statefarm.py (data/models/svm_statefarm_dinov2_small.joblib).

Cada fotograma pasa por el mismo preprocesado que en el entrenamiento (recorte a 4:3, 224x168,
normalización de ImageNet), DINOv2 da el token CLS y el SVM puntúa las 10 clases. Para que la
etiqueta no salte de un fotograma a otro se promedian las puntuaciones de los últimos fotogramas.

Con --video, el vídeo procesado (con las anotaciones) se guarda en data/videos/procesados/ con el
mismo nombre que el original (--sin-guardar para no hacerlo). Los crudos de video_conductor.py
están en data/videos/crudos/. Con la webcam no se guarda nada salvo con
--guardar, porque sale vuestra cara.

Resultados de cada prueba: results/pruebas/actividad_<fecha>.csv (una fila por fotograma, sin
imágenes) y un resumen en la terminal al salir. Mientras haces una acción, pulsa su número
(0 = conduce ... 9 = habla copiloto) para marcar lo que haces de verdad: el resumen da entonces el
acierto por clase. Con - se deja de marcar.

Ojo: State Farm está grabado con la cámara a la DERECHA del conductor (desde el copiloto) y algo
elevada. Con la webcam de frente, el modelo ve una escena que nunca ha visto y fallará.

Teclas: 0-9 = marcar la acción real, - = sin marcar, q o Esc = salir.
"""

import argparse
import csv
import sys
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mediapipe"))  # scripts/mediapipe/, donde está demo_webcam.py
from demo_webcam import ROOT, texto  # noqa: E402
from dino_statefarm import distancia_a_soportes  # noqa: E402  (en esta misma carpeta)

VENTANA = "Monitor del conductor - actividad"


def gpu_compatible():
    """True si hay GPU y esta versión de torch trae kernels para ella (igual que en el entrenamiento)."""
    if not torch.cuda.is_available():
        return False
    mayor, menor = torch.cuda.get_device_capability(0)
    return f"sm_{mayor}{menor}" in torch.cuda.get_arch_list()


def recortar_4_3(imagen):
    """Recorte central a proporción 4:3, la de State Farm (640x480). Las webcams suelen dar 16:9."""
    h, w = imagen.shape[:2]
    if w * 3 > h * 4:  # demasiado ancha
        nuevo = h * 4 // 3
        return imagen[:, (w - nuevo) // 2:(w + nuevo) // 2]
    nuevo = w * 3 // 4
    return imagen[(h - nuevo) // 2:(h + nuevo) // 2]


def resumen(filas, clases):
    """Tiempo que se predijo cada clase y, en los fotogramas marcados, el acierto por clase."""
    print(f"\n{len(filas)} fotogramas; distancia mediana a lo aprendido: "
          f"{np.median([f['distancia'] for f in filas]):.1f}")
    print("Predicción (porcentaje de fotogramas):")
    for c, n in Counter(f["prediccion"] for f in filas).most_common():
        print(f"  {c:15s} {n / len(filas):6.1%}")
    marcadas = [f for f in filas if f["real"]]
    if not marcadas:
        print("Sin fotogramas marcados con la acción real (teclas 0-9): no hay acierto que calcular.")
        return
    aciertos = sum(f["real"] == f["prediccion"] for f in marcadas)
    print(f"\nAcierto en los {len(marcadas)} fotogramas marcados: {aciertos / len(marcadas):.1%}")
    for real in clases:
        de_esta = [f for f in marcadas if f["real"] == real]
        if de_esta:
            mas = Counter(f["prediccion"] for f in de_esta).most_common(1)[0][0]
            bien = sum(f["prediccion"] == real for f in de_esta) / len(de_esta)
            print(f"  {real:15s} acierto {bien:6.1%}  ({len(de_esta)} fotogramas; predice sobre todo: {mas})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="usar un vídeo en vez de la webcam")
    ap.add_argument("--camara", type=int, default=0, help="índice de la webcam")
    ap.add_argument("--modelo", default=str(ROOT / "data" / "models" / "svm_statefarm_dinov2_small.joblib"))
    ap.add_argument("--suavizado", type=int, default=10, help="fotogramas que se promedian")
    ap.add_argument("--guardar", help="guardar el vídeo con las anotaciones (.mp4; no lo subáis si sale vuestra cara)")
    ap.add_argument("--sin-guardar", action="store_true", help="con --video, no guardar el vídeo procesado")
    ap.add_argument("--sin-ventana", action="store_true", help="procesar sin mostrar nada (con --video)")
    args = ap.parse_args()
    if args.video and not args.guardar and not args.sin_guardar:
        # Crudos y procesados en carpetas distintas, mismo nombre: .../x.mp4 -> data/videos/procesados/x.mp4
        args.guardar = str(ROOT / "data" / "videos" / "procesados" / f"{Path(args.video).stem}.mp4")

    if not Path(args.modelo).exists():
        raise SystemExit("Falta el modelo: uv run python scripts/dino/dino_statefarm.py")
    guardado = joblib.load(args.modelo)
    svm, clases = guardado["svm"], guardado["clases"]
    limite = guardado.get("distancia_max")  # por encima: imagen fuera de lo aprendido
    if limite is None:
        print("Aviso: modelo sin límite de distancia; reentrena con scripts/dino/dino_statefarm.py")
    preprocesado = transforms.Compose([
        transforms.Resize(guardado["tamano"], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dispositivo = torch.device("cuda" if gpu_compatible() else "cpu")
    dinov2 = torch.hub.load("facebookresearch/dinov2", guardado["dinov2"], trust_repo=True, skip_validation=True)
    dinov2 = dinov2.to(dispositivo).eval()

    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara o el vídeo (en WSL: ver INSTALL.txt, webcam con usbipd)")
    if not args.video:
        # MJPG a 640x480 (la resolución de State Farm): sin comprimir, la webcam va a pocos fps,
        # sobre todo cuando llega a WSL por USB/IP
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not args.sin_ventana:
        cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)

    registro = ROOT / "results" / "pruebas" / f"actividad_{datetime.now():%Y%m%d_%H%M%S}.csv"
    registro.parent.mkdir(parents=True, exist_ok=True)
    fichero = registro.open("w", newline="", encoding="utf-8")
    escritor_csv = csv.DictWriter(fichero, ["segundo", "real", "prediccion", "distancia", *clases])
    escritor_csv.writeheader()

    ultimas = deque(maxlen=args.suavizado)  # puntuaciones del SVM de los últimos fotogramas
    filas, real = [], ""
    escritor, n, inicio = None, 0, time.perf_counter()
    while True:
        ok, imagen = cap.read()
        if not ok:
            break
        n += 1
        t = n / fps_video if args.video else time.perf_counter() - inicio
        imagen = recortar_4_3(imagen)
        rgb = Image.fromarray(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            cls = dinov2.forward_features(preprocesado(rgb).unsqueeze(0).to(dispositivo))["x_norm_clstoken"]
        cls = cls.cpu().numpy()
        ultimas.append(svm.decision_function(cls)[0])  # una puntuación por clase
        distancia = float(distancia_a_soportes(svm, cls)[0])

        media = np.mean(ultimas, axis=0)
        orden = np.argsort(media)[::-1]
        fila = {"segundo": round(t, 2), "real": real, "prediccion": clases[orden[0]],
                "distancia": round(distancia, 2), **{c: round(float(p), 3) for c, p in zip(clases, media)}}
        escritor_csv.writerow(fila)
        filas.append(fila)

        texto(imagen, f"actividad: {clases[orden[0]]}", 0, (0, 255, 255))
        for k, c in enumerate(orden[1:3], start=1):
            texto(imagen, f"  luego: {clases[c]}", k, (200, 200, 200))
        if real:
            texto(imagen, f"real (marcado): {real}", 3, (0, 255, 0) if real == clases[orden[0]] else (0, 0, 255))
        texto(imagen, f"{n / (time.perf_counter() - inicio):.1f} fps ({dispositivo})", 4)
        if limite is not None:
            # Verde: la imagen se parece a las de entrenamiento. Rojo: el SVM no tiene información
            # de ella y su respuesta no vale (con el kernel RBF devuelve siempre la misma clase).
            fuera = distancia > limite
            texto(imagen, f"distancia {distancia:.0f} (limite {limite:.0f})"
                          + ("  FUERA DE LO APRENDIDO" if fuera else ""), 5, (0, 0, 255) if fuera else (0, 255, 0))

        if args.guardar:
            if escritor is None:
                Path(args.guardar).parent.mkdir(parents=True, exist_ok=True)
                h, w = imagen.shape[:2]
                escritor = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (w, h))
            escritor.write(imagen)
        if not args.sin_ventana:
            cv2.imshow(VENTANA, imagen)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if ord("0") <= tecla <= ord("9"):
                real = clases[tecla - ord("0")]
            elif tecla == ord("-"):
                real = ""
        elif n % 50 == 0:
            print(f"  fotograma {n}: {clases[orden[0]]}")

    cap.release()
    fichero.close()
    if escritor:
        escritor.release()
    cv2.destroyAllWindows()
    if filas:
        resumen(filas, clases)
    print(f"\n{n} fotogramas a {n / (time.perf_counter() - inicio):.1f} fps. Registro: {registro.relative_to(ROOT)}")
    if escritor:
        print(f"Vídeo procesado: {args.guardar}")


if __name__ == "__main__":
    main()
