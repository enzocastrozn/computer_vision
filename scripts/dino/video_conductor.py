"""Extra: monta un vídeo con las fotos de State Farm de un conductor, para probar demo_actividad.py.

    uv run python scripts/dino/video_conductor.py                         # p024, 20 fotos por clase
    uv run python scripts/dino/video_conductor.py --conductor p049 --fotos 10 --fps 4
    uv run python scripts/dino/demo_actividad.py --video data/videos/crudos/conductor_p024.mp4

State Farm son fotos sueltas (sacadas de vídeos), no grabaciones continuas: este script las pone
una detrás de otra, de c0 a c9, para ver en la demo cómo cambia la predicción. Por eso el vídeo
puede ir a saltos. Clasifica cada fotograma por separado, así que da igual para probar el modelo.

Usa un conductor de TEST (results/particion_statefarm.csv; con la semilla 42: p024, p049, p061 y
p064): el modelo no ha visto sus fotos. Con uno de train acertaría casi siempre y engañaría.

No se escribe la clase sobre la imagen (DINOv2 también vería ese texto); el script imprime en qué
segundo empieza cada acción, para marcarla en la demo con las teclas 0-9.

Los vídeos crudos y los procesados van en carpetas distintas, con el mismo nombre:

    data/videos/crudos/conductor_p024.mp4       crudo (este script)
    data/videos/procesados/conductor_p024.mp4   con las anotaciones (demo_actividad.py --video ...)

data/ no se sube: es material derivado de State Farm y su licencia no permite redistribuirlo.
"""

import argparse
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # scripts/dino/ -> raíz del proyecto
DATOS = ROOT / "data" / "statefarm"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conductor", default="p024", help="código del conductor (columna subject del CSV)")
    ap.add_argument("--fotos", type=int, default=20, help="fotos por clase")
    ap.add_argument("--fps", type=float, default=5, help="fotogramas por segundo del vídeo")
    ap.add_argument("--salida", help="ruta del vídeo (por defecto data/videos/crudos/conductor_<código>.mp4)")
    args = ap.parse_args()

    tabla = pd.read_csv(DATOS / "driver_imgs_list.csv")
    if args.conductor not in set(tabla["subject"]):
        raise SystemExit(f"No existe el conductor {args.conductor}. Hay: {', '.join(sorted(tabla['subject'].unique()))}")

    particion = ROOT / "results" / "particion_statefarm.csv"
    if particion.exists():
        p = pd.read_csv(particion)
        parte = p.loc[p["subject"] == args.conductor, "particion"].iloc[0]
        if parte != "test":
            test = ", ".join(sorted(p.loc[p["particion"] == "test", "subject"].unique()))
            print(f"AVISO: {args.conductor} es de {parte}: el modelo ya ha visto sus fotos y acertará de más. "
                  f"Conductores de test: {test}")

    salida = Path(args.salida) if args.salida else ROOT / "data" / "videos" / "crudos" / f"conductor_{args.conductor}.mp4"
    salida.parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (640, 480))

    n = 0
    print(f"Conductor {args.conductor}: en qué segundo empieza cada acción")
    for clase in [f"c{i}" for i in range(10)]:
        fotos = tabla[(tabla["subject"] == args.conductor) & (tabla["classname"] == clase)]["img"][:args.fotos]
        print(f"  {n / args.fps:5.1f} s  tecla {clase[1]}  {clase}  ({len(fotos)} fotos)")
        for foto in fotos:
            imagen = cv2.imread(str(DATOS / "imgs" / "train" / clase / foto))
            escritor.write(cv2.resize(imagen, (640, 480)))  # todas son 640x480; por si acaso
            n += 1
    escritor.release()
    print(f"Guardado {salida}: {n} fotogramas, {n / args.fps:.0f} s")


if __name__ == "__main__":
    main()
