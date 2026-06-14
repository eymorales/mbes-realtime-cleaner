import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from src.filters import PointCloudCleaner
from src.pipeline import SonarStreamingPipeline
from src.utils import generate_mock_stream, load_las_file


def main():
    cleaner = PointCloudCleaner(nb_neighbors=25, std_ratio=1.0)
    pipeline = SonarStreamingPipeline(cleaner)

    las_path = "data/muestra.las"

    if os.path.exists(las_path):
        print(f"📂 Cargando archivo batimétrico real: {las_path}")
        datos_reales = load_las_file(las_path)
        stream = np.array_split(datos_reales, min(50, len(datos_reales) // 1000))
    else:
        print("💡 Usando datos simulados de control...")
        stream = generate_mock_stream(total_pings=60)

    pipeline.process_stream(stream)
    puntos_limpios, puntos_ruido = pipeline.get_results()

    # Renderizado 3D con Matplotlib
    print("\n🖥️  Abriendo el Visor 3D con Matplotlib...")
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Dibujamos el fondo marino (Verde) y el ruido (Rojo)
    # Usamos un 'stride' o submuestreo [::5] para que el visor vaya fluido si hay muchos puntos
    if len(puntos_limpios) > 0:
        ax.scatter(
            puntos_limpios[::2, 0],
            puntos_limpios[::2, 1],
            puntos_limpios[::2, 2],
            c="green",
            s=1,
            label="Fondo Marino Limpio",
        )
    if len(puntos_ruido) > 0:
        ax.scatter(
            puntos_ruido[:, 0],
            puntos_ruido[:, 1],
            puntos_ruido[:, 2],
            c="red",
            s=5,
            label="Ruido / Peces",
        )

    ax.set_title("Filtro de Ruido en Sónar Multihaz (SciPy + NumPy)")
    ax.set_xlabel("X (Eslora)")
    ax.set_ylabel("Y (Trayectoria)")
    ax.set_zlabel("Z (Profundidad)")
    ax.legend()

    print("Mueve el ratón sobre la gráfica para rotar la nube de puntos.")
    plt.show()


if __name__ == "__main__":
    main()
