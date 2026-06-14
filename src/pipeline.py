import time
import numpy as np
from src.filters import PointCloudCleaner


class SonarStreamingPipeline:
    def __init__(self, cleaner: PointCloudCleaner):
        self.cleaner = cleaner
        self.clean_history = []
        self.noise_history = []

    def process_stream(self, data_stream: list[np.ndarray]):
        print("🚢 Iniciando procesamiento de flujo batimétrico optimizado...")
        print("=" * 60)

        for idx, ping_points in enumerate(data_stream):
            t_start = time.perf_counter()

            # PASO 1: Filtro Estadístico (Para el ruido grueso en la columna de agua)
            clean_sor, noise_sor = self.cleaner.remove_statistical_outliers(ping_points)

            # PASO 2: Filtro de Radio (Para el ruido fino que contamina el fondo)
            # Buscamos que haya al menos 6 vecinos en un radio de 0.4 metros
            clean_final, noise_ror = self.cleaner.remove_radius_outliers(
                clean_sor, radius=0.4, min_neighbors=6
            )

            # El ruido total de este ping es la suma de lo que pilló el SOR y el ROR
            total_noise = (
                np.vstack((noise_sor, noise_ror)) if len(noise_ror) > 0 else noise_sor
            )

            # PASO 3: Downsampling para aligerar la malla final
            if len(clean_final) > 0:
                clean_final = self.cleaner.downsample_grid(clean_final, voxel_size=0.05)

            latency = (time.perf_counter() - t_start) * 1000

            self.clean_history.append(clean_final)
            self.noise_history.append(total_noise)

            print(
                f"[PING {idx:03d}] Entrada: {len(ping_points)} pts | "
                f"Limpio: {len(clean_final)} pts | Ruido: {len(total_noise)} pts | "
                f"Latencia: {latency:.2f}ms"
            )

        print("=" * 60)
        print("✅ Procesamiento de flujo completo.")

    def get_results(self) -> tuple[np.ndarray, np.ndarray]:
        return np.vstack(self.clean_history), np.vstack(self.noise_history)
