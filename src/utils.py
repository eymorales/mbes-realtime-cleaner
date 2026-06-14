import numpy as np
import laspy


def load_las_file(filepath: str) -> np.ndarray:
    """Lee un archivo .las o .laz real y extrae las coordenadas X, Y, Z como matriz NumPy"""
    with laspy.open(filepath) as fh:
        las = fh.read()
        # Apilar las coordenadas X, Y, Z
        points = np.vstack((las.x, las.y, las.z)).transpose()
    return points


def generate_mock_stream(total_pings: int = 30) -> list[np.ndarray]:
    """Genera ráfagas de datos simulados para pruebas rápidas de la pipeline."""
    stream_data = []
    for i in range(total_pings):
        y_coord = i * 0.4
        x = np.linspace(-15, 15, 800)
        z = np.sin(x * 0.1) - 20.0 + np.random.normal(0, 0.03, size=x.shape)
        fondo = np.stack((x, np.full_like(x, y_coord), z), axis=-1)

        # Añadir ruido aleatorio flotando en la columna de agua
        n_noise = 30
        rx = np.random.uniform(-14, 14, n_noise)
        ry = np.full(n_noise, y_coord)
        rz = np.random.uniform(
            -18, -5, n_noise
        )  # <-- Aquí estaba el fallo (decía noise_z)
        ruido = np.stack((rx, ry, rz), axis=-1)

        stream_data.append(np.vstack((fondo, ruido)))
    return stream_data
