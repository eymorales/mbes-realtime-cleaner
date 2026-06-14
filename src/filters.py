import numpy as np
from scipy.spatial import KDTree

class PointCloudCleaner:
    def __init__(self, nb_neighbors: int = 20, std_ratio: float = 1.5):
        self.nb_neighbors = nb_neighbors
        self.std_ratio = std_ratio

    def remove_statistical_outliers(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Elimina ruido aislado (peces, burbujas) usando un KD-Tree de SciPy."""
        if len(points) < self.nb_neighbors:
            return points, np.empty((0, 3))
            
        # 1. Construir el árbol espacial 3D
        tree = KDTree(points)
        
        # 2. Consultar la distancia a los K vecinos más cercanos
        # k=nb_neighbors + 1 porque el primer vecino es el propio punto a distancia 0
        distances, _ = tree.query(points, k=self.nb_neighbors + 1)
        
        # Ignoramos la primera columna (distancia a sí mismo) y calculamos la media por punto
        mean_distances = np.mean(distances[:, 1:], axis=1)
        
        # 3. Calcular el umbral global basado en la desviación estándar
        avg_dist = np.mean(mean_distances)
        std_dist = np.std(mean_distances)
        threshold = avg_dist + self.std_ratio * std_dist
        
        # 4. Separar puntos limpios de los outliers (ruido)
        inlier_mask = mean_distances < threshold
        
        clean = points[inlier_mask]
        noise = points[~inlier_mask]
        
        return clean, noise

    def downsample_grid(self, points: np.ndarray, voxel_size: float = 0.1) -> np.ndarray:
        """Reduce la densidad agrupando puntos en una rejilla 3D usando NumPy."""
        if len(points) == 0:
            return points
            
        # Agrupamos los puntos dividiendo por el tamaño del voxel y redondeando
        coords = (points / voxel_size).astype(int)
        
        # Nos quedamos con un único punto por cada celda única de la rejilla
        _, indices = np.unique(coords, axis=0, return_index=True)
        
        return points[indices]

    def remove_radius_outliers(
        self, points: np.ndarray, radius: float = 0.4, min_neighbors: int = 6
    ) -> tuple[np.ndarray, np.ndarray]:
        """Elimina puntos con baja densidad local según vecinos en un radio fijo."""
        if len(points) == 0:
            return points, np.empty((0, 3))

        tree = KDTree(points)

        # query_ball_point incluye el propio punto; por eso usamos >= min_neighbors + 1
        neighbor_lists = tree.query_ball_point(points, r=radius)
        inlier_mask = np.array(
            [len(neighbors) >= (min_neighbors + 1) for neighbors in neighbor_lists],
            dtype=bool,
        )

        clean = points[inlier_mask]
        noise = points[~inlier_mask]
        return clean, noise