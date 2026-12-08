import os
import numpy as np
import matplotlib.pyplot as plt


class GeneticRouteOptimizer:
    """Optimizador evolutivo para ruteo logístico (TSP) con cruce OX1 y elitismo."""

    def __init__(
        self,
        coords: np.ndarray,
        pop_size: int = 120,
        elite_size: int = 12,
        mutation_rate: float = 0.18,
        generations: int = 300,
        seed: int = 42,
    ):
        self.coords = coords
        self.n_nodes = len(coords)
        self.pop_size = pop_size
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate
        self.generations = generations
        self.rng = np.random.default_rng(seed)
        self.dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    def route_distance(self, route: np.ndarray) -> float:
        next_stops = np.roll(route, -1)
        return float(np.sum(self.dist_matrix[route, next_stops]))

    def _tournament_select(self, pop: list[np.ndarray], distances: np.ndarray, k: int = 4) -> np.ndarray:
        candidates = self.rng.choice(len(pop), size=k, replace=False)
        winner_idx = candidates[np.argmin(distances[candidates])]
        return pop[winner_idx]

    def _order_crossover_ox1(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        a, b = sorted(self.rng.choice(self.n_nodes, size=2, replace=False))
        child = np.full(self.n_nodes, -1, dtype=int)
        child[a:b] = parent1[a:b]

        p2_remaining = [gene for gene in parent2 if gene not in child[a:b]]
        fill_positions = [i for i in range(self.n_nodes) if child[i] == -1]
        for pos, gene in zip(fill_positions, p2_remaining):
            child[pos] = gene
        return child

    def _inversion_mutate(self, route: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.mutation_rate:
            a, b = sorted(self.rng.choice(self.n_nodes, size=2, replace=False))
            route = route.copy()
            route[a:b] = route[a:b][::-1]
        return route

    def solve(self) -> tuple[np.ndarray, np.ndarray, list[float]]:
        population = [self.rng.permutation(self.n_nodes) for _ in range(self.pop_size)]
        initial_route = population[0].copy()
        history_best = []

        for _ in range(self.generations):
            distances = np.array([self.route_distance(ind) for ind in population])
            ranked_idx = np.argsort(distances)
            history_best.append(float(distances[ranked_idx[0]]))

            # Elitismo: preservamos las mejores soluciones intactas
            next_pop = [population[i].copy() for i in ranked_idx[: self.elite_size]]

            while len(next_pop) < self.pop_size:
                p1 = self._tournament_select(population, distances)
                p2 = self._tournament_select(population, distances)
                child = self._order_crossover_ox1(p1, p2)
                child = self._inversion_mutate(child)
                next_pop.append(child)

            population = next_pop

        final_distances = np.array([self.route_distance(ind) for ind in population])
        best_route = population[int(np.argmin(final_distances))]
        return initial_route, best_route, history_best


def run_simulation() -> None:
    os.makedirs("assets", exist_ok=True)
    rng = np.random.default_rng(7)
    coords = rng.uniform(0, 100, size=(28, 2))

    optimizer = GeneticRouteOptimizer(coords=coords, generations=300)
    init_route, best_route, history = optimizer.solve()

    d_init = optimizer.route_distance(init_route)
    d_best = optimizer.route_distance(best_route)
    saving_pct = (1 - d_best / d_init) * 100

    print(f"Distancia inicial aleatoria : {d_init:.2f} km")
    print(f"Distancia óptima alcanzada  : {d_best:.2f} km")
    print(f"Reducción logística lograda : {saving_pct:.1f}%")

    # Gráfico comparativo y curva de convergencia
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    closed_best = np.append(best_route, best_route[0])
    axes[0].plot(coords[closed_best, 0], coords[closed_best, 1], "-o", color="#1f77b4", lw=2)
    axes[0].scatter(coords[best_route[0], 0], coords[best_route[0], 1], color="crimson", s=120, zorder=5, label="Centro Distribución")
    axes[0].set_title(f"Ruta Optimizada ({d_best:.1f} km | -{saving_pct:.1f}%)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history, color="#2ca02c", lw=2)
    axes[1].set_title("Curva de Convergencia Evolutiva")
    axes[1].set_xlabel("Generación")
    axes[1].set_ylabel("Distancia Total (km)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("assets/ga_optimization.png", dpi=150)
    plt.close()
    print("Visualización exportada en assets/ga_optimization.png")


if __name__ == "__main__":
    run_simulation()

