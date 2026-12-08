# Sample a fully specified, observed SCM, with 30 nodes and about 48 edges by
# default. Extra nodes are assigned to four stages and three modules. Edges
# go forward, favoring nearby stages and pairs in the same module. A fixed
# backbone gives discrete A two observed confounders, an assignment-only
# cause, and both direct and mediated paths to the continuous outcome Y.
# The sampler caps in-degree at four and gives each non-baseline node a parent.
# Roots are Gaussian, binary, or ordinal. Other nodes combine standardized
# parents through linear, tanh, or threshold effects, sometimes with a pairwise
# interaction. Continuous nodes add Gaussian noise with node-specific scales.
# Discrete nodes use ordered-logistic probabilities and independent uniform
# noise. Only A mixes in uniform assignment, giving a per-level probability
# floor of overlap / a_levels. Parent scales come from a separate pilot with
# randomized A, so changing overlap at a fixed seed leaves the rest of the
# SCM unchanged.
# Fit a regressor for Y on simulated rows, excluding Y, the assignment-only
# cause, and two distractor leaves from its inputs. ECMGenerator uses that
# fixed regressor for predictions on fresh observational and interventional draws.

from copy import deepcopy

import networkx as nx
import numpy as np
from dowhy import gcm
from dowhy.gcm.causal_mechanisms import FunctionalCausalModel
from dowhy.gcm.causal_models import PARENTS_DURING_FIT
from dowhy.graph import get_ordered_predecessors
from scipy import stats
from scipy.special import expit
from xgboost import XGBRegressor

from .ecm_generator import ECMGenerator


def sample_causal_dag(
    n_nodes: int = 30, *, a_levels: int = 3, overlap: float = 0.3, seed: int | None = None
) -> gcm.StructuralCausalModel:
    """Sample a ready-to-draw SCM with A coded as integers 0 through a_levels - 1.

    overlap is the weight of uniform assignment, so P(A=a | parents) is at
    least overlap / a_levels for every level. The graph is available as .graph.
    """
    # Each entry is (stage, module, number of levels); None denotes continuous.
    layout = {
        "W0": (0, 0, None), "W1": (0, 1, 2), "Z": (0, 2, None),
        "A": (1, 0, a_levels),
        "M0": (2, 0, None), "M1": (2, 1, 2), "Q": (2, 2, None),
        "M2": (3, 1, 3), "N0": (3, 0, None), "N1": (3, 2, 2),
        "Y": (4, 0, None),
    }
    if not isinstance(n_nodes, (int, np.integer)) or n_nodes < len(layout):
        raise ValueError(f"n_nodes must be an integer of at least {len(layout)}")
    if not isinstance(a_levels, (int, np.integer)) or a_levels < 2:
        raise ValueError("a_levels must be an integer of at least 2")
    if not 0 <= overlap <= 1:
        raise ValueError("overlap must be between 0 and 1")

    design_seed, pilot_seed, noise_seed = np.random.SeedSequence(seed).spawn(3)
    rng, pilot_rng = np.random.default_rng(design_seed), np.random.default_rng(pilot_seed)
    for i in range(n_nodes - len(layout)):
        levels = rng.choice([0, 2, 3], p=[0.6, 0.25, 0.15])
        layout[f"X{i}"] = (rng.integers(4), rng.integers(3), int(levels) or None)

    graph = nx.DiGraph()
    graph.add_nodes_from(
        (node, dict(stage=stage, module=module, levels=levels))
        for node, (stage, module, levels) in layout.items()
    )
    graph.add_edges_from([
        ("W0", "A"), ("W0", "M0"), ("W1", "A"), ("W1", "M1"), ("Z", "A"),
        ("A", "M0"), ("A", "M1"), ("M1", "M2"),
        ("A", "Y"), ("M0", "Y"), ("M2", "Y"), ("Q", "Y"),
    ])
    graph.graph["predictor_features"] = tuple(
        node for node in layout if node not in {"Y", "Z", "N0", "N1"}
    )

    candidates, weights = [], []
    for source, (stage, module, _) in layout.items():
        if source in {"Z", "N0", "N1"}:
            continue
        for target, (later_stage, target_module, _) in layout.items():
            gap = later_stage - stage
            if gap <= 0 or graph.has_edge(source, target) or (source, target) == ("A", "Q"):
                continue
            candidates.append((source, target))
            weights.append((3 if module == target_module else 1) * 0.5 ** (gap - 1))

    # Sorting exponential draws gives a weighted order without replacement.
    order = np.argsort(rng.exponential(size=len(candidates)) / weights)
    for i in order:
        source, target = candidates[i]
        if graph.in_degree(target) == 0:
            graph.add_edge(source, target)
    for i in order:
        if graph.number_of_edges() >= round(1.6 * n_nodes):
            break
        source, target = candidates[i]
        if graph.in_degree(target) < 4:
            graph.add_edge(source, target)

    model = gcm.StructuralCausalModel(graph)
    pilot, n_pilot = {}, 2048
    for node, node_seed in zip(nx.topological_sort(graph), noise_seed.spawn(n_nodes)):
        parents = get_ordered_predecessors(graph, node)
        levels = layout[node][2]
        sample_rng = np.random.default_rng(node_seed)
        if not parents:
            if levels is None:
                distribution, params = stats.norm, dict(loc=0, scale=1)
            elif levels == 2:
                distribution, params = stats.bernoulli, dict(p=rng.uniform(0.25, 0.75))
            else:
                distribution, params = stats.randint, dict(low=0, high=levels)
            mechanism = gcm.ScipyDistribution(distribution, random_state=sample_rng, **params)
            pilot[node] = distribution.rvs(size=n_pilot, random_state=pilot_rng, **params)
        else:
            parent_samples = np.column_stack([pilot[parent] for parent in parents])
            mechanism = _NodeMechanism(
                parent_samples, levels, overlap if node == "A" else 0, rng, sample_rng
            )
            if node == "A":
                pilot[node] = pilot_rng.integers(a_levels, size=n_pilot)
            else:
                pilot[node] = mechanism.evaluate(
                    parent_samples, mechanism.draw_noise_samples(n_pilot, pilot_rng)
                )
        model.set_causal_mechanism(node, mechanism)
        graph.nodes[node][PARENTS_DURING_FIT] = parents
    return model


def fit_ecm_generator(
    model: gcm.StructuralCausalModel, *, n_train: int = 5000, seed: int | None = None
) -> ECMGenerator:
    """Train a regressor for a sampled SCM's Y and wrap it in an ECM generator."""
    if not isinstance(n_train, (int, np.integer)) or n_train < 2:
        raise ValueError("n_train must be an integer of at least 2")
    features = model.graph.graph["predictor_features"]
    training = gcm.draw_samples(model, n_train)
    predictor = XGBRegressor(random_state=seed, n_jobs=1)
    predictor.fit(training[list(features)], training["Y"])
    return ECMGenerator(model, predictor, features=features)


class _NodeMechanism(FunctionalCausalModel):
    def __init__(self, pilot_parents, levels, overlap, rng, sample_rng):
        self.center = pilot_parents.mean(axis=0)
        self.scale = np.maximum(pilot_parents.std(axis=0), 0.2)
        n_parents = pilot_parents.shape[1]
        self.weights = (
            rng.choice([-1, 1], n_parents) * rng.uniform(0.5, 1.2, n_parents) / np.sqrt(n_parents)
        )
        self.tanh = rng.random(n_parents) < 0.4
        self.threshold = (rng.random(n_parents) < 0.25) & ~self.tanh
        self.interaction = (
            rng.choice(n_parents, 2, replace=False) if n_parents > 1 and rng.random() < 0.3 else None
        )
        self.interaction_weight = rng.uniform(-0.7, 0.7)
        self.levels = levels
        self.overlap = overlap
        self.noise_scale = rng.uniform(0.4, 0.9)
        self.rng = sample_rng

    def evaluate(self, parent_samples, noise_samples):
        z = np.clip((parent_samples - self.center) / self.scale, -3, 3)
        x = z.copy()
        x[:, self.tanh] = np.tanh(z[:, self.tanh])
        x[:, self.threshold] = np.where(z[:, self.threshold] > 0, 1, -1)
        signal = x @ self.weights
        if self.interaction is not None:
            left, right = self.interaction
            signal += self.interaction_weight * np.tanh(z[:, left]) * np.tanh(z[:, right])
        noise = noise_samples.reshape(-1)
        if self.levels is None:
            return signal + self.noise_scale * noise

        cutoffs = np.linspace(-2, 2, self.levels + 1)[1:-1]
        cdf = expit(cutoffs - signal[:, None])
        cdf = (1 - self.overlap) * cdf + self.overlap * np.arange(1, self.levels) / self.levels
        return (noise[:, None] > cdf).sum(axis=1)

    def draw_noise_samples(self, num_samples, rng=None):
        rng = self.rng if rng is None else rng
        return rng.normal(size=num_samples) if self.levels is None else rng.random(num_samples)

    def fit(self, X, Y):
        pass  # The simulator supplies the mechanism instead of fitting it.

    def clone(self):
        return deepcopy(self)
