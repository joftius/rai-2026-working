"""Simulate explanatory data from a DoWhy model and a fixed predictor."""

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm

from .ecm import ECM


class ECMGenerator:
    """Use a ready-to-sample model and a callable or fitted predictor."""

    def __init__(self, model: gcm.ProbabilisticCausalModel, predictor, *, features, hidden=()):
        self.model = model
        self.predictor = predictor
        self.features = tuple(features)
        self.hidden = frozenset(hidden)
        if "Y_hat" in model.graph:
            raise ValueError("Y_hat is added by the generator and must not be in the input model")
        if not set(self.features) <= model.graph.nodes:
            raise ValueError("Predictor inputs must be nodes in the DoWhy model")

    @property
    def dag(self) -> nx.DiGraph:
        """Copy the generating graph's structure and add the prediction node."""
        dag = nx.DiGraph()
        dag.add_nodes_from(self.model.graph.nodes)
        dag.add_edges_from(self.model.graph.edges)
        dag.add_node("Y_hat")
        dag.add_edges_from((feature, "Y_hat") for feature in self.features)
        return dag

    def generate(self, n: int) -> ECM:
        """Draw n observational rows and attach their predictions."""
        if n < 1:
            raise ValueError("n must be positive")
        data = gcm.draw_samples(self.model, n)
        data["Y_hat"] = self._predict(data)
        return ECM(data, self.dag, hidden=self.hidden)

    def interventional_mean(self, treatment: str, value, *, n: int = 10_000) -> float:
        """Estimate the mean prediction after setting treatment to value."""
        if n < 1:
            raise ValueError("n must be positive")
        data = gcm.interventional_samples(
            self.model, {treatment: lambda _: value}, num_samples_to_draw=n
        )
        return float(self._predict(data).mean())

    def _predict(self, data: pd.DataFrame) -> np.ndarray:
        predict = getattr(self.predictor, "predict", self.predictor)
        values = np.asarray(predict(data[list(self.features)]))
        if values.shape != (len(data),) or values.dtype.kind not in "biuf":
            raise ValueError("The predictor must return one numeric value per row")
        return values
