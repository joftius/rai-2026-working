"""Explanatory causal model for a treatment A and numeric outcome Y."""

import networkx as nx
import pandas as pd
from dowhy import gcm
from dowhy.causal_identifier.auto_identifier import BackdoorAdjustment, identify_backdoor


class ECM:
    """Wrap a ready-to-sample DoWhy model. Hidden nodes are ineligible for adjustment."""

    def __init__(self, model: gcm.ProbabilisticCausalModel, *, hidden=()):
        self.model = model
        self.hidden = frozenset(hidden)
        if not {"A", "Y"} <= self.dag.nodes:
            raise ValueError("The DAG must contain A and Y")
        if not self.hidden <= self.dag.nodes or self.hidden & {"A", "Y"}:
            raise ValueError("Hidden variables must be DAG nodes other than A and Y")
        if not nx.is_directed_acyclic_graph(self.dag):
            raise ValueError("The model graph must be a directed acyclic graph")

    @property
    def dag(self):
        """The graph whose nodes hold the DoWhy generating mechanisms."""
        return self.model.graph

    @property
    def order(self) -> list[str]:
        """Variable names in an order that visits parents before their children."""
        return list(nx.topological_sort(self.dag))

    def sample(self, n: int) -> pd.DataFrame:
        """Draw n observational rows, including every DAG variable."""
        if n < 1:
            raise ValueError("n must be positive")
        return gcm.draw_samples(self.model, n)

    def doA(self, a, n: int = 10_000) -> float:
        """Estimate E[Y | do(A=a)] from n interventional draws."""
        if n < 1:
            raise ValueError("n must be positive")
        data = gcm.interventional_samples(
            self.model, {"A": lambda _: a}, num_samples_to_draw=n
        )
        return float(data["Y"].mean())

    def adjustment_set(self) -> list[str]:
        """Find an observed backdoor set for AIPW. An empty list means none is needed."""
        sets = identify_backdoor(
            self.dag, ["A"], ["Y"], self.dag.nodes - self.hidden,
            backdoor_adjustment=BackdoorAdjustment.BACKDOOR_MIN,
        )
        if not sets:
            raise ValueError("No observed backdoor adjustment set exists for A and Y")
        return sorted(sets[0].get_adjustment_variables())
