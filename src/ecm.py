"""Explanatory data with a causal DAG for the predicted outcome."""

import networkx as nx
import pandas as pd
from dowhy.causal_identifier.auto_identifier import BackdoorAdjustment, identify_backdoor


class ECM:
    """Hold rows with Y_hat and a DAG that includes the prediction node."""

    def __init__(self, data: pd.DataFrame, dag: nx.DiGraph, *, hidden=()):
        if not nx.is_directed_acyclic_graph(dag):
            raise ValueError("The graph must be a directed acyclic graph")
        if "Y_hat" not in data or "Y_hat" not in dag:
            raise ValueError("The data and the DAG must both contain Y_hat")
        self.hidden = frozenset(hidden)
        if not self.hidden <= set(dag) - {"Y_hat"}:
            raise ValueError("Hidden variables must be DAG nodes other than Y_hat")
        self.data = data
        self.dag = dag.copy()

    def adjustment_set(self, treatment: str = "A") -> tuple[list[str], bool]:
        """Return an adjustment set and whether it is valid on the original DAG."""
        # Simulated rows can include latent columns. They are still unavailable to AIPW.
        observed = (set(self.dag) & set(self.data.columns)) - self.hidden
        if treatment == "Y_hat" or treatment not in observed:
            raise ValueError("Treatment must be an observed DAG variable other than Y_hat")

        # Fall back to the observed-only graph without claiming causal validity.
        for dag, valid in ((self.dag, True), (self.dag.subgraph(observed), False)):
            sets = identify_backdoor(
                dag, [treatment], ["Y_hat"], observed,
                backdoor_adjustment=BackdoorAdjustment.BACKDOOR_MIN,
            )
            if sets:
                return sorted(sets[0].get_adjustment_variables()), valid
        return [], False
