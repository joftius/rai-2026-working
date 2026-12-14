"""Tables shared by the toy ECM coverage notebooks."""

import pandas as pd


def simulation_rows(run, targets, fit, pdp, references):
    """Collect one row per target, keeping causal and adjusted references distinct."""
    pointwise = fit["pointwise_intervals"]
    simultaneous = fit["simultaneous_intervals"]
    return pd.DataFrame({
        "Run": run,
        "Target": targets,
        "AIPW": fit["estimates"],
        "SE": fit["se"],
        "Matched PDP": pdp,
        "Valid adjustment": fit["has_valid_observed_adjustment_set"],
        "Pointwise lower": pointwise[:, 0],
        "Pointwise upper": pointwise[:, 1],
        "Simultaneous lower": simultaneous[:, 0],
        "Simultaneous upper": simultaneous[:, 1],
        **references,
    })


def coverage_table(simulations, references):
    """Summarize pointwise coverage by target and simultaneous coverage by run."""
    rates = {}
    for name in references:
        truth = simulations[name]
        pointwise = truth.between(simulations["Pointwise lower"], simulations["Pointwise upper"])
        simultaneous = truth.between(simulations["Simultaneous lower"], simulations["Simultaneous upper"])
        rates[name] = pointwise.groupby(simulations["Target"], sort=False).mean().to_dict()
        rates[name]["Joint"] = simultaneous.groupby(simulations["Run"]).all().mean()
    return pd.DataFrame.from_dict(rates, orient="index")
