"""ECM entry point shared by the discrete and continuous examples."""

from .continuous_aipw_ecm import fit_aipw
from .ecm import ECM


def cross_fitted_aipw(
    ecm: ECM, k=5, threshold=0.1, *, a_levels=None, treatment="A",
    bins=None, density_bins=None, seed=None, **options,
):
    """Keep the discrete calling convention and use the same fit for continuous bins."""
    return fit_aipw(
        ecm, treatment=treatment, a_levels=a_levels, bins=bins, density_bins=density_bins,
        k=k, threshold=threshold, seed=seed, **options,
    )
