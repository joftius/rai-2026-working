if __package__:
    from .continuous_aipw import fit_aipw
    from .samplers import sample_case1, size
else:
    from continuous_aipw import fit_aipw
    from samplers import sample_case1, size


def cross_fitted_aipw(
    size=size, k=5, threshold=0.1, sampler=sample_case1, *,
    a_levels=None, bins=None, density_bins=None, seed=None,
):
    """Run the same AIPW workflow on a sampler with discrete levels or continuous bins."""
    w, a, _, y_star, *_ = sampler(size)
    return fit_aipw(
        w, a, y_star, k=k, threshold=threshold, seed=seed,
        a_levels=a_levels, bins=bins, density_bins=density_bins,
    )
