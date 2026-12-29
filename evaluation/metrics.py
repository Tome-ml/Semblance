from statistics import fmean, median


def contrast(deltas, primary=False):
    import numpy as np

    if not deltas:
        return {"status": "UNTESTED", "people": 0}
    x = np.array(deltas, float)
    result = dict(
        people=len(x),
        mean=float(x.mean()),
        median=float(np.median(x)),
        worst=float(x.min()),
        improved=int(sum(x > 0)),
        worse=int(sum(x < 0)),
        tied=int(sum(x == 0)),
    )
    if len(x) >= 10:
        tail = 0.025 / (3 if primary else 1)
        means = np.random.default_rng(41703).choice(x, (10000, len(x))).mean(axis=1)
        result.update(level=1 - 2 * tail, interval=np.quantile(means, [tail, 1 - tail]).tolist())
    return result


def distribution(values):
    return (
        dict(min=min(values), median=median(values), max=max(values), mean=fmean(values))
        if values
        else None
    )


def replay_weights(fitted, reference, *, tolerance=1e-12):
    """Use a published fit only after reproducing it from the training data."""
    if reference is None:
        return fitted
    if isinstance(fitted, dict):
        if not isinstance(reference, dict) or list(fitted) != list(reference):
            raise ValueError("Different fitted features or order")
        for key, value in fitted.items():
            if reference[key] is None:
                raise ValueError("Missing archived weight")
            replay_weights(value, reference[key], tolerance=tolerance)
    else:
        import numpy as np

        if (
            np.shape(fitted) != np.shape(reference)
            or np.asarray(reference).dtype.kind not in "iuf"
            or not np.allclose(fitted, reference, rtol=0, atol=tolerance)
        ):
            raise ValueError("Development refit differs from archived weights")
    return reference


def spread(values):
    return dict(min=min(values), median=median(values), max=max(values))
