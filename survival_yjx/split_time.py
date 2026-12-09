def discretize_survival_times(records, num_bins, eps=1e-6):
    uncensored_times = [row["time"] for row in records if row["event"] == 1]
    if len(uncensored_times) < num_bins:
        raise ValueError(
            f"Need at least {num_bins} uncensored patients to create survival quantiles; "
            f"found {len(uncensored_times)}."
        )

    _, bins = pd.qcut(
        pd.Series(uncensored_times, dtype="float64"),
        q=num_bins,
        retbins=True,
        labels=False,
    )
    all_times = pd.Series([row["time"] for row in records], dtype="float64")
    bins[0] = float(all_times.min()) - eps
    bins[-1] = float(all_times.max()) + eps
    discrete_labels = pd.cut(
        all_times,
        bins=bins,
        labels=False,
        right=False,
        include_lowest=True,
    )
    if discrete_labels.isna().any():
        raise ValueError("Some survival times could not be assigned to a discrete interval.")

    rows = []
    for row, label in zip(records, discrete_labels.tolist()):
        item = dict(row)
        item["time_bin"] = int(label)
        rows.append(item)
    return rows, [float(value) for value in bins]