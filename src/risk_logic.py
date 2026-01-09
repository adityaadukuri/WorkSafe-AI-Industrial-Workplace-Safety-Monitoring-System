def compute_risk_score(
    unsafe_bend_count,
    fatigue_index,
    sudden_motion_events,
    window_count
):
    bend_ratio = unsafe_bend_count / max(window_count, 1)

    risk = (
        0.4 * bend_ratio +
        0.4 * min(fatigue_index / 2.0, 1.0) +
        0.2 * min(sudden_motion_events / 5, 1.0)
    )

    return min(int(risk * 100), 100)
