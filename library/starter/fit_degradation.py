def fit_degradation(laps, driver, fuel_s_per_lap=0.04):
    """Tyre wear on `driver`'s current stint: {"wear_s_per_lap", "std_error", "laps_used"}.

    Uses clean laps (is_accurate) and adds back an assumed fuel burn-off gain so wear
    isn't hidden by the car getting lighter.
    """
    import numpy as np
    d = laps[(laps.driver == driver) & laps.is_accurate & laps.lap_time.notna()]
    if d.empty:
        return {"wear_s_per_lap": None, "std_error": None, "laps_used": 0}
    d = d[d.stint == d.stint.max()]
    if len(d) < 4:
        return {"wear_s_per_lap": None, "std_error": None, "laps_used": len(d)}
    t = d.lap_time + fuel_s_per_lap * (d.lap - d.lap.min())
    slope, icpt = np.polyfit(d.tyre_age, t, 1)
    resid = t - (slope * d.tyre_age + icpt)
    se = resid.std(ddof=2) / np.sqrt(((d.tyre_age - d.tyre_age.mean()) ** 2).sum())
    return {"wear_s_per_lap": round(float(slope), 3), "std_error": round(float(se), 3), "laps_used": len(d)}
