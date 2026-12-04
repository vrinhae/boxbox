def project_gap(gap_s, our_pace_s, their_pace_s, laps_ahead):
    """Gap to a car after `laps_ahead` laps if both keep their current lap times.

    gap_s > 0 means they are ahead of us; the result is the same convention.
    """
    return round(gap_s + (our_pace_s - their_pace_s) * laps_ahead, 2)
