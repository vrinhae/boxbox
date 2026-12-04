def undercut_gain(new_tyre_pace_s, their_pace_s, laps_before_they_stop):
    """Net seconds we gain on a rival by stopping `laps_before_they_stop` laps before them.

    While they stay out on old tyres we lap on new ones; their stop later costs them the same
    pit loss ours did, so it cancels. Positive = the undercut works.
    """
    return round((their_pace_s - new_tyre_pace_s) * laps_before_they_stop, 2)
