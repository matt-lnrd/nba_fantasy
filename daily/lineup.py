"""Roster rules: position eligibility, legal rosters, and the best legal starting lineup."""

from data_pull import league_settings as L


def elig(row):
    """A player's positions as a set, e.g. {"PG", "SG"}."""
    return set(str(row.eligible).split("/")) if isinstance(row.eligible, str) and row.eligible else set()


def unfilled_required(elig_sets):
    """Max bipartite matching of required starter slots -> players; returns # of slots left empty."""
    match = {}

    def assign(p, seen):
        for s in L.REQUIRED_SLOTS:
            if s in seen or not (elig_sets[p] & L.SLOT_ELIGIBILITY[s]):
                continue
            seen.add(s)
            if s not in match or assign(match[s], seen):
                match[s] = p
                return True
        return False

    for p in range(len(elig_sets)):
        assign(p, set())
    return len(L.REQUIRED_SLOTS) - len(match)


def roster_ok(active_elig, ir_elig=()):
    """Roster size, center max (counted across the whole roster, to be safe) and positional coverage."""
    if len(active_elig) > L.ROSTER_SIZE:
        return False
    if sum("C" in e for e in list(active_elig) + list(ir_elig)) > L.CENTER_MAX:
        return False
    return unfilled_required(list(active_elig)) <= L.ROSTER_SIZE - len(active_elig)


def assign_lineup(elig_sets, current=None):
    """Add players in priority order, keeping each one if a valid slot assignment still exists.

    The players who can be matched to slots form a transversal matroid, so greedy by value gives the
    best lineup. Each player tries his current slot first (`current`: slot names), so the lineup
    doesn't get reshuffled for nothing. Returns {player_index: slot}.
    """
    match = {}  # slot index -> player index

    def fits(slot, e):
        return slot == "UTIL" or bool(e & L.SLOT_ELIGIBILITY[slot])

    def augment(p, seen):
        # Try his current slot, then open slots, then bumping someone (augmenting path)
        mine_first = current[p] if current else None
        for s in sorted(range(len(L.STARTING_SLOTS)), key=lambda s: (L.STARTING_SLOTS[s] != mine_first, s in match)):
            slot = L.STARTING_SLOTS[s]
            if s in seen or not fits(slot, elig_sets[p]):
                continue
            seen.add(s)
            if s not in match or augment(match[s], seen):
                match[s] = p
                return True
        return False

    for p in range(len(elig_sets)):
        augment(p, set())
    return {p: L.STARTING_SLOTS[s] for s, p in match.items()}
