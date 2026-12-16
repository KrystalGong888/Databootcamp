"""Rank each quarter separately so that it gets its own review budget."""

def rank_districts(rows, scores, method):
    ranked = rows.copy()
    ranked["method"] = method
    ranked["score"] = scores
    ranked = ranked.sort_values(
        ["fiscal_year", "fiscal_quarter", "score", "district"],
        ascending=[True, True, False, True]
    )
    ranked["rank"] = ranked.groupby(["fiscal_year", "fiscal_quarter"]).cumcount() + 1
    return ranked


def review_results(ranked, k=10):
    selected = ranked[ranked["rank"] <= k]
    hits = selected["below"].sum()
    cases = ranked["below"].sum()
    precision = hits / len(selected)
    return {
        "reviews": len(selected),
        "hits": hits,
        "new_hits": selected["new_drop"].sum(),
        "precision": precision,
        "gain": hits / cases if cases else None,
        "lift": precision / ranked["below"].mean() if cases else None,
    }
