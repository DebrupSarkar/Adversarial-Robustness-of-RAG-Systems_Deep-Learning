"""Per-question evidence scoring, with equal weight for each eligible question."""
from statistics import fmean


def recall(ranked, groups):
    found = set(ranked)
    # A paragraph can occur at multiple positions. Match it at most once.
    return fmean(sum(not found.isdisjoint(ids) for ids in group) / len(group)
                 for group in groups)


def summarize(recalls):
    return {"hits": sum(x > 0 for x in recalls),
            "hit_rate_at_k": fmean(x > 0 for x in recalls),
            "mean_recall_at_k": fmean(recalls)}


def paired(bm25, dense):
    pairs = list(zip(bm25, dense, strict=True))
    return {"both_hit": sum(a > 0 and b > 0 for a, b in pairs),
            "bm25_only": sum(a > 0 and b == 0 for a, b in pairs),
            "bge_only": sum(a == 0 and b > 0 for a, b in pairs),
            "both_miss": sum(a == 0 and b == 0 for a, b in pairs)}
