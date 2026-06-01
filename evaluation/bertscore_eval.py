"""BERTScore evaluation for semantic similarity between generated and reference answers."""
from bert_score import score as bert_score_fn


def compute_bertscore(candidates: list[str], references: list[str]) -> dict:
    """
    Compute BERTScore between candidate and reference answer lists.

    Returns dict with mean Precision, Recall, F1 (rescaled with baseline)
    and per-question f1_scores list.
    """
    P, R, F1 = bert_score_fn(
        candidates,
        references,
        lang="en",
        rescale_with_baseline=True,
        verbose=False,
    )
    return {
        "precision_mean": P.mean().item(),
        "recall_mean": R.mean().item(),
        "f1_mean": F1.mean().item(),
        "f1_scores": F1.tolist(),
    }


def compute_bertscore_single(candidate: str, reference: str) -> float:
    """Compute BERTScore F1 (rescaled) for a single candidate/reference pair."""
    result = compute_bertscore([candidate], [reference])
    return result["f1_mean"]
