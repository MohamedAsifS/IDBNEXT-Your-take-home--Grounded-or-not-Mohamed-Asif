"""Check whether a reference supports each claim you enter."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Literal, TextIO

MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
MODEL_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"

Verdict = Literal["supported", "contradicted", "unsupported"]
RELEVANCE_FRACTION = 0.90
BATCH_SIZE = 8


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict
    evidence: list[str]


@cache
def _load_nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        MODEL_ID,
        revision=MODEL_REVISION,
        device="cpu",
        model_kwargs={"use_safetensors": True},
    )


def _relevance(clauses: list[str], claims: Sequence[str]) -> list[list[float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b")
    if not any(map(vectorizer.build_analyzer(), clauses)):
        return [[0.0] * len(clauses) for _ in claims]
    clause_vectors = vectorizer.fit_transform(clauses)
    claim_vectors = vectorizer.transform(claims)
    return (claim_vectors @ clause_vectors.T).toarray().tolist()


def _log(trace: TextIO | None, event: str, **details) -> None:
    if trace is not None:
        print(json.dumps({"event": event, **details}), file=trace, flush=True)


def _check_claim(
    model, clauses: list[str], claim: str, relevance: list[float], trace: TextIO | None
) -> ClaimResult:
    import torch

    tokenizer = model.tokenizer
    token_limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    cutoff = max(relevance) * RELEVANCE_FRACTION
    eligible = [score > 0 and score >= cutoff for score in relevance]
    order = sorted(range(len(clauses)), key=relevance.__getitem__, reverse=True)
    _log(
        trace,
        "relevance",
        claim=claim,
        ranking=[{"clause": i + 1, "score": relevance[i], "eligible": eligible[i]} for i in order],
    )

    support = []
    conflicts = []
    for start in range(0, len(clauses), BATCH_SIZE):
        batch = clauses[start : start + BATCH_SIZE]
        inputs = tokenizer(
            batch, [claim] * len(batch), padding=True, truncation=False,
            return_tensors="pt", verbose=False,
        )
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        for offset, length in enumerate(lengths):
            number = start + offset + 1
            if length > token_limit:
                _log(trace, "token_limit_exceeded", clause=number, claim=claim,
                     token_count=length, limit=token_limit)
                raise ValueError(
                    f"Clause {number} and claim use {length} tokens. The model limit is {token_limit}."
                )
            if trace is not None:
                ids = inputs["input_ids"][offset].tolist()
                _log(trace, "tokenized", clause=number, premise=batch[offset], hypothesis=claim,
                     token_count=length, tokens=tokenizer.convert_ids_to_tokens(ids), token_ids=ids,
                     attention_mask=inputs["attention_mask"][offset].tolist())

        with torch.inference_mode():
            logits = model(inputs)["scores"]
            probabilities = logits.softmax(dim=1)
        for offset, label_id in enumerate(logits.argmax(dim=1).tolist()):
            index = start + offset
            label = labels[label_id]
            if eligible[index] and label == "entailment":
                support.append(index)
            if eligible[index] and label == "contradiction":
                conflicts.append(index)
            if trace is not None:
                _log(trace, "scored", clause=index + 1, label=label,
                     logits=dict(zip(labels, logits[offset].tolist(), strict=True)),
                     probabilities=dict(zip(labels, probabilities[offset].tolist(), strict=True)),
                     eligible=eligible[index])

    verdict: Verdict = "unsupported"
    reason = "no_decisive_relevant_evidence"
    if support and conflicts:
        reason = "conflicting_evidence"
    elif support:
        verdict, reason = "supported", "relevant_entailment"
    elif conflicts:
        verdict, reason = "contradicted", "relevant_contradiction"
    evidence = sorted(support + conflicts)
    _log(trace, "verdict", claim=claim, verdict=verdict, reason=reason,
         supporting_clauses=[i + 1 for i in support], contradicting_clauses=[i + 1 for i in conflicts])
    return ClaimResult(claim, verdict, [clauses[i] for i in evidence])


def check_grounding(
    reference: str, claims: str | Sequence[str], *, trace: TextIO | None = None
) -> list[ClaimResult]:
    """Check each claim against the individual clauses in the reference."""
    clauses = [
        line.removeprefix("- ")
        for raw_line in reference.splitlines()
        if (line := raw_line.strip()) and line != "-" and not line.startswith("#")
    ]
    if not clauses:
        raise ValueError("The reference text is empty or has no policy clauses.")
    if isinstance(claims, str):
        claims = [claims]
    if not claims or any(not claim.strip() for claim in claims):
        raise ValueError("Supply at least one claim and make each claim nonblank.")

    model = _load_nli()
    model.eval()
    _log(trace, "model", model=MODEL_ID, revision=MODEL_REVISION, labels=model.config.id2label)
    return [
        _check_claim(model, clauses, claim, scores, trace)
        for claim, scores in zip(claims, _relevance(clauses, claims), strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="UTF-8 reference file")
    parser.add_argument(
        "--claim", action="append", required=True, help="Claim text. Repeat to check more claims."
    )
    parser.add_argument("--trace", action="store_true", help="Write inference details to stderr")
    args = parser.parse_args()

    try:
        reference_text = args.reference.read_text(encoding="utf-8-sig")
        results = check_grounding(reference_text, args.claim, trace=sys.stderr if args.trace else None)
    except ImportError as exc:
        parser.exit(
            1,
            f"Could not import a dependency. Run 'pip install -r requirements.txt'.\n{exc}\n",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Grounding check failed. {exc}\n")

    print(json.dumps([asdict(result) for result in results], indent=2))


if __name__ == "__main__":
    main()
