"""Check whether a reference supports the claims in an answer."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Literal

MODEL_ID = "cross-encoder/nli-deberta-v3-small"
MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"

Verdict = Literal["supported", "contradicted", "unsupported"]
VERDICT_BY_LABEL: dict[str, Verdict] = {
    "entailment": "supported",
    "contradiction": "contradicted",
    "neutral": "unsupported",
}

LIST_MARKER = re.compile(r"^(?:[-+*•]|\d+[.)])\s+")
CLAIM_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+|\s*;\s*|"
    r"\s*,?\s+(?:and|but|yet)\s+"
    r"(?!(?:in|on|at|with|for|from|by|to|after|before|within)\b)"
    r"(?=(?:[\w'-]+\s+){1,6}(?:is|are|was|were|has|have|can|may|must|will|should)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict


def split_claims(answer: str) -> list[str]:
    """Split plain English prose and lists into candidate claims."""
    claims = []
    for line in answer.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        line = LIST_MARKER.sub("", line)
        claims.extend(part.strip() for part in CLAIM_BOUNDARY.split(line) if part.strip())
    return claims


@cache
def _load_nli():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_safetensors=True
    )
    model.eval()
    return tokenizer, model


def check_grounding(reference: str, answer: str) -> list[ClaimResult]:
    """Compare each answer claim with the reference using three-way NLI."""
    reference = reference.strip()
    if not reference:
        raise ValueError("The reference text is empty.")

    claims = split_claims(answer)
    if not claims:
        raise ValueError("The answer contains no claims.")

    import torch

    tokenizer, model = _load_nli()
    token_limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    results = []
    batch_size = 8

    for start in range(0, len(claims), batch_size):
        batch = claims[start : start + batch_size]
        inputs = tokenizer(
            [reference] * len(batch), batch, padding=True, return_tensors="pt", verbose=False
        )
        if inputs["input_ids"].shape[1] > token_limit:
            raise ValueError(
                f"The reference and claim together exceed the model's {token_limit}-token limit. "
                "Supply a shorter reference or split the answer into shorter claims."
            )

        with torch.inference_mode():
            predictions = model(**inputs).logits.argmax(dim=-1).tolist()

        for claim, label_id in zip(batch, predictions, strict=True):
            label = model.config.id2label[label_id].lower()
            results.append(ClaimResult(claim, VERDICT_BY_LABEL[label]))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="UTF-8 reference file")
    answer = parser.add_mutually_exclusive_group(required=True)
    answer.add_argument("--answer", help="Answer text to check")
    answer.add_argument("--answer-file", type=Path, help="UTF-8 file containing the answer")
    args = parser.parse_args()

    try:
        reference_text = args.reference.read_text(encoding="utf-8-sig")
        answer_text = (
            args.answer_file.read_text(encoding="utf-8-sig")
            if args.answer_file is not None
            else args.answer
        )
        results = check_grounding(reference_text, answer_text)
    except ImportError as exc:
        parser.exit(
            1,
            f"Could not import the NLI dependencies. Run 'pip install -r requirements.txt'.\n{exc}\n",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Grounding check failed. {exc}\n")

    print(json.dumps([asdict(result) for result in results], indent=2))


if __name__ == "__main__":
    main()
