"""Check whether a reference supports each claim you enter."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Literal

MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
MODEL_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"

Verdict = Literal["supported", "contradicted", "unsupported"]
VERDICT_BY_LABEL: dict[str, Verdict] = {
    "entailment": "supported",
    "contradiction": "contradicted",
    "neutral": "unsupported",
}


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict


@cache
def _load_nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        MODEL_ID,
        revision=MODEL_REVISION,
        device="cpu",
        model_kwargs={"use_safetensors": True},
    )


def check_grounding(reference: str, claims: str | Sequence[str]) -> list[ClaimResult]:
    """Compare one claim or a sequence of claims with the supplied reference."""
    reference = reference.strip()
    if not reference:
        raise ValueError("The reference text is empty.")

    if isinstance(claims, str):
        claims = [claims]
    if not claims or any(not claim.strip() for claim in claims):
        raise ValueError("Supply at least one claim and make each claim nonblank.")

    model = _load_nli()
    tokenizer = model.tokenizer
    token_limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    lengths = tokenizer(
        [reference] * len(claims),
        list(claims),
        return_length=True,
        truncation=False,
        verbose=False,
    )["length"]
    if any(length > token_limit for length in lengths):
        raise ValueError(
            f"A reference and claim pair exceeds the model's {token_limit}-token limit. "
            "Provide a shorter reference or claim."
        )

    pairs = [(reference, claim) for claim in claims]
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
    predictions = scores.argmax(axis=1).tolist()
    return [
        ClaimResult(claim, VERDICT_BY_LABEL[model.config.id2label[label_id].lower()])
        for claim, label_id in zip(claims, predictions, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="UTF-8 reference file")
    parser.add_argument(
        "--claim", action="append", required=True, help="Claim text. Repeat to check more claims."
    )
    args = parser.parse_args()

    try:
        reference_text = args.reference.read_text(encoding="utf-8-sig")
        results = check_grounding(reference_text, args.claim)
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
