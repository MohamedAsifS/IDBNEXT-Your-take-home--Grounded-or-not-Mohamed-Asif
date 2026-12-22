"""Return a MiniCheck support label for each claim against the full policy."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import TextIO

MODEL_ID = "lytang/MiniCheck-RoBERTa-Large"
MODEL_REVISION = "74c8919647e61ed0f71bc177d94f10930f090068"
LABELS = ("unsupported", "supported")
TOKEN_LIMIT = 512
UNSUPPORTED_THRESHOLD = 0.3
SUPPORTED_THRESHOLD = 0.7


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    label: str
    score: float
    p_supported: float
    band: str


def _band(p_supported: float) -> str:
    if p_supported >= SUPPORTED_THRESHOLD:
        return "supported"
    if p_supported < UNSUPPORTED_THRESHOLD:
        return "unsupported"
    return "uncertain"


@cache
def _load_nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        MODEL_ID,
        revision=MODEL_REVISION,
        device="cpu",
        model_kwargs={"weights_only": True},
    )


def _log(trace: TextIO | None, event: str, **details) -> None:
    if trace is not None:
        print(json.dumps({"event": event, **details}), file=trace, flush=True)


def _check_claim(model, reference: str, claim: str, trace: TextIO | None) -> ClaimResult:
    import torch

    tokenizer = model.tokenizer
    # MiniCheck joins the document and claim with a single EOS token.
    pair = tokenizer.eos_token.join((reference, claim))
    inputs = tokenizer(
        pair, truncation=False, return_tensors="pt", verbose=False,
    )
    length = inputs["attention_mask"].sum().item()
    if length > TOKEN_LIMIT:
        _log(
            trace, "token_limit_exceeded", claim=claim,
            token_count=length, limit=TOKEN_LIMIT,
        )
        raise ValueError(
            f"Reference and claim use {length} tokens. The model limit is {TOKEN_LIMIT}."
        )
    if trace is not None:
        ids = inputs["input_ids"][0].tolist()
        _log(
            trace, "tokenized", premise=reference, hypothesis=claim,
            token_count=length, tokens=tokenizer.convert_ids_to_tokens(ids), token_ids=ids,
            attention_mask=inputs["attention_mask"][0].tolist(),
        )

    with torch.inference_mode():
        row = model(inputs)["scores"][0]
    label_id = row.argmax().item()
    label = LABELS[label_id]
    probabilities = row.softmax(dim=0).tolist()
    p_supported = probabilities[1]
    band = _band(p_supported)
    if trace is not None:
        _log(
            trace, "scored", claim=claim, label=label, band=band,
            logits=dict(zip(LABELS, row.tolist(), strict=True)),
            probabilities=dict(zip(LABELS, probabilities, strict=True)),
        )

    return ClaimResult(claim, label, probabilities[label_id], p_supported, band)


def check_grounding(
    reference: str, claims: str | Sequence[str], *, trace: TextIO | None = None
) -> list[ClaimResult]:
    """Return one MiniCheck result per claim against the full reference."""
    reference = reference.strip()
    if not reference:
        raise ValueError("The reference text is empty.")
    if isinstance(claims, str):
        claims = [claims]
    if not claims or any(not claim.strip() for claim in claims):
        raise ValueError("Supply at least one claim and make each claim nonblank.")

    model = _load_nli()
    model.eval()
    _log(trace, "model", model=MODEL_ID, revision=MODEL_REVISION, labels=dict(enumerate(LABELS)))
    return [_check_claim(model, reference, claim, trace) for claim in claims]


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
