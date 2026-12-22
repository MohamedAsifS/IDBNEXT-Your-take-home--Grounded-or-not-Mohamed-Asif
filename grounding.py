"""Return a MiniCheck support label for each policy rule and claim pair."""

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


@dataclass(frozen=True)
class RuleResult:
    rule: int
    text: str
    label: str
    score: float


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    rule_results: list[RuleResult]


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


def _check_claim(model, rules: list[str], claim: str, trace: TextIO | None) -> ClaimResult:
    import torch

    tokenizer = model.tokenizer
    results = []
    for start in range(0, len(rules), 8):
        batch = rules[start : start + 8]
        # MiniCheck joins the document and claim with a single EOS token.
        pairs = [tokenizer.eos_token.join((rule, claim)) for rule in batch]
        inputs = tokenizer(
            pairs, padding=True, truncation=False,
            return_tensors="pt", verbose=False,
        )
        for offset, length in enumerate(inputs["attention_mask"].sum(dim=1).tolist()):
            number = start + offset + 1
            if length > TOKEN_LIMIT:
                _log(trace, "token_limit_exceeded", rule=number, claim=claim,
                     token_count=length, limit=TOKEN_LIMIT)
                raise ValueError(
                    f"Rule {number} and claim use {length} tokens. The model limit is {TOKEN_LIMIT}."
                )
            if trace is not None:
                ids = inputs["input_ids"][offset].tolist()
                _log(
                    trace, "tokenized", rule=number, premise=batch[offset], hypothesis=claim,
                    token_count=length, tokens=tokenizer.convert_ids_to_tokens(ids), token_ids=ids,
                    attention_mask=inputs["attention_mask"][offset].tolist(),
                )

        with torch.inference_mode():
            scores = model(inputs)["scores"]
        for offset, row in enumerate(scores):
            number = start + offset + 1
            label_id = row.argmax().item()
            label = LABELS[label_id]
            probabilities = row.softmax(dim=0).tolist()
            results.append(RuleResult(number, batch[offset], label, probabilities[label_id]))
            if trace is not None:
                _log(trace, "scored", rule=number, claim=claim, label=label,
                     logits=dict(zip(LABELS, row.tolist(), strict=True)),
                     probabilities=dict(zip(LABELS, probabilities, strict=True)))

    return ClaimResult(claim, results)


def check_grounding(
    reference: str, claims: str | Sequence[str], *, trace: TextIO | None = None
) -> list[ClaimResult]:
    """Return one MiniCheck result per rule–claim pair in reference order."""
    rules = [
        line.removeprefix("- ")
        for raw_line in reference.splitlines()
        if (line := raw_line.strip()) and line != "-" and not line.startswith("#")
    ]
    if not rules:
        raise ValueError("The reference text is empty or contains no rules.")
    if isinstance(claims, str):
        claims = [claims]
    if not claims or any(not claim.strip() for claim in claims):
        raise ValueError("Supply at least one claim and make each claim nonblank.")

    model = _load_nli()
    model.eval()
    _log(trace, "model", model=MODEL_ID, revision=MODEL_REVISION, labels=dict(enumerate(LABELS)))
    return [_check_claim(model, rules, claim, trace) for claim in claims]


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
