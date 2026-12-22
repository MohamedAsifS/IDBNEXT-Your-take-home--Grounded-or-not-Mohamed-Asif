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
VERDICTS: dict[str, Verdict] = {
    "entailment": "supported",
    "contradiction": "contradicted",
    "neutral": "unsupported",
}


@dataclass(frozen=True)
class RuleResult:
    rule: int
    text: str
    verdict: Verdict


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict
    evidence: list[str]
    reason: str
    rule_results: list[RuleResult]


@cache
def _load_nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        MODEL_ID,
        revision=MODEL_REVISION,
        device="cpu",
        model_kwargs={"use_safetensors": True},
    )


def _log(trace: TextIO | None, event: str, **details) -> None:
    if trace is not None:
        print(json.dumps({"event": event, **details}), file=trace, flush=True)


def _resolve(results: Sequence[RuleResult]) -> tuple[Verdict, str]:
    decisive = {result.verdict for result in results} - {"unsupported"}
    if len(decisive) == 2:
        return "unsupported", "conflicting_rule_results"
    if "supported" in decisive:
        return "supported", "supporting_rules"
    if "contradicted" in decisive:
        return "contradicted", "contradicting_rules"
    return "unsupported", "all_rules_neutral"


def _check_claim(model, rules: list[str], claim: str, trace: TextIO | None) -> ClaimResult:
    import torch

    tokenizer = model.tokenizer
    token_limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    results = []
    for start in range(0, len(rules), 8):
        batch = rules[start : start + 8]
        inputs = tokenizer(
            batch, [claim] * len(batch), padding=True, truncation=False,
            return_tensors="pt", verbose=False,
        )
        for offset, length in enumerate(inputs["attention_mask"].sum(dim=1).tolist()):
            number = start + offset + 1
            if length > token_limit:
                _log(trace, "token_limit_exceeded", rule=number, claim=claim,
                     token_count=length, limit=token_limit)
                raise ValueError(
                    f"Rule {number} and claim use {length} tokens. The model limit is {token_limit}."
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
            label = labels[row.argmax().item()]
            results.append(RuleResult(number, batch[offset], VERDICTS[label]))
            if trace is not None:
                _log(trace, "scored", rule=number, claim=claim, label=label,
                     logits=dict(zip(labels, row.tolist(), strict=True)),
                     probabilities=dict(zip(labels, row.softmax(dim=0).tolist(), strict=True)))

    verdict, reason = _resolve(results)
    decisive = [result for result in results if result.verdict != "unsupported"]
    _log(trace, "verdict", claim=claim, verdict=verdict, reason=reason,
         evidence_rules=[result.rule for result in decisive])
    return ClaimResult(claim, verdict, [result.text for result in decisive], reason, results)


def check_grounding(
    reference: str, claims: str | Sequence[str], *, trace: TextIO | None = None
) -> list[ClaimResult]:
    """Score every reference rule against each claim and resolve the results."""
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
    _log(trace, "model", model=MODEL_ID, revision=MODEL_REVISION, labels=model.config.id2label)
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
