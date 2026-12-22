# Grounded or not?

IDBNEXT- take-home by Mohamed Asif S

This Python CLI checks claims you enter against a reference file. The demo uses the [NovaCart return and refund policy](examples/novacart_policy.md). Pass a different file with `--reference` to check claims against another source.

## Run the example

Use Python 3.12. From the repository root, create a virtual environment and install the dependencies.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
```

Type one claim with `--claim`. Repeat the flag to check several claims in the same run.

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --claim "Digital products are eligible for refunds." --claim "NovaCart pays for return shipping."
```

The first check downloads the model from Hugging Face. Inference runs locally on CPU and uses the cached model on later runs.

```json
[
  {
    "claim": "Customers can return products within 30 days of delivery.",
    "verdict": "supported",
    "evidence": ["Customers can return products within 30 days of delivery."]
  },
  {
    "claim": "Digital products are eligible for refunds.",
    "verdict": "contradicted",
    "evidence": ["Digital products are non-refundable."]
  },
  {
    "claim": "NovaCart pays for return shipping.",
    "verdict": "unsupported",
    "evidence": []
  }
]
```

From Python, call `check_grounding(reference_text, claims)` from `grounding`. Pass a single claim string or a list of claim strings. The function returns an ordered list of `ClaimResult` objects with `claim`, `verdict`, and `evidence` fields.

## How it works

Put one policy clause on each line of the reference file. The checker skips Markdown headings and blank lines. Sentence Transformers `CrossEncoder` scores each clause as the premise and the entire claim as the hypothesis. It uses a pinned revision of [DeBERTa V3 XSmall fine-tuned for NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall#usage).

Clause eligibility uses TF-IDF cosine similarity, which gives more weight to terms that distinguish one clause from others. A clause must share a term with the claim and score at least 90% as high as the closest clause. The highest-scoring NLI label on each eligible clause supplies the evidence. If eligible clauses both support and contradict the claim, the checker returns `unsupported` and lists both. Wording-based retrieval can miss paraphrases with little shared vocabulary. Enter compound facts as separate claims when you want separate verdicts.

| NLI label | Verdict | Meaning |
| --- | --- | --- |
| Entailment | `supported` | The reference supports the claim. |
| Contradiction | `contradicted` | The reference conflicts with the claim. |
| Neutral | `unsupported` | The reference gives too little information to decide. |

Each clause–claim pair must fit the model's 512-token limit. The CLI reports which pair is too long before sending it to the model.

## Trace the demo

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --trace 2> trace.log
```

The terminal prints verdict JSON. In `trace.log`, the checker writes JSON lines for model identity, clause relevance, actual input tokens and attention masks, raw logits and probabilities, and the verdict with its evidence clause numbers.

## Tests

```bash
python -m unittest discover -s tests -v
```

The example test runs the same NLI model as the CLI.
