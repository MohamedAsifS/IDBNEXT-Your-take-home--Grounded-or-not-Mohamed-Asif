# Grounded or not?

IDBNEXT- take-home by Mohamed Asif S

This Python CLI checks claims you enter against a reference file. The demo uses the [NovaCart return and refund policy](examples/novacart_policy.md). Pass a different file with `--reference` to check claims against another source.

## Run the example

Use Python 3.10 or later. From the repository root, create a virtual environment and install the dependencies.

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
    "verdict": "supported"
  },
  {
    "claim": "Digital products are eligible for refunds.",
    "verdict": "contradicted"
  },
  {
    "claim": "NovaCart pays for return shipping.",
    "verdict": "unsupported"
  }
]
```

From Python, call `check_grounding(reference_text, claims)` from `grounding`. Pass a single claim string or a list of claim strings. The function returns an ordered list of `ClaimResult` objects with `claim` and `verdict` fields.

## How it works

The checker uses natural language inference (NLI). Sentence Transformers `CrossEncoder` scores the reference as the premise and the claim as the hypothesis in a single pass. It uses a pinned revision of [DeBERTa V3 XSmall fine-tuned for NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall#usage). The highest-scoring label determines the verdict.

| NLI label | Verdict | Meaning |
| --- | --- | --- |
| Entailment | `supported` | The reference supports the claim. |
| Contradiction | `contradicted` | The reference conflicts with the claim. |
| Neutral | `unsupported` | The reference gives too little information to decide. |

Each `--claim` value is checked as a whole. Enter each fact as its own claim if you want separate verdicts for facts from a compound sentence. The model can misread subtle wording, quantities, and exceptions. Each reference–claim pair must fit the model's 512-token limit. The CLI reports an error when a pair is too long.

## Tests

```bash
python -m unittest discover -s tests -v
```

The example test runs the same NLI model as the CLI.
