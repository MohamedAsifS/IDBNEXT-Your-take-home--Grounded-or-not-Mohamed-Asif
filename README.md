# Grounded or not?

IDBNEXT- take-home by Mohamed Asif S

Given a reference text and an answer, this Python CLI returns a verdict for each claim in the answer. The example uses the [NovaCart return and refund policy](examples/novacart_policy.md). You can pass a different reference without editing the code.

## Run the example

Use Python 3.10 or later. From the repository root, create a virtual environment and install the dependencies.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python grounding.py --reference examples/novacart_policy.md --answer-file examples/answer.txt
```

The first check downloads the model from Hugging Face. Inference runs locally on CPU and reuses the cached model on later runs.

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

Pass `--answer "your answer"` to check inline text. From Python, call `check_grounding(reference_text, answer_text)` from `grounding`. It returns an ordered list of `ClaimResult` objects, each with `claim` and `verdict` fields.

## How it works

The checker uses natural language inference (NLI). It passes the complete reference as the premise and an individual claim as the hypothesis to a pinned revision of the [DeBERTa NLI model](https://huggingface.co/cross-encoder/nli-deberta-v3-small). The highest-scoring model label determines the verdict.

| NLI label | Verdict | Meaning |
| --- | --- | --- |
| Entailment | `supported` | The reference supports the claim. |
| Contradiction | `contradicted` | The reference conflicts with the claim. |
| Neutral | `unsupported` | The reference gives too little information to decide. |

Claim splitting uses sentences, list items and some clause boundaries. For compound sentences, dependent clauses, or pronouns that refer back to earlier claims, put each self-contained claim on its own line for clearer results. The model can misread subtle wording, quantities, and exceptions. Each reference–claim pair must fit the model's 512-token limit. The CLI reports an error when a pair is too long.

## Tests

```bash
python -m unittest discover -s tests -v
```

The example test runs the same NLI model as the CLI.
