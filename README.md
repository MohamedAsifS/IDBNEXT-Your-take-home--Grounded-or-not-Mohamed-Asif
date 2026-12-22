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

| Claim | XSmall verdict after resolving the five rules |
| --- | --- |
| Customers can return products within 30 days of delivery. | `unsupported` (XSmall gives conflicting rule verdicts) |
| Digital products are eligible for refunds. | `contradicted` |
| NovaCart pays for return shipping. | `unsupported` |

From Python, call `check_grounding(reference_text, claims)` from `grounding`. Pass a single claim string or a list of claim strings. Each result includes the final `verdict`, the decision `reason`, and all `rule_results` in reference order. The `evidence` field lists rules the model labeled as support or contradiction.

## How it works

Put one policy rule per line. Blank lines and Markdown headings are skipped. Sentence Transformers `CrossEncoder` scores every rule as a premise with the same claim as the hypothesis. It uses a pinned revision of [DeBERTa V3 XSmall fine-tuned for NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall#usage).

| NLI label | Verdict | Meaning |
| --- | --- | --- |
| Entailment | `supported` | The reference supports the claim. |
| Contradiction | `contradicted` | The reference conflicts with the claim. |
| Neutral | `unsupported` | The reference gives too little information to decide. |

Neutral rules do not affect the final verdict. Support alone gives `supported`, and contradiction alone gives `contradicted`. If all rules are neutral, or if support and contradiction both appear, the result is `unsupported`. The `reason` distinguishes those cases.

Each rule–claim pair must fit the model's 512-token limit. The CLI reports an error before scoring an oversized pair.

## Trace the demo

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --trace 2> trace.log
```

The terminal prints verdict JSON. In `trace.log`, the checker writes JSON lines for model identity, each rule–claim pair, actual input tokens and attention mask, raw logits and probabilities, and how the rule verdicts were resolved.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use the same model as the CLI. Known XSmall errors on individual NovaCart rules are marked as expected failures so they can be retested when the model changes.
