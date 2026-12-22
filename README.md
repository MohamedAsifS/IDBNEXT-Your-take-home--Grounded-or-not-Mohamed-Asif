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

Each result contains the original claim and its `rule_results`. Each rule result includes the rule number, rule text, the model's NLI label (`entailment`, `contradiction`, or `neutral`), and its `score`. The score is the model's probability for that label, from 0 to 1.

## How it works

Put one policy rule per line. The checker skips blank lines and Markdown headings. Sentence Transformers `CrossEncoder` pairs each rule with the claim in order. The five NovaCart rules produce five labels from [ALBERT XLarge fine-tuned on VitaminC and MNLI](https://huggingface.co/tals/albert-xlarge-vitaminc-mnli). The CLI displays the model's `SUPPORTS`, `REFUTES`, and `NOT ENOUGH INFO` labels as `entailment`, `contradiction`, and `neutral`, respectively.

The checkpoint accompanies [Schuster, Fisch, and Barzilay (2021), *Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence*](https://aclanthology.org/2021.naacl-main.52/).

Each rule–claim pair must fit the model's 512-token limit.

## Trace the demo

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --trace 2> trace.log
```

The terminal prints the per-rule results as JSON. In `trace.log`, the checker writes JSON lines for model identity, each rule–claim pair, actual input tokens and attention mask, raw logits, and probabilities.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use the same model as the CLI.
