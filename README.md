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

Each result contains:

- `claim`: the original claim text
- `label`: MiniCheck's binary label (`supported` or `unsupported`), using its default `0.5` midpoint (`P(supported) > 0.5`)
- `score`: the model's probability for the winning `label`, from 0 to 1
- `p_supported`: the model's probability for the `supported` class specifically, from 0 to 1
- `band`: a confidence bucket based on `p_supported`

| `p_supported` | `band` | Meaning |
| --- | --- | --- |
| `< 0.3` | `unsupported` | Strong signal that the claim conflicts with or is missing from the policy |
| `0.3 – 0.7` | `uncertain` | Mixed / grey area; escalate to a 3-class NLI model, LLM judge, or human review |
| `≥ 0.7` | `supported` | Strong signal that the claim is grounded in the policy |

Because MiniCheck is a **binary** classifier, `unsupported` combines both **contradictions** and **unstated details** — it cannot separate `contradictory` from missing information on its own. MiniCheck outputs are also uncalibrated probabilities, and the `0.3` / `0.7` cutoffs are common starting heuristics rather than universal standards; tune them on labeled examples for your domain.

## Example runs (`examples/novacart_policy.md`)

Commands run locally against the full policy with `--trace 2> trace.log`:

| Claim | `label` | `score` | `p_supported` | `band` |
| --- | --- | --- | --- | --- |
| `Customers can return products within 30 days of delivery.` | `supported` | `0.9837` | `0.9837` | `supported` |
| `Digital products are eligible for refunds` | `unsupported` | `0.9533` | `0.0467` | `unsupported` |
| `NovaCart pays for return shipping.` | `unsupported` | `0.5488` | `0.4512` | `uncertain` |
| ` Products must be unused or used and in their original packaging` | `unsupported` | `0.5640` | `0.4360` | `uncertain` |
| `Used products can be returned` | `supported` | `0.9882` | `0.9882` | `supported` |

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --trace 2> trace.log
python grounding.py --reference examples/novacart_policy.md --claim "Digital products are eligible for refunds" --trace 2> trace.log
python grounding.py --reference examples/novacart_policy.md --claim "NovaCart pays for return shipping." --trace 2> trace.log
python grounding.py --reference examples/novacart_policy.md --claim " Products must be unused or used and in their original packaging" --trace 2> trace.log
python grounding.py --reference examples/novacart_policy.md --claim "Used products can be returned" --trace 2> trace.log
```

## Known limitation on the full policy

When given the entire `examples/novacart_policy.md` at once, MiniCheck-RoBERTa-Large gets the three claims in `examples/answer.txt` right, but gives a false positive on `"Used products can be returned"` (`supported`, `0.9882`).

## How it works

The pinned [MiniCheck RoBERTa-Large checkpoint](https://huggingface.co/lytang/MiniCheck-RoBERTa-Large) scores the whole reference file paired with each claim using MiniCheck's document–claim input format.

Each reference–claim pair must fit the model's 512-token limit.

## Trace the demo

```powershell
python grounding.py --reference examples/novacart_policy.md --claim "Customers can return products within 30 days of delivery." --trace 2> trace.log
```

The terminal prints the results as JSON. In `trace.log`, the checker writes JSON lines for model identity, each reference–claim pair, actual input tokens and attention mask, raw logits, and probabilities.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use the same model as the CLI.
