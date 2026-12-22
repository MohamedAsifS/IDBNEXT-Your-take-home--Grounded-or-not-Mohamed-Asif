import io
import json
import unittest
from pathlib import Path

from grounding import RuleResult, _resolve, check_grounding

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GroundingTests(unittest.TestCase):
    def test_rejects_blank_inputs(self):
        with self.assertRaisesRegex(ValueError, "reference text is empty"):
            check_grounding("  ", "Returns are accepted.")
        for claims in ([], "  ", ["Returns are accepted.", "  "]):
            with self.subTest(claims=claims):
                with self.assertRaisesRegex(ValueError, "make each claim nonblank"):
                    check_grounding("Returns are accepted.", claims)

    def test_novacart_example(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        claims = ["Digital products are eligible for refunds.", "NovaCart pays for return shipping."]
        results = check_grounding(reference, claims)
        self.assertEqual([result.claim for result in results], claims)
        self.assertEqual([[rule.rule for rule in result.rule_results] for result in results],
                         [list(range(1, 6))] * len(claims))
        self.assertEqual(
            [result.verdict for result in results],
            ["contradicted", "unsupported"],
        )

    @unittest.expectedFailure  # XSmall also predicts contradictions on unrelated rules.
    def test_supports_return_window(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        results = check_grounding(reference, "Customers can return products within 30 days of delivery.")
        self.assertEqual([result.verdict for result in results], ["supported"])

    @unittest.expectedFailure  # XSmall also predicts entailment on unrelated rules.
    def test_contradicts_used_product_return(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        result, = check_grounding(reference, "Used products can be returned.")
        self.assertEqual(result.verdict, "contradicted")

    def test_rejects_oversized_rule(self):
        with self.assertRaisesRegex(ValueError, "Rule 1 and claim use.*512"):
            check_grounding("return " * 600, "Returns are accepted.")

    def test_traces_one_rule_pair(self):
        reference = "Products must be unused and in their original packaging."
        trace = io.StringIO()
        result, = check_grounding(
            reference, reference, trace=trace,
        )
        self.assertEqual(result.verdict, "supported")
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["model", "tokenized", "scored", "verdict"])
        self.assertEqual(events[1]["premise"], reference)

    def test_resolves_rule_verdicts(self):
        cases = [
            (["unsupported", "supported"], ("supported", "supporting_rules")),
            (["contradicted", "unsupported"], ("contradicted", "contradicting_rules")),
            (["unsupported"] * 5, ("unsupported", "all_rules_neutral")),
            (["supported", "contradicted", "unsupported"], ("unsupported", "conflicting_rule_results")),
        ]
        for verdicts, expected in cases:
            with self.subTest(verdicts=verdicts):
                rules = [RuleResult(i, f"Rule {i}", verdict) for i, verdict in enumerate(verdicts, 1)]
                self.assertEqual(_resolve(rules), expected)


if __name__ == "__main__":
    unittest.main()
