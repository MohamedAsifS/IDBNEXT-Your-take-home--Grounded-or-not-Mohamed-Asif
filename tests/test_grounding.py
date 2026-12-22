import io
import json
import unittest
from pathlib import Path

from grounding import check_grounding

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GroundingTests(unittest.TestCase):
    def test_rejects_blank_inputs(self):
        with self.assertRaisesRegex(ValueError, "reference text is empty"):
            check_grounding("  ", "Returns are accepted.")
        for claims in ([], "  ", ["Returns are accepted.", "  "]):
            with self.subTest(claims=claims):
                with self.assertRaisesRegex(ValueError, "make each claim nonblank"):
                    check_grounding("Returns are accepted.", claims)

    def test_returns_all_five_rule_labels(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        claim = "Used products can be returned."
        result, = check_grounding(reference, claim)
        self.assertEqual(result.claim, claim)
        self.assertEqual([rule.rule for rule in result.rule_results], [1, 2, 3, 4, 5])
        self.assertEqual(result.rule_results[1].label, "contradiction")

    def test_rejects_oversized_rule(self):
        with self.assertRaisesRegex(ValueError, "Rule 1 and claim use.*512"):
            check_grounding("return " * 600, "Returns are accepted.")

    def test_traces_one_rule_pair(self):
        reference = "Products must be unused and in their original packaging."
        trace = io.StringIO()
        result, = check_grounding(
            reference, reference, trace=trace,
        )
        self.assertEqual(result.rule_results[0].label, "entailment")
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["model", "tokenized", "scored"])
        self.assertEqual(events[1]["premise"], reference)
        rule, = result.rule_results
        self.assertEqual(rule.score, events[2]["probabilities"][rule.label])


if __name__ == "__main__":
    unittest.main()
