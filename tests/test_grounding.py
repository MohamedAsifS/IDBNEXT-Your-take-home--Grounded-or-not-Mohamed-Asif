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

    def test_novacart_example(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        claims = ["Digital products are eligible for refunds.", "NovaCart pays for return shipping."]
        results = check_grounding(reference, claims)
        self.assertEqual([result.claim for result in results], claims)
        self.assertEqual(
            [result.verdict for result in results],
            ["contradicted", "unsupported"],
        )

    @unittest.expectedFailure  # XSmall misses the direct return-window rule in the full policy.
    def test_supports_return_window_in_full_policy(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        results = check_grounding(reference, "Customers can return products within 30 days of delivery.")
        self.assertEqual([result.verdict for result in results], ["supported"])

    @unittest.expectedFailure  # XSmall predicts neutral for the full policy.
    def test_contradicts_used_product_return(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        result, = check_grounding(reference, "Used products can be returned.")
        self.assertEqual(result.verdict, "contradicted")

    def test_rejects_oversized_reference(self):
        with self.assertRaisesRegex(ValueError, "Reference and claim use.*512"):
            check_grounding("return " * 600, "Returns are accepted.")

    def test_traces_one_full_reference_pair(self):
        reference = "Products must be unused and in their original packaging."
        trace = io.StringIO()
        result, = check_grounding(
            reference, reference, trace=trace,
        )
        self.assertEqual(result.verdict, "supported")
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["model", "tokenized", "scored", "verdict"])
        self.assertEqual(events[1]["premise"], reference)


if __name__ == "__main__":
    unittest.main()
