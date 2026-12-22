import unittest
from pathlib import Path

from grounding import check_grounding, split_claims

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GroundingTests(unittest.TestCase):
    def test_splits_sentences_and_independent_clauses(self):
        answer = (
            "- Products must be unused and in their original packaging. "
            "Refunds are issued to the original payment method, but digital products are refundable."
        )
        self.assertEqual(
            split_claims(answer),
            [
                "Products must be unused and in their original packaging.",
                "Refunds are issued to the original payment method",
                "digital products are refundable.",
            ],
        )

    def test_keeps_decimal_together(self):
        self.assertEqual(
            split_claims("1. The fee is $5.50. It applies to all orders."),
            ["The fee is $5.50.", "It applies to all orders."],
        )

    def test_rejects_blank_inputs(self):
        with self.assertRaisesRegex(ValueError, "reference text is empty"):
            check_grounding("  ", "Returns are accepted.")
        with self.assertRaisesRegex(ValueError, "answer contains no claims"):
            check_grounding("Returns are accepted.", "  ")

    def test_novacart_example(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        answer = (EXAMPLES / "answer.txt").read_text(encoding="utf-8")
        results = check_grounding(reference, answer)
        self.assertEqual([result.claim for result in results], answer.splitlines())
        self.assertEqual(
            [result.verdict for result in results],
            ["supported", "contradicted", "unsupported"],
        )


if __name__ == "__main__":
    unittest.main()
