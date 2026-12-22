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
        claims = (EXAMPLES / "answer.txt").read_text(encoding="utf-8").splitlines()
        results = check_grounding(reference, claims)
        self.assertEqual([result.claim for result in results], claims)
        self.assertEqual(
            [result.verdict for result in results],
            ["supported", "contradicted", "unsupported"],
        )

    def test_supports_paraphrased_return_window(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        results = check_grounding(reference, "You have 30 days to send back a product after delivery.")
        self.assertEqual([result.verdict for result in results], ["supported"])

    def test_rejects_oversized_clause(self):
        with self.assertRaisesRegex(ValueError, "Clause 1 and claim use.*512"):
            check_grounding("return " * 600, "Returns are accepted.")

    def test_conflicting_clauses_are_reported(self):
        result, = check_grounding(
            "Digital products are refundable.\nDigital products are not refundable.",
            "Digital products are refundable.",
        )
        self.assertEqual(result.verdict, "unsupported")
        self.assertEqual(len(result.evidence), 2)


if __name__ == "__main__":
    unittest.main()
