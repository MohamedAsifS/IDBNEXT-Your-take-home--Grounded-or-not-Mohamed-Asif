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


if __name__ == "__main__":
    unittest.main()
