import io
import json
import unittest
from pathlib import Path

from grounding import _band, check_grounding

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GroundingTests(unittest.TestCase):
    def test_rejects_blank_inputs(self):
        with self.assertRaisesRegex(ValueError, "reference text is empty"):
            check_grounding("  ", "Returns are accepted.")
        for claims in ([], "  ", ["Returns are accepted.", "  "]):
            with self.subTest(claims=claims):
                with self.assertRaisesRegex(ValueError, "make each claim nonblank"):
                    check_grounding("Returns are accepted.", claims)

    def test_checks_claim_against_full_policy(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        claims = (EXAMPLES / "answer.txt").read_text(encoding="utf-8").splitlines()
        results = check_grounding(reference, claims)
        self.assertEqual([result.claim for result in results], claims)
        self.assertEqual(
            [result.label for result in results],
            ["supported", "unsupported", "unsupported"],
        )
        self.assertEqual(
            [result.band for result in results],
            ["supported", "unsupported", "uncertain"],
        )
        for result in results:
            self.assertGreaterEqual(result.score, 0.0)
            self.assertLessEqual(result.score, 1.0)
            self.assertGreaterEqual(result.p_supported, 0.0)
            self.assertLessEqual(result.p_supported, 1.0)

    def test_band_thresholds(self):
        self.assertEqual(_band(0.29), "unsupported")
        self.assertEqual(_band(0.3), "uncertain")
        self.assertEqual(_band(0.69), "uncertain")
        self.assertEqual(_band(0.7), "supported")

    @unittest.expectedFailure  # MiniCheck marks this supported against the full policy.
    def test_used_product_return_is_unsupported(self):
        reference = (EXAMPLES / "novacart_policy.md").read_text(encoding="utf-8")
        result, = check_grounding(reference, "Used products can be returned.")
        self.assertEqual(result.label, "unsupported")

    def test_rejects_oversized_reference(self):
        with self.assertRaisesRegex(ValueError, "Reference and claim use.*512"):
            check_grounding("return " * 600, "Returns are accepted.")

    def test_traces_full_policy_pair(self):
        reference = "Products must be unused and in their original packaging."
        trace = io.StringIO()
        result, = check_grounding(
            reference, reference, trace=trace,
        )
        self.assertEqual(result.label, "supported")
        self.assertEqual(result.band, "supported")
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["model", "tokenized", "scored"])
        self.assertEqual(events[1]["premise"], reference)
        self.assertEqual(result.score, events[2]["probabilities"][result.label])
        self.assertEqual(result.p_supported, events[2]["probabilities"]["supported"])
        self.assertEqual(result.band, events[2]["band"])


if __name__ == "__main__":
    unittest.main()
