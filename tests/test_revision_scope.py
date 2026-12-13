import unittest
from unittest.mock import Mock

from policy_desk.chunking import MAX_TOKENS, chunk_page, chunk_tokenizer
from policy_desk.engine import Desk, Passage, extract


class TokenChunkingTests(unittest.TestCase):
    def test_short_sections_keep_text_and_stable_labels(self):
        text = "The   plan stays unchanged.\fShipping remains available."
        self.assertEqual(extract("sample.txt", text.encode()), [
            (1, "The plan stays unchanged."), (2, "Shipping remains available."),
        ])

    def test_chunks_use_real_token_limit_with_overlap_and_full_coverage(self):
        text = " ".join(f"Policy clause {i} describes international reimbursement." for i in range(160))
        chunks = chunk_page(text)
        tok = chunk_tokenizer()
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(200 <= len(tok.encode(s, add_special_tokens=False).ids) <= MAX_TOKENS for s in chunks[:-1]))
        self.assertLessEqual(len(tok.encode(chunks[-1], add_special_tokens=False).ids), MAX_TOKENS)
        self.assertTrue(all(c in text for c in chunks))
        spans = [(text.index(c), text.index(c) + len(c)) for c in chunks]
        self.assertEqual((spans[0][0], spans[-1][1]), (0, len(text)))
        self.assertTrue(all(a[0] < b[0] < a[1] < b[1] for a, b in zip(spans, spans[1:])))

    def test_top_three_go_to_draft_not_automatically_to_approved_evidence(self):
        first = Passage("1", "refund.txt", 1, 1, "A refund charge will be returned within fourteen days.")
        second = Passage("2", "refund.txt", 2, 1, "A receipt is required for every refund charge.")
        third = Passage("3", "shipping.txt", 1, 1, "Special express shipping has no refund charge limits.")
        desk = Desk(Mock(), "ml")
        desk.rank = Mock(return_value=[(first, .9), (second, .84), (third, .2)])
        desk.generate = Mock(return_value=third.text)
        result = desk.query("What about the refund charge?")
        self.assertFalse(result["abstained"])
        desk.generate.assert_called_once_with("What about the refund charge?", [first, second, third])
        self.assertNotIn(third.text, result["answer"])
        self.assertEqual(result["synthesis"], "extractive-after-flan")

    def test_unsupported_question_does_not_call_generation(self):
        desk = Desk(Mock(), "ml")
        desk.rank = Mock(return_value=[(Passage("sample", "support.txt", 1, 1, "Report damaged parcels promptly."), .95)])
        desk.generate = Mock()
        self.assertTrue(desk.query("Do you offer a student discount?")["abstained"])
        desk.generate.assert_not_called()
