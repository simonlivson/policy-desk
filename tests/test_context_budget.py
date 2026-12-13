"""Proof that three ranked source excerpts survive the real FLAN budget."""
import os
import unittest
from unittest.mock import patch

from policy_desk import cpu_models as m


class ContextBudgetTests(unittest.TestCase):
    def test_fair_quotas_redistribute_short_source(self):
        self.assertEqual(m._fair_quotas([3, 50, 50], 16), [3, 7, 6])

    def test_excerpt_prefers_complete_sentence_near_end(self):
        text = "one two. a three four."
        offsets = [(0, 3), (4, 7), (7, 8), (9, 10), (11, 16), (17, 21), (21, 22)]
        self.assertEqual(m._excerpt(text, offsets, 4), "one two.")
        self.assertEqual(m._excerpt(text, offsets, 7), text)

    @unittest.skipUnless(os.environ.get("POLICY_TEST_ML") == "1", "requires pinned local FLAN tokenizer")
    def test_real_budget_keeps_third_source(self):
        tok = m._flan_tokenizer()
        texts = [
            "First source identifies a tracking number. " + "The package contains glass. " * 200,
            "Second source requires a label. " + "Provide complete item details. " * 200,
            "Third source requires delivery photos. " + "Keep the packaging for review. " * 200,
        ]
        question = "What does the third source say?"
        prompt = m.pack_generation_prompt(question, texts)
        self.assertIn(question, prompt)
        self.assertLessEqual(len(tok.encode(prompt).ids), m.FLAN_INPUT_LIMIT)
        sources = prompt.split(" context: ", 1)[1].splitlines()
        self.assertEqual(len(sources), 3)
        self.assertTrue(sources[0].startswith("First source"))
        self.assertTrue(sources[1].startswith("Second source"))
        self.assertTrue(sources[2].startswith("Third source"))
        self.assertTrue(all(t.startswith(s) for t, s in zip(texts, sources)))
        sizes = [len(tok.encode(s, add_special_tokens=False).ids) for s in sources]
        self.assertLess(max(sizes) - min(sizes), 20)
        self.assertGreater(min(sizes), 100)

    @unittest.skipUnless(os.environ.get("POLICY_TEST_ML") == "1", "requires pinned local FLAN tokenizer")
    def test_small_passages_are_not_trimmed(self):
        texts = ["First source here.", "Second source here.", "Third source here."]
        prompt = m.pack_generation_prompt("Relevant question?", texts)
        self.assertEqual(prompt.split(" context: ", 1)[1].splitlines(), texts)
        self.assertLess(len(m._flan_tokenizer().encode(prompt).ids), m.FLAN_INPUT_LIMIT)

    @unittest.skipUnless(os.environ.get("POLICY_TEST_ML") == "1", "requires pinned local FLAN tokenizer")
    def test_encoder_rejects_over_budget_without_opening_sessions(self):
        with patch.object(m, "_flan") as sessions:
            with self.assertRaisesRegex(ValueError, "exceeds"):
                m._encoded("example " * 1024)
            sessions.assert_not_called()
