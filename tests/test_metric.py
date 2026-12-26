import subprocess
import sys
import unittest

import asrp


class ErrorRateTest(unittest.TestCase):
    def test_reference_spaces_are_counted_in_chunked_cer(self):
        targets = ["red cat", "blue car"]
        preds = ["red dog", "blue car"]
        for step in (None, 1, 2):
            self.assertEqual(asrp.chunked_cer(targets, preds, step), 3 / 15)
            self.assertEqual(asrp.chunked_wer(targets, preds, step), 1 / 4)
        self.assertEqual(asrp.cer(targets, preds), 3 / 15)

    def test_single_strings(self):
        self.assertEqual(asrp.cer("abc", "ab"), 1 / 3)
        self.assertEqual(asrp.wer("red green blue", "red blue"), 1 / 3)
        self.assertEqual(asrp.cer("a", "abcd"), 3)

    def test_spaces_words_and_case(self):
        self.assertEqual(asrp.cer("甲 乙", "甲乙"), 1 / 3)
        self.assertEqual(asrp.wer("I   KNOW", "i\tknow"), 0)
        self.assertEqual(asrp.chunked_wer("I know", "i know"), 0.5)
        self.assertEqual(asrp.chunked_cer("AB", "Ab"), 0.5)

    def test_chunk_invariance_and_weighting(self):
        for chunk in (None, 1, 2, 7):
            self.assertEqual(asrp.chunked_cer(["甲乙", "丙"], ["甲丁", "丙"], chunk), 1 / 3)
            self.assertEqual(asrp.chunked_cer(["甲 乙"], ["甲乙"], chunk), 1 / 3)
            self.assertEqual(asrp.chunked_wer(iter(["a b", "c"]), iter(["a x", "c"]), chunk), 1 / 3)

    def test_utterances_stay_separate(self):
        self.assertEqual(asrp.chunked_cer(["a", "b"], ["ab", ""]), 1)
        self.assertEqual(asrp.chunked_wer(["a", "b"], ["a b", ""]), 1)

    def test_empty_reference_counts_insertions(self):
        for metric in (asrp.wer, asrp.cer, asrp.chunked_wer, asrp.chunked_cer):
            self.assertEqual(metric([], []), 0)
            self.assertEqual(metric("", ""), 0)
            self.assertEqual(metric(["", "a"], ["x", "a"]), 1)
        self.assertEqual(asrp.chunked_wer("", "one two"), 2)
        self.assertEqual(asrp.chunked_cer("", "你好"), 2)

    def test_unpaired_or_invalid_data(self):
        for metric in (asrp.wer, asrp.cer, asrp.chunked_wer, asrp.chunked_cer):
            with self.assertRaisesRegex(ValueError, "same number"):
                metric(["a", "b"], ["a"])
            with self.assertRaises(TypeError):
                metric(["ok"], [None])
        for chunk in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                asrp.chunked_cer(["a"], ["a"], chunk)

    def test_text_import_does_not_start_speech_dependencies(self):
        result = subprocess.run([sys.executable, "-Werror::SyntaxWarning", "-c",
                                 "import asrp, sys; print(asrp.fun_en({'sentence':'OK!'})['sentence']); "
                                 "assert 'torch' not in sys.modules and 'whisper' not in sys.modules"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")
        self.assertIn("HubertCode", dir(asrp))
