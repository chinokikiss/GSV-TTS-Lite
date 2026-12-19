"""Text cutting regressions, runnable without downloading TTS models.

Run with: python -m unittest discover -s tests -v
The AST loader executes the real segmenter setup and cutting functions while
omitting unrelated model/audio imports from TextProcessor.py.
"""
import ast
from pathlib import Path
import re
import unittest


def load_text_cutting():
    source = Path(__file__).resolve().parents[1] / "gsv_tts" / "TextProcessor.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    tree.body = [
        node for node in tree.body
        if (
            isinstance(node, ast.Import)
            and all(alias.name == "re" for alias in node.names)
        ) or (
            isinstance(node, ast.ImportFrom)
            and node.module == "yasbd.utils.pysbd_adapter"
        ) or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "seg"
                    for target in node.targets)
        ) or (
            isinstance(node, ast.FunctionDef)
            and node.name in {"get_semantic_length", "cut_text"}
        )
    ]
    namespace = {}
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace["seg"], namespace["cut_text"]


seg, cut_text = load_text_cutting()


class TextCuttingTests(unittest.TestCase):
    def test_adapter_returns_a_list(self):
        self.assertIsInstance(seg.segment("Hello. Next sentence."), list)

    def test_original_address_does_not_split_time(self):
        text = "Our office is at 1600 Pennsylvania Ave. Hours are 9:00 a.m. to 5:00 p.m."
        self.assertEqual(cut_text(text), [
            "Our office is at 1600 Pennsylvania Ave. ",
            "Hours are 9:00 a.m. to 5:00 p.m.",
        ])

    def test_original_list_endings(self):
        text = "a. The first item b. The second item c. The third list item"
        for suffix in ("", ".", " ", "\n", ".\n", "\r\n", "\t", "\n\n"):
            with self.subTest(suffix=repr(suffix)):
                self.assertEqual(seg.segment(text + suffix), [
                    "a. The first item ",
                    "b. The second item ",
                    "c. The third list item" + suffix,
                ])

    def test_list_boundaries_survive_small_minimum_lengths(self):
        text = "a. The first item b. The second item c. The third list item"
        expected = ["a. The first item ", "b. The second item ", "c. The third list item"]
        for minimum in (0, 1):
            with self.subTest(minimum=minimum):
                self.assertEqual(cut_text(text, minimum), expected)

    def test_leading_newlines_are_restored_once(self):
        text = "\n\nHello world. Next sentence."
        self.assertEqual("".join(cut_text(text)), text)

    def test_inter_sentence_whitespace_is_preserved(self):
        text = "Hello world.  Next sentence.\n\nLast paragraph."
        self.assertEqual("".join(cut_text(text)), text)

    def test_multilingual_content_is_preserved(self):
        texts = [
            "你好世界。你好吗？我很好。",
            "Ｕ．Ｓ．Ａ．的经济政策非常复杂。下个月继续讨论。",
            "这是中文。This is English.また明日。",
            "版本v1.0.6已发布，会议从9:00持续到10:30。请更新。",
            "彼は「本当ですか？」と聞いた。私はうなずいた。",
            "これはペンです。それは本です。",
            "이것은 펜입니다. 그것은 책입니다.",
            "Hello🙂! Next sentence.",
        ]
        for text in texts:
            for minimum in (0, 1, 10, 20, 10000):
                with self.subTest(text=text, minimum=minimum):
                    result = "".join(cut_text(text, minimum))
                    self.assertEqual(re.sub(r"\s+", "", result), re.sub(r"\s+", "", text))

    def test_all_caps_starter_preserves_time(self):
        # GSV-TTS-Lite #35: a missed boundary exposes the colon cutting rule.
        following = "NASA staff work from 9:00 a.m. to 5:00 p.m."
        for street in ("Sunset Blvd.", "1600 Pennsylvania Ave.", "Oak Rd."):
            with self.subTest(street=street):
                first = f"Our office is on {street} "
                text = first + following
                self.assertEqual(seg.segment(text), [first, following])
                self.assertEqual(cut_text(text), [first, following])

    def test_compact_list_keeps_labels_with_items(self):
        # Check raw boundaries and small minimum lengths: the default merges
        # this short list and would hide misplaced labels (GSV-TTS-Lite #35).
        text = "a. Alpha b. Beta c. Gamma"
        for suffix in ("", ".", " ", "\n", ".\n", "\r\n", "\t", "\n\n"):
            expected = ["a. Alpha ", "b. Beta ", "c. Gamma" + suffix]
            with self.subTest(suffix=repr(suffix)):
                self.assertEqual(seg.segment(text + suffix), expected)
                for minimum in (0, 1):
                    with self.subTest(minimum=minimum):
                        self.assertEqual(cut_text(text + suffix, minimum), expected)


if __name__ == "__main__":
    unittest.main()
