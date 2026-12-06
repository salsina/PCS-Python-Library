import json
import os
import pickle
import unittest
from pathlib import Path

from pcs_annotator.backends import FunctionBackend
from pcs_annotator.transforms import (CodeInput, align_line, code_transforms, line_map, lines_of, numbered,
                                      rewrite_text, text_transforms)
from pcs_annotator.transforms._refactor_c import _parse

REPO = Path(__file__).resolve().parents[2]          # the PCS-project repository (parity tests skip without it)

FUNC = """void f(int *p, int n)
{
    int count = 0;
    if (p)
        count++;
    for (int i = 0; i < n; i++)
    {
        if (p[i] > 3) count += 2; else count--;
    }
    printIntLine(count);
}"""


class TestCodeTransforms(unittest.TestCase):
    def test_names_and_paper_ids(self):
        ts = code_transforms()
        self.assertEqual([t.paper_id for t in ts], [f"M{k}" for k in range(4, 12)])
        self.assertEqual(ts[1].ops, ["add_braces", "swap_if_else"])
        self.assertEqual(code_transforms(braces_first=False)[1].ops, ["swap_if_else"])
        self.assertNotIn("insert_dead_code", ts[-1].ops)
        self.assertEqual([t.name for t in code_transforms(include=["M4", "all"])], ["rename_variables", "all"])

    def test_every_variant_parses_and_most_change(self):
        changed = 0
        for t in code_transforms():
            out = t.apply(FUNC)
            self.assertFalse(_parse(out.encode(), "c")[0].root_node.has_error, t.name)
            changed += out != FUNC
        self.assertGreaterEqual(changed, 7)

    def test_seeded_insertions(self):
        dead = code_transforms(include=["M6"])[0]
        self.assertEqual(dead.apply(FUNC), dead.apply(FUNC))                       # same code, same variant
        a, b = dead.apply(CodeInput(FUNC, 1)), dead.apply(CodeInput(FUNC, 1))
        self.assertEqual(a, b)
        self.assertIsInstance(a, CodeInput)

    def test_not_applicable_returns_input(self):
        swap = code_transforms(include=["M5"], braces_first=False)[0]
        src = "void g(int a)\n{\n    a = a + 1;\n}"
        self.assertEqual(swap.apply(src), src)


class TestAlignment(unittest.TestCase):
    def test_dead_code_shift(self):                    # the paper's example: line 13 -> 14 after an insertion
        orig = ["void h()", "{", "int x;", "x = read();", "if (x < 0)", "{", "use(x * 2);", "}", "}"]
        new = orig[:4] + ["if (0) { int tmp_flag = 0; tmp_flag++; (void)tmp_flag; }"] + orig[4:]
        mp = line_map(orig, new)
        self.assertEqual(mp[7], 6)
        self.assertIsNone(mp[4])
        self.assertEqual(align_line("\n".join(orig), "\n".join(new), 8), 6)
        self.assertIsNone(align_line("\n".join(orig), "\n".join(new), 99))
        self.assertIsNone(align_line("\n".join(orig), "\n".join(new), None))

    def test_numbering(self):
        self.assertEqual(lines_of("a\n\n  \nb  "), ["a", "b"])
        self.assertEqual(numbered("a\n\nb"), "1| a\n2| b")


class TestTextTransforms(unittest.TestCase):
    def test_rewrite_parsing(self):
        self.assertEqual(rewrite_text("Sure! new text: The cat  was\nseen."), "The cat was seen.")
        self.assertEqual(rewrite_text("New_Text: “Hi”"), "Hi")
        self.assertIsNone(rewrite_text(""))

    def test_llm_rewrite_and_fallback(self):
        seen = []
        rw = FunctionBackend(lambda m: (seen.append(m[0]["content"]), "new text: REWRITTEN")[1])
        ts = text_transforms(rw)
        self.assertEqual([t.paper_id for t in ts], ["M1", "M2", "M3"])
        self.assertEqual(ts[0].apply("The dog bit the man."), "REWRITTEN")
        self.assertIn("The dog bit the man.", seen[0])
        empty = text_transforms(FunctionBackend(lambda m: None))
        self.assertEqual(empty[1].apply("x"), "x")

    def test_prompt_sets(self):
        from pcs_annotator.transforms.text import ORIGINAL_PROMPTS, PROMPTS
        rw = FunctionBackend(lambda m: "new text: x")
        self.assertEqual([t.prompt for t in text_transforms(rw)], list(PROMPTS.values()))
        self.assertEqual([t.prompt for t in text_transforms(rw, prompts="original")], list(ORIGINAL_PROMPTS.values()))
        self.assertTrue(all(p.count("{text}") == 1 and p.format(text="T").endswith("Original Text:\nT")
                            for p in [*PROMPTS.values(), *ORIGINAL_PROMPTS.values()]))
        with self.assertRaises(ValueError):
            text_transforms(rw, prompts="b3")


@unittest.skipUnless((REPO / "pcs_experiment/juliet_locate_cwe/cases.parquet").exists(), "paper data not available")
class TestPaperParity(unittest.TestCase):
    """The toolbox must rebuild the paper's stored variants and line maps exactly (small samples for speed)."""

    def test_juliet_variants_and_line_maps(self):
        import pandas as pd
        d = pd.read_parquet(REPO / "pcs_experiment/juliet_locate_cwe/cases.parquet")
        T = code_transforms(braces_first=False, lang="c")
        lm_path = Path("/local/data/anik104/nct_samples/line_maps.pkl")
        lm = pickle.load(open(lm_path, "rb")) if lm_path.exists() else None
        for i in range(0, len(d), len(d) // 40):
            r = d.iloc[i]
            m = json.loads(r.mrs)
            for t in T:
                self.assertEqual("\n".join(lines_of(t.apply(CodeInput(r.input, i)).code)), m[t.name], (i, t.name))
                if lm is not None:
                    self.assertEqual(line_map(r.input.splitlines(), m[t.name].splitlines()), lm[i][t.name])

    @unittest.skipUnless((REPO / "metamorphic_data_fresh/original.parquet").exists(), "SecVulEval variants missing")
    def test_secvuleval_variants(self):
        import pandas as pd
        base = REPO / "metamorphic_data_fresh"
        orig = pd.read_parquet(base / "original.parquet").func_body
        for t in code_transforms(braces_first=True, lang="auto"):
            tgt = pd.read_parquet(base / f"{t.name}.parquet").func_body
            for i in orig.index[:25]:
                self.assertEqual(t.apply(CodeInput(orig[i], int(i))).code, tgt[i], (i, t.name))


if __name__ == "__main__":
    unittest.main()
