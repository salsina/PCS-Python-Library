"""Program metamorphic relations M4-M11 for C and C++ (paper Sec. 4.2, Table 3, Appendix A.2).

Rule-based edits on a tree-sitter parse tree (the vendored refactor_c). Each edit is re-parsed and dropped if it
introduces a syntax error; where a relation does not apply, the code is returned unchanged.

Version names follow the experiments (and the result files); ``paper_id`` gives the paper's M-number.
Two choices made explicit here:
  * M5 (branch swapping) adds braces first by default, as in the vulnerability study; braces_first=False swaps only,
    as in the localization study.
  * M11 (combined) applies braces, explicit conditions, compound-assignment expansion (x += y -> x = x + (y)),
    comparison reversal, branch swapping and renaming. It does not insert dead code or comments.
Language: lang="auto" (default) tries C first and C++ when the code needs it (or looks like C++); "c" or "cpp" force
one grammar. In C++, comparison reversal (M9), explicit conditions (M10) and the compound-assignment step of M11 are
skipped by default because the operators may be overloaded; pass assume_builtin_types=True if you know the operands
are built-in types.
Dead-code and comment insertion place their edits at random statement positions; the seed is taken from the input
(``CodeInput.seed``), or derived from the code text so that the same code always gets the same variant.
"""
from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass
from typing import Optional, Sequence, Union

from .base import Transform

M11_OPS = ["add_braces", "explicit_conditions", "expand_compound_ops", "flip_comparisons", "swap_if_else",
           "rename_variables"]


@dataclass(frozen=True)
class CodeInput:
    """A C function plus an optional seed for the randomised insertions (the experiments used the item index)."""
    code: str
    seed: Optional[int] = None


Code = Union[str, CodeInput]


def code_of(x: Code) -> str:
    return x.code if isinstance(x, CodeInput) else x


def seed_of(x: Code) -> int:
    if isinstance(x, CodeInput) and x.seed is not None:
        return x.seed
    return zlib.crc32(code_of(x).encode())


class CodeTransform(Transform):
    """One program relation = a list of refactor_c operations applied in order."""

    def __init__(self, name: str, ops: Sequence[str], paper_id: str, randomized: bool = False, lang: str = "auto",
                 assume_builtin_types: bool = False):
        self.name, self.ops, self.paper_id, self.randomized, self.lang = name, list(ops), paper_id, randomized, lang
        self.assume_builtin_types = assume_builtin_types

    def apply(self, x: Code) -> Code:
        from ._refactor_c import refactor_code                 # needs the [code] extra (tree-sitter)
        logging.getLogger("pcs_annotator.transforms._refactor_c").setLevel(logging.ERROR)
        out = refactor_code(code_of(x), self.ops, lang=self.lang, seed=seed_of(x) if self.randomized else 0,
                            assume_builtin_types=self.assume_builtin_types)
        return CodeInput(out, x.seed) if isinstance(x, CodeInput) else out


def code_transforms(braces_first: bool = True, lang: str = "auto", include: Optional[Sequence[str]] = None,
                    assume_builtin_types: bool = False) -> list[CodeTransform]:
    """The eight program relations in paper order (M4-M11). ``include`` keeps a subset by name or paper id."""
    kw = dict(lang=lang, assume_builtin_types=assume_builtin_types)
    ts = [CodeTransform("rename_variables", ["rename_variables"], "M4", **kw),
          CodeTransform("swap_if_else", (["add_braces"] if braces_first else []) + ["swap_if_else"], "M5", **kw),
          CodeTransform("dead_code_insertion", ["insert_dead_code"], "M6", randomized=True, **kw),
          CodeTransform("comment_insertion", ["insert_comments"], "M7", randomized=True, **kw),
          CodeTransform("add_braces", ["add_braces"], "M8", **kw),
          CodeTransform("flip_comparisons", ["flip_comparisons"], "M9", **kw),
          CodeTransform("explicit_conditions", ["explicit_conditions"], "M10", **kw),
          CodeTransform("all", M11_OPS, "M11", **kw)]
    if include is not None:
        keep = set(include)
        ts = [t for t in ts if t.name in keep or t.paper_id in keep]
    return ts
