"""
Behavior-preservation tests for refactor_c.

The strongest check available for "did behavior change?" is differential
testing: compile the ORIGINAL and the REFACTORED program with gcc, run both,
and require identical stdout and exit code. Run with:  python test_refactor_c.py
(or `pytest test_refactor_c.py`).

Copied from the repository root; runs against the vendored pcs_annotator.transforms._refactor_c.
"""
import itertools
import os
import subprocess
import tempfile

import shutil
import unittest

from pcs_annotator.transforms._refactor_c import TRANSFORMS, refactor_code, _parse

PROGRAM_A = r'''
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define LIMIT 50
#define SCALE (LIMIT / 5)

struct item { int len; int weight; };

static int clamp(int value, int lo, int hi)
{
    if (value < lo)
        return lo;
    else if (value > hi)
        return hi;
    else
        return value;
}

static unsigned checksum(const unsigned char *buf, size_t n)
{
    unsigned sum = 0;
    size_t i;
    for (i = 0; i < n; i++) {
        sum += buf[i];
        sum ^= sum << 3;
        if (sum & 1)
            sum >>= 1;
        else
            sum |= 0x80;
    }
    return sum;
}

static int find_first(const int *arr, int count, int needle)
{
    int idx = 0;
    while (idx < count) {
        if (arr[idx] == needle)
            return idx;
        idx++;
    }
    return -1;
}

int main(void)
{
    struct item items[4] = {{3, 10}, {7, 2}, {1, 99}, {0, 5}};
    int len = 0, total = 0;          /* local named like the struct field */
    int i;
    int data[8] = {5, 3, 9, 1, 7, 3, 8, 2};
    unsigned char text[] = "hello, refactoring world";
    char *p = NULL;
    for (i = 0; i < 4; i++) {
        if (items[i].len > 2)
            len += items[i].len;
        if (!items[i].weight)
            continue;
        total += items[i].weight * SCALE;
    }
    printf("%d %d\n", len, total);
    printf("%d %d %d\n", clamp(-5, 0, 10), clamp(50, 0, 10), clamp(7, 0, 10));
    printf("%u\n", checksum(text, sizeof text - 1));
    printf("%d %d\n", find_first(data, 8, 9), find_first(data, 8, 42));
    if (p == NULL)
        if (len > 100) printf("big\n"); else printf("small\n");   /* dangling else */
    p = (char *)malloc(16);
    if (p) { strcpy(p, "ok"); printf("%s\n", p); free(p); }
    for (i = 10; i > 0; i -= 3) total -= i;
    printf("%d\n", total);
    return total & 0x7f;
}
'''

PROGRAM_B = r'''
#include <stdio.h>

static int popcount(unsigned x)
{
    int c = 0;
    while (x) { c += x & 1; x >>= 1; }
    return c;
}

static long collatz(long n)
{
    long steps = 0;
    while (n != 1) {
        if (n % 2 == 0) n /= 2;
        else n = 3 * n + 1;
        steps++;
    }
    return steps;
}

static int cmp_chain(int a, int b, int c)
{
    /* relational/equality operators of the same precedence level */
    return (a == b != c) + 2 * (a < b == (b < c)) + 4 * (a >= b);
}

int main(void)
{
    int i, hits = 0;
    int *ptr = 0;
    int arr[5] = {0, 1, 0, 2, 0};
    unsigned u = 3;
    int j = 5;
    for (i = 0; i < 20; i++) {
        if (!(i % 3)) continue;
        if (i > 15) break;
        hits += popcount(i);
    }
    do { j--; u <<= 1; } while (j > 2);
    for (i = 0; i < 5; i++)
        if (!arr[i]) hits += 100; else hits -= 1;
    if (!ptr) printf("null\n"); else printf("non-null\n");
    if (hits > 0) { printf("pos\n"); } else { printf("nonpos\n"); }
    printf("%d %u %ld\n", hits, u, collatz(27));
    printf("%d %d %d\n", cmp_chain(1, 1, 1), cmp_chain(2, 3, 1), cmp_chain(3, 2, 2));
    printf("%d\n", j);
    return hits % 100;
}
'''

PROGRAMS = {"A": PROGRAM_A, "B": PROGRAM_B}


def run_c(source: str, workdir: str, tag: str):
    c_file = os.path.join(workdir, f"{tag}.c")
    exe = os.path.join(workdir, tag)
    with open(c_file, "w") as f:
        f.write(source)
    subprocess.run(["gcc", "-O0", "-w", "-o", exe, c_file], check=True)
    res = subprocess.run([exe], capture_output=True, text=True, timeout=10)
    return res.returncode, res.stdout


def check_equivalent(original: str, refactored: str, workdir: str, label: str):
    assert run_c(original, workdir, "orig") == run_c(refactored, workdir, "new"), \
        f"behavior changed ({label})"


def test_each_transform_alone():
    with tempfile.TemporaryDirectory() as d:
        for prog_name, prog in PROGRAMS.items():
            for t in TRANSFORMS:
                # swap_if_else needs braces to exist, so give it add_braces first
                names = ["add_braces", t] if t == "swap_if_else" else [t]
                out = refactor_code(prog, names)
                assert out != prog, f"{t} changed nothing on program {prog_name}"
                assert _parse(out.encode(), "c")[0] is not None, f"{t}: output no longer parses"
                check_equivalent(prog, out, d, f"{t}/{prog_name}")


def test_all_transforms_many_random_seeds():
    with tempfile.TemporaryDirectory() as d:
        for (prog_name, prog), seed, prob in itertools.product(PROGRAMS.items(), range(12), (0.4, 1.0)):
            out = refactor_code(prog, seed=seed, prob=prob, rounds=2)
            check_equivalent(prog, out, d, f"all/{prog_name}/seed={seed}/prob={prob}")


def test_reformat_keeps_behavior():
    with tempfile.TemporaryDirectory() as d:
        out = refactor_code(PROGRAM_A, rounds=2, reformat=True)
        check_equivalent(PROGRAM_A, out, d, "reformat")


def test_struct_fields_and_macros_not_renamed():
    out = refactor_code(PROGRAM_A, ["rename_variables"])
    assert "items[i].len" in out or ".len" in out          # field name survives
    assert "SCALE" in out and "LIMIT" in out               # macros untouched


def test_names_in_defines_are_not_renamed():
    src = "#define GET() (total + 1)\nint f(int n) { int total = n; return GET(); }\n"
    out = refactor_code(src, ["rename_variables"])
    assert "total" in out                                   # still visible to the macro
    assert "arg1" in out                                    # but the parameter was renamed


def test_skip_names_and_extern():
    src = "int f(int keep, int go) { extern int shared; return keep + go + shared; }"
    out = refactor_code(src, ["rename_variables"], skip_names={"keep"})
    assert "keep" in out and "shared" in out and "go" not in out.split("(", 1)[1]


def test_rename_leaves_names_that_also_refer_to_something_else():
    # `index(...)` outside the block calls the global function, not the local
    out = refactor_code("int f(char *s){ { int index = 0; use(index); } return index(s, 'a'); }",
                        ["rename_variables"])
    assert "index(arg1, 'a')" in out
    # `count` outside the block is a global
    src = "int f(void){ { int count = 1; use(count); } return count; }"
    assert refactor_code(src, ["rename_variables"]) == src


def test_rename_leaves_member_macro_arguments():
    src = "void f(struct list_head *list){ struct item *node; list_for_each_entry(node, list, node) { use(node); } }"
    assert refactor_code(src, ["rename_variables"]) == src


def test_rename_skips_functions_with_unknown_macros():
    # ND_TCHECK2 reads `ndo` implicitly
    src = "int p(netdissect_options *ndo, const u_char *bp){ int len = 3; ND_TCHECK2(*bp, len); return len; }"
    assert refactor_code(src, ["rename_variables"]) == src
    out = refactor_code("int f(struct s *p){ int len = p->len; IS_ERR(p); return len; }", ["rename_variables"])
    assert "arg1->len" in out and "return var1" in out       # known-hygienic macro is fine


def test_rename_leaves_macro_calls_that_parse_as_declarations():
    # `TF_LITE_FILL(int32_t);` parses as a declaration of a variable named int32_t
    src = "#define TF_LITE_FILL(t) fill<t>()\nint f(int n){ TF_LITE_FILL(int32_t); return n; }"
    out = refactor_code(src, ["rename_variables"])
    assert "TF_LITE_FILL(int32_t)" in out and "return arg1" in out


def test_rename_keeps_shadowing_structure():
    out = refactor_code("int f(int n){ if (n) { int t = n*2; n = t; } else { int t = 1; n = t; } return n; }",
                        ["rename_variables"])
    assert out == "int f(int arg1){ if (arg1) { int var1 = arg1*2; arg1 = var1; } else { int var1 = 1; arg1 = var1; } return arg1; }"


def test_macro_call_bodies_are_not_braced():
    src = "void f(int x) { if (x) LOG_IT(x); }"
    assert refactor_code(src, ["add_braces"]) == src


def test_unparseable_is_unchanged_or_raises():
    junk = "int f( { ((( ;"
    assert refactor_code(junk) == junk
    try:
        refactor_code(junk, strict=True)
    except ValueError:
        pass
    else:
        raise AssertionError("strict=True should raise")


def test_cpp_expression_transforms_are_gated():
    src = "int f(std::list<int>::iterator it, int n) { it++; if (n) { n += 1; } return n; }"
    out = refactor_code(src, ["expand_compound_ops"])        # parses only as C++
    assert out == src                                        # iterator ++ left alone
    forced = refactor_code("int g(int n) { n += 2; return n; }", ["expand_compound_ops"], lang="cpp",
                           assume_builtin_types=True)
    assert "n = n + 2" in forced


def test_nested_bodies_ending_at_same_byte_get_all_their_braces():
    src = "int f(int a) { if (a) if (a > 1) a = 1; else a = 2; return a; }"
    out = refactor_code(src, ["add_braces"])
    assert out.count("{") == out.count("}") == 4, out


def test_template_angle_brackets_are_not_mistaken_for_comparisons():
    src = "void f(int a, int b) { Tile<float> t = make(1); if (a < b) { t.go(); } }"
    out = refactor_code(src, ["flip_comparisons"], assume_builtin_types=True)
    assert "Tile<float>" in out and "b > a" in out


def test_deterministic():
    a = refactor_code(PROGRAM_A, seed=5, prob=0.5)
    b = refactor_code(PROGRAM_A, seed=5, prob=0.5)
    assert a == b


from pcs_annotator.transforms._refactor_c import _has_cpp  # noqa: E402

_HAS_CPP = _has_cpp()
_CPP_TESTS = {"test_cpp_expression_transforms_are_gated", "test_template_angle_brackets_are_not_mistaken_for_comparisons",
              "test_rename_leaves_macro_calls_that_parse_as_declarations", "test_rename_leaves_member_macro_arguments",
              "test_unparseable_is_unchanged_or_raises"}


class TestRefactorC(unittest.TestCase):
    pass


for _name, _fn in sorted(dict(globals()).items()):
    if _name.startswith("test_") and callable(_fn):
        def _method(self, _fn=_fn, _name=_name):
            if _name == "test_reformat_keeps_behavior" and shutil.which("clang-format") is None:
                self.skipTest("clang-format not installed (reformat is optional and unused by PCS)")
            if shutil.which("gcc") is None and _name in ("test_each_transform_alone", "test_deterministic"):
                self.skipTest("gcc not installed")
            try:
                _fn()
            except ImportError as e:
                if "tree-sitter-cpp" in str(e) or "tree_sitter_cpp" in str(e):
                    self.skipTest("C++ case needs the optional tree-sitter-cpp")
                raise
            except AssertionError:
                if not _HAS_CPP and _name in _CPP_TESTS:
                    self.skipTest("C++ case needs the optional tree-sitter-cpp")
                raise
        setattr(TestRefactorC, _name, _method)
del _name, _fn


if __name__ == "__main__":
    unittest.main()
