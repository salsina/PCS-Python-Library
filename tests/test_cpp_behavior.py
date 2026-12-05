"""C++ behaviour preservation: compile each program with g++ before and after every rewrite and require identical
output and exit code. The programs use the C++ features that the C rules could get wrong: classes and member
functions, overloaded operators (including ++, += and <), templates, references, the standard library, iterators,
range-for, lambdas, namespaces, nullptr, auto and macros.

Needs g++ and tree-sitter-cpp (part of ``pip install 'pcs-annotator[code]'``); skipped otherwise.
"""
import itertools
import os
import shutil
import subprocess
import tempfile
import unittest

from pcs_annotator.transforms import CodeInput, code_transforms
from pcs_annotator.transforms._refactor_c import TRANSFORMS, _has_cpp, _parse, refactor_code

PROG_CLASSES = r'''
#include <cstdio>
#include <string>
#include <vector>
#include <map>
#include <algorithm>

#define CHECK(x) do { if (!(x)) std::printf("check failed\n"); } while (0)
#define LIMIT 50

namespace geo {
struct Vec {
    int x, y;
    Vec(int a, int b) : x(a), y(b) {}
    Vec& operator+=(const Vec& o) { x += o.x; y += o.y; return *this; }
    Vec& operator++() { ++x; ++y; return *this; }
    bool operator<(const Vec& o) const { return x * x + y * y < o.x * o.x + o.y * o.y; }
    bool operator!() const { return x == 0 && y == 0; }
};
}

class Counter {
public:
    explicit Counter(int start) : value_(start) {}
    int step(int by) {
        if (by > 0)
            value_ += by;
        else
            value_ -= 1;
        return value_;
    }
    int value() const { return value_; }
private:
    int value_;
};

template <typename T>
T clamp_sum(const std::vector<T>& xs, T limit) {
    T total = T();
    for (const T& v : xs) {
        if (total + v > limit)
            break;
        total += v;
    }
    return total;
}

static int classify(const std::string& s, int* out) {
    if (out == nullptr)
        return -1;
    if (s.empty()) {
        *out = 0;
    } else if (s.size() < 4) {
        *out = 1;
    } else {
        *out = 2;
    }
    return *out;
}

int main() {
    geo::Vec a(1, 2), b(3, 4);
    a += b;
    ++a;
    CHECK(a.x == 5);
    std::printf("%d %d %d %d\n", a.x, a.y, (int)(b < a), (int)!a);

    Counter c(10);
    int last = 0;
    for (int i = -2; i < 5; i++)
        last = c.step(i);
    std::printf("%d %d\n", last, c.value());

    std::vector<int> v = {5, 9, 13, 2, 30, 7};
    std::printf("%d %d\n", clamp_sum(v, LIMIT), clamp_sum(std::vector<int>{1, 2, 3}, 4));

    std::map<std::string, int> m;
    const char* words[] = {"", "ab", "abcdef", "xyz", "longer"};
    for (auto w : words) {
        int k = 0;
        classify(w, &k);
        m[w] += k;
    }
    int total = 0;
    for (auto it = m.begin(); it != m.end(); ++it)
        total += it->second * (int)it->first.size();
    std::printf("%d %d\n", total, classify("q", nullptr));

    std::vector<int> sorted = v;
    std::sort(sorted.begin(), sorted.end(), [](int p, int q) { return p > q; });
    int n = 0;
    while (n < (int)sorted.size() && sorted[n] >= 7)
        n++;
    std::printf("%d %d\n", n, sorted.front());
    return total % 7;
}
'''

PROG_POINTERS = r'''
#include <cstdio>
#include <cstring>
#include <memory>

struct Node {
    int val;
    Node* next;
};

static int list_sum(const Node* head) {
    int s = 0;
    while (head) {
        s += head->val;
        head = head->next;
    }
    return s;
}

static int parse_digits(const char* buf, size_t len) {
    int acc = 0;
    for (size_t i = 0; i < len; i++) {
        char ch = buf[i];
        if (!(ch >= '0' && ch <= '9'))
            continue;
        acc = acc * 10 + (ch - '0');
        if (acc > 100000)
            return -1;
    }
    return acc;
}

class Buffer {
public:
    explicit Buffer(size_t n) : data_(new char[n]), size_(n) { std::memset(data_.get(), 0, n); }
    bool write(size_t pos, const char* s) {
        size_t len = std::strlen(s);
        if (pos + len >= size_)
            return false;
        std::memcpy(data_.get() + pos, s, len);
        return true;
    }
    const char* c_str() const { return data_.get(); }
private:
    std::unique_ptr<char[]> data_;
    size_t size_;
};

int main() {
    Node c{3, nullptr}, b{2, &c}, a{1, &b};
    Node* p = &a;
    int depth = 0;
    while (p != nullptr) {
        depth++;
        p = p->next;
    }
    std::printf("%d %d\n", list_sum(&a), depth);
    std::printf("%d %d\n", parse_digits("a1b2c3", 6), parse_digits("999999999", 9));
    Buffer buf(16);
    bool ok1 = buf.write(0, "hello");
    bool ok2 = buf.write(10, "toolong");
    std::printf("%s %d %d\n", buf.c_str(), (int)ok1, (int)ok2);
    int x = 7;
    int& r = x;
    r += 3;
    if (x)
        x--;
    else
        x++;
    std::printf("%d\n", x);
    return depth;
}
'''

PROGRAMS = {"classes": PROG_CLASSES, "pointers": PROG_POINTERS}


def run_cpp(src: str, d: str, tag: str):
    path, exe = os.path.join(d, f"{tag}.cpp"), os.path.join(d, tag)
    with open(path, "w") as f:
        f.write(src)
    subprocess.run(["g++", "-std=c++17", "-O0", "-w", "-o", exe, path], check=True, capture_output=True)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=10)
    return r.returncode, r.stdout


@unittest.skipUnless(shutil.which("g++") and _has_cpp(), "needs g++ and tree-sitter-cpp")
class TestCppBehaviour(unittest.TestCase):
    def check(self, prog, out, d, label):
        self.assertIsNotNone(_parse(out.encode(), "cpp")[0], f"{label}: output no longer parses")
        try:
            got = run_cpp(out, d, "new")
        except subprocess.CalledProcessError as e:
            self.fail(f"{label}: rewritten program does not compile:\n{e.stderr.decode()[:800]}")
        self.assertEqual(run_cpp(prog, d, "orig"), got, f"behaviour changed ({label})")

    def test_programs_compile(self):
        with tempfile.TemporaryDirectory() as d:
            for name, prog in PROGRAMS.items():
                run_cpp(prog, d, name)

    def test_each_paper_relation(self):
        """M4-M11 as the toolbox applies them (lang='cpp', both M5 variants)."""
        with tempfile.TemporaryDirectory() as d:
            for (name, prog), braces_first in itertools.product(PROGRAMS.items(), (True, False)):
                for t in code_transforms(braces_first=braces_first, lang="cpp"):
                    for seed in (0, 1, 2):
                        out = t.apply(CodeInput(prog, seed)).code
                        self.check(prog, out, d, f"{t.paper_id} {t.name}/{name}/braces_first={braces_first}/{seed}")

    def test_each_operation_alone(self):
        with tempfile.TemporaryDirectory() as d:
            for name, prog in PROGRAMS.items():
                for op in TRANSFORMS:
                    ops = ["add_braces", op] if op == "swap_if_else" else [op]
                    self.check(prog, refactor_code(prog, ops, lang="cpp"), d, f"{op}/{name}")

    def test_most_relations_change_the_code(self):
        for name, prog in PROGRAMS.items():
            changed = [t.name for t in code_transforms(lang="cpp") if t.apply(prog) != prog]
            self.assertGreaterEqual(len(changed), 6, f"{name}: only {changed} changed")

    def test_builtin_types_option(self):
        """With assume_builtin_types=True, M9/M10/M11 also rewrite expressions in C++; safe when operands are built-in
        (the pointers program), and the reason it is off by default: the classes program overloads '<' only."""
        with tempfile.TemporaryDirectory() as d:
            prog = PROGRAMS["pointers"]
            for t in code_transforms(lang="cpp", assume_builtin_types=True, include=["M9", "M10", "M11"]):
                out = t.apply(prog)
                self.assertNotEqual(out, prog, t.name)
                self.check(prog, out, d, f"builtin/{t.name}")
            flipped = code_transforms(lang="cpp", assume_builtin_types=True, include=["M9"])[0].apply(PROG_CLASSES)
            with self.assertRaises(subprocess.CalledProcessError):
                run_cpp(flipped, d, "overloaded")              # Vec has operator< but no operator>
            self.assertEqual(code_transforms(lang="cpp", include=["M9"])[0].apply(PROG_CLASSES).count("b < a"), 1)

    def test_random_subsets(self):
        with tempfile.TemporaryDirectory() as d:
            for (name, prog), seed, prob in itertools.product(PROGRAMS.items(), range(8), (0.5, 1.0)):
                out = refactor_code(prog, list(TRANSFORMS), lang="cpp", seed=seed, prob=prob, rounds=2)
                self.check(prog, out, d, f"all/{name}/seed={seed}/prob={prob}")


if __name__ == "__main__":
    unittest.main()
