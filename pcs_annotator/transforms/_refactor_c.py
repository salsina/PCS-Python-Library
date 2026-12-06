"""
Vendored copy of the repository's refactor_c.py (the code rewrites used in the paper), unchanged except that
tree-sitter-cpp is imported lazily, so plain C needs only tree-sitter-c.

refactor_c.py - behavior-preserving refactoring of C / C++ code snippets.

    from refactor_c import refactor_code
    new_code = refactor_code(old_code)                       # all transforms
    new_code = refactor_code(old_code, ["rename_variables"]) # just one
    new_code = refactor_code(old_code, seed=7, prob=0.5)     # random subset of sites

How it works
------------
1. Parse the snippet with tree-sitter (a real parser, not regexes).
2. Each transform walks the syntax tree and returns *text edits*
   (start_byte, end_byte, replacement). Only the touched tokens change, so
   comments, spacing and everything else survive untouched.
3. After every transform the result is re-parsed. If the parser reports a
   syntax error that was not there before, that transform's edits are thrown
   away. A transform can therefore never leave you with broken syntax.

Transforms (each one is semantics-preserving under the assumptions listed)
--------------------------------------------------------------------------
add_braces           `if (c) x;`            -> `if (c) { x; }`  (also else/for/while/do)
swap_if_else         `if (c) {A} else {B}`  -> `if (!(c)) {B} else {A}`
flip_comparisons     `a < b`                -> `b > a`          (only side-effect-free operands)
expand_compound_ops  `x += y;` / `i++;`     -> `x = x + (y);` / `i = i + 1;`
explicit_conditions  `if (p)` / `if (!p)`   -> `if (p != 0)` / `if (p == 0)`
rename_variables     locals + parameters    -> var1, var2, arg1, ...
insert_comments      neutral `/* ... */` comments before some statements    (opt-in)
insert_dead_code     `if (0) { ...fresh var... }` before some statements   (opt-in)

Assumptions you should know about (macros are the usual culprit)
----------------------------------------------------------------
* We never see macro definitions, so we are conservative: statement bodies
  that are calls to ALL_CAPS macros are not braced (a badly written macro
  such as `#define F(x) a(x); b(x)` would change meaning), ALL_CAPS
  operands get parenthesised, and names that appear inside #define / #if
  lines are never renamed.
* rename_variables assumes no macro reaches a local/parameter *implicitly*
  by name. Use `skip_names` for names you know are special.
* Expression-level transforms (flip_comparisons, expand_compound_ops,
  explicit_conditions) assume built-in types. In C++ operators can be
  overloaded (`it++` on an iterator, `a < b` on a class), so when the snippet
  only parses as C++ they are skipped unless `assume_builtin_types=True`.
* Code using `_Atomic` / atomics is left alone by expand_compound_ops
  (`x += 1` is an atomic RMW, `x = x + 1` is not).
* Snippets that do not parse cleanly are returned unchanged
  (or raise UnparseableCode with strict=True).
"""
from __future__ import annotations

import logging
import random
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import tree_sitter_c
from tree_sitter import Language, Node, Parser

log = logging.getLogger(__name__)

Edit = Tuple[int, int, str]  # (start_byte, end_byte, replacement)


class UnparseableCode(ValueError):
    """Raised (strict=True) when the snippet does not parse cleanly."""


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
_PARSERS: Dict[str, Parser] = {}


def _parser(lang: str) -> Parser:
    if lang not in _PARSERS:
        if lang == "cpp":
            try:
                import tree_sitter_cpp as module      # optional: only needed for C++ snippets
            except ImportError as e:
                raise ImportError("C++ parsing needs tree-sitter-cpp: pip install 'pcs-annotator[code]'") from e
        else:
            module = tree_sitter_c
        _PARSERS[lang] = Parser(Language(module.language()))
    return _PARSERS[lang]


# Text that only makes sense as C++. The C grammar can "successfully" misread
# `Tile<float> t;` as a comparison, so in auto mode such snippets try C++ first.
_CPP_HINT = re.compile(
    r"::|\btemplate\b|\bclass\b|\bnamespace\b|\bnullptr\b|\busing\b|\btypename\b"
    r"|\b(?:static|const|dynamic|reinterpret)_cast\b|\b(?:public|private|protected)\s*:"
    r"|\b[A-Za-z_]\w*<[A-Za-z_:][\w:,*]*>"
)


def _has_cpp() -> bool:
    try:
        import tree_sitter_cpp  # noqa: F401
        return True
    except ImportError:
        return False


def _parse(src: bytes, lang: str):
    """Return (tree, language_used) or (None, None) if there is no clean parse."""
    if lang == "auto":
        hinted = _CPP_HINT.search(src.decode("utf-8", "replace")) is not None
        candidates = ("cpp", "c") if hinted else ("c", "cpp")
        if not _has_cpp():                            # auto mode without tree-sitter-cpp: C only
            candidates = ("c",)
    else:
        candidates = (lang,)
    for cand in candidates:
        tree = _parser(cand).parse(src)
        if not tree.root_node.has_error:
            return tree, cand
    return None, None


# --------------------------------------------------------------------------
# Small helpers shared by the transforms
# --------------------------------------------------------------------------
@dataclass
class _Ctx:
    src: bytes
    root: Node
    lang: str            # "c" or "cpp" (the grammar that parsed the snippet)
    rng: random.Random
    prob: float
    skip_names: frozenset

    def text(self, node: Node) -> str:
        return self.src[node.start_byte:node.end_byte].decode("utf-8")

    def chance(self) -> bool:
        return self.prob >= 1.0 or self.rng.random() < self.prob


def _walk(node: Node) -> Iterator[Node]:
    """Pre-order (document order) traversal, iterative so deep trees are fine."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _outermost(items: Iterable, key: Callable = lambda x: x) -> List:
    """Keep only items whose node is not nested inside an earlier kept item."""
    kept, end = [], -1
    for it in items:
        n = key(it)
        if n.start_byte >= end:
            kept.append(it)
            end = n.end_byte
    return kept


_MACRO_RE = re.compile(r"[A-Z_][A-Z0-9_]+")
_KNOWN_CONSTANTS = {
    "NULL", "EOF", "SIZE_MAX", "INT_MAX", "INT_MIN", "UINT_MAX", "LONG_MAX",
    "LONG_MIN", "ULONG_MAX", "CHAR_BIT", "RAND_MAX", "BUFSIZ",
}


def _is_macro_name(name: str) -> bool:
    return bool(_MACRO_RE.fullmatch(name)) and name not in _KNOWN_CONSTANTS


def _has_macro(ctx: _Ctx, node: Node) -> bool:
    """True if the expression mentions an ALL_CAPS identifier (probably a macro)."""
    return any(n.type == "identifier" and _is_macro_name(ctx.text(n)) for n in _walk(node))


def _is_pure(node: Node) -> bool:
    """No calls, assignments, ++/--, comma operators: evaluating it has no side effects."""
    impure = {"call_expression", "assignment_expression", "update_expression",
              "comma_expression", "new_expression", "delete_expression",
              "lambda_expression", "co_await_expression"}
    return not any(n.type in impure for n in _walk(node))


def _real_children(node: Node) -> List[Node]:
    return [c for c in node.children if c.type != "comment"]


def _cond_expr(cond: Optional[Node]) -> Optional[Node]:
    """The bare expression inside `( ... )` of an if/while/do condition."""
    if cond is None:
        return None
    if cond.type == "parenthesized_expression":
        inner = [c for c in cond.named_children if c.type != "comment"]
        return inner[0] if len(inner) == 1 else None
    if cond.type == "condition_clause":                    # C++
        if cond.child_by_field_name("initializer") is not None:
            return None
        return cond.child_by_field_name("value")
    return None


# --------------------------------------------------------------------------
# Transform: add_braces
# --------------------------------------------------------------------------
def _is_macro_call_stmt(ctx: _Ctx, body: Node) -> bool:
    if body.type != "expression_statement" or not body.named_children:
        return False
    expr = body.named_children[0]
    if expr.type != "call_expression":
        return False
    fn = expr.child_by_field_name("function")
    return fn is not None and fn.type == "identifier" and _is_macro_name(ctx.text(fn))


def add_braces(ctx: _Ctx) -> List[Edit]:
    """`if (c) x;` -> `if (c) { x; }`, same for else / for / while / do.

    Safe because the parser already decided which statement is the body
    (including which `if` a dangling `else` belongs to); braces just make
    that explicit. Insertions only, so nested sites never conflict.
    """
    edits: List[Edit] = []

    def wrap(body: Optional[Node]) -> None:
        if body is None or body.type == "compound_statement":
            return
        if _is_macro_call_stmt(ctx, body):      # unhygienic-macro guard
            return
        if not ctx.chance():
            return
        edits.append((body.start_byte, body.start_byte, "{ "))
        edits.append((body.end_byte, body.end_byte, " }"))

    for n in _walk(ctx.root):
        if n.type == "if_statement":
            wrap(n.child_by_field_name("consequence"))
            alt = n.child_by_field_name("alternative")
            if alt is not None:
                body = [c for c in alt.children if c.type not in ("else", "comment")]
                if len(body) == 1 and body[0].type != "if_statement":   # keep `else if`
                    wrap(body[0])
        elif n.type in ("for_statement", "while_statement", "do_statement", "for_range_loop"):
            wrap(n.child_by_field_name("body"))
    return edits


# --------------------------------------------------------------------------
# Transform: swap_if_else
# --------------------------------------------------------------------------
_PRIMARY = {"identifier", "call_expression", "field_expression",
            "subscript_expression", "parenthesized_expression", "number_literal"}


def _negate(ctx: _Ctx, e: Node) -> str:
    """Text of `!e`, simplified when e is already `!x` (C only: C++ may overload !)."""
    t = ctx.text(e)
    if ctx.lang == "c" and e.type == "unary_expression":
        op = e.child_by_field_name("operator")
        if op is not None and ctx.text(op) == "!":
            return ctx.text(e.child_by_field_name("argument"))
    if e.type in _PRIMARY and not _has_macro(ctx, e):
        return "!" + t
    return f"!({t})"


def swap_if_else(ctx: _Ctx) -> List[Edit]:
    """`if (c) {A} else {B}`  ->  `if (!(c)) {B} else {A}`.

    `c` is still evaluated exactly once and exactly when it was before, so
    only branch order changes. Requires braced branches (run add_braces
    first) and skips `else if` chains and comments between the pieces.
    Only the outermost eligible `if` is rewritten per pass; use rounds>1
    to reach nested ones.
    """
    cands = []
    for n in _walk(ctx.root):
        if n.type != "if_statement":
            continue
        cons = n.child_by_field_name("consequence")
        alt = n.child_by_field_name("alternative")
        if cons is None or alt is None or cons.type != "compound_statement":
            continue
        if any(c.type == "comment" for c in n.children) or any(c.type == "comment" for c in alt.children):
            continue
        if any(ctx.text(c) in ("constexpr", "consteval") for c in n.children):
            continue
        else_body = [c for c in alt.children if c.type != "else"]
        if len(else_body) != 1 or else_body[0].type != "compound_statement":
            continue
        expr = _cond_expr(n.child_by_field_name("condition"))
        if expr is None or not ctx.chance():
            continue
        cands.append((n, expr, cons, else_body[0]))

    edits: List[Edit] = []
    for n, expr, cons, else_body in _outermost(cands, key=lambda c: c[0]):
        new = f"if ({_negate(ctx, expr)}) {ctx.text(else_body)} else {ctx.text(cons)}"
        edits.append((n.start_byte, n.end_byte, new))
    return edits


# --------------------------------------------------------------------------
# Transform: flip_comparisons
# --------------------------------------------------------------------------
_MIRROR = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
_OPERAND_SAFE = {"identifier", "number_literal", "char_literal", "string_literal",
                 "field_expression", "subscript_expression", "parenthesized_expression",
                 "unary_expression", "pointer_expression", "cast_expression",
                 "sizeof_expression", "true", "false", "null"}


def _operand(ctx: _Ctx, n: Node) -> str:
    t = ctx.text(n)
    return t if n.type in _OPERAND_SAFE and not _has_macro(ctx, n) else f"({t})"


def flip_comparisons(ctx: _Ctx) -> List[Edit]:
    """`a < b` -> `b > a`, `a == b` -> `b == a`.

    Only when both operands are side-effect free (so evaluation order is
    unobservable). Operands that are themselves binary expressions get
    parentheses: `a == b != c` is `(a == b) != c`, and a naive swap would
    silently change the grouping.
    """
    cands = []
    for n in _walk(ctx.root):
        if n.type != "binary_expression":
            continue
        op, left, right = (n.child_by_field_name(k) for k in ("operator", "left", "right"))
        if op is None or ctx.text(op) not in _MIRROR or left is None or right is None:
            continue
        if any(c.type == "comment" for c in n.children):
            continue
        if _is_pure(left) and _is_pure(right) and ctx.chance():
            cands.append((n, ctx.text(op), left, right))
    return [
        (n.start_byte, n.end_byte, f"{_operand(ctx, r)} {_MIRROR[op]} {_operand(ctx, l)}")
        for n, op, l, r in _outermost(cands, key=lambda c: c[0])
    ]


# --------------------------------------------------------------------------
# Transform: expand_compound_ops
# --------------------------------------------------------------------------
_COMPOUND = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%",
             "<<=": "<<", ">>=": ">>", "&=": "&", "^=": "^", "|=": "|"}
_RHS_SAFE = {"number_literal", "char_literal", "identifier", "parenthesized_expression",
             "field_expression", "subscript_expression"}


def expand_compound_ops(ctx: _Ctx) -> List[Edit]:
    """`x += y` -> `x = x + (y)`;  `i++;` -> `i = i + 1;`

    Only when the left side is a plain variable name (so it has no side
    effects and is evaluated once either way), and for `++/--` only where
    the expression's value is unused (a statement or a for-loop update).
    """
    if b"_Atomic" in ctx.src or b"atomic" in ctx.src.lower():
        return []
    cands = []
    for n in _walk(ctx.root):
        if n.type == "assignment_expression":
            op = n.child_by_field_name("operator")
            left, right = n.child_by_field_name("left"), n.child_by_field_name("right")
            if op is None or ctx.text(op) not in _COMPOUND or left is None or right is None:
                continue
            if left.type != "identifier" or _has_macro(ctx, left):
                continue
            if any(c.type == "comment" for c in n.children) or not ctx.chance():
                continue
            rhs = ctx.text(right)
            if right.type not in _RHS_SAFE or _has_macro(ctx, right):
                rhs = f"({rhs})"
            lhs = ctx.text(left)
            cands.append((n, f"{lhs} = {lhs} {_COMPOUND[ctx.text(op)]} {rhs}"))
        elif n.type == "update_expression":
            arg, op = n.child_by_field_name("argument"), n.child_by_field_name("operator")
            parent = n.parent
            value_unused = parent is not None and (
                parent.type == "expression_statement"
                or (parent.type == "for_statement" and parent.child_by_field_name("update") == n)
            )
            if not (value_unused and arg is not None and arg.type == "identifier" and op is not None):
                continue
            if _has_macro(ctx, arg) or not ctx.chance():
                continue
            lhs, sign = ctx.text(arg), "+" if ctx.text(op) == "++" else "-"
            cands.append((n, f"{lhs} = {lhs} {sign} 1"))
    return [(n.start_byte, n.end_byte, new) for n, new in _outermost(cands, key=lambda c: c[0])]


# --------------------------------------------------------------------------
# Transform: explicit_conditions
# --------------------------------------------------------------------------
_TRUTHY_SAFE = {"identifier", "field_expression", "subscript_expression", "call_expression",
                "parenthesized_expression", "pointer_expression", "cast_expression"}


def _paren_if_macro(ctx: _Ctx, n: Node) -> str:
    t = ctx.text(n)
    return f"({t})" if _has_macro(ctx, n) else t


def explicit_conditions(ctx: _Ctx) -> List[Edit]:
    """In if/while/do conditions:  `x` -> `x != 0`,  `!x` -> `x == 0`.

    In a condition, "is non-zero" is exactly what C means by true, for ints,
    pointers and floats alike (NaN included).
    """
    cands = []
    for n in _walk(ctx.root):
        if n.type not in ("if_statement", "while_statement", "do_statement"):
            continue
        expr = _cond_expr(n.child_by_field_name("condition"))
        if expr is None or any(c.type == "comment" for c in expr.children) or not ctx.chance():
            continue
        new = None
        if expr.type == "unary_expression" and ctx.text(expr.child_by_field_name("operator")) == "!":
            arg = expr.child_by_field_name("argument")
            if arg is not None and arg.type in _TRUTHY_SAFE:
                new = f"{_paren_if_macro(ctx, arg)} == 0"
        elif expr.type in _TRUTHY_SAFE and expr.type != "parenthesized_expression":
            new = f"{_paren_if_macro(ctx, expr)} != 0"
        if new:
            cands.append((expr, new))
    return [(e.start_byte, e.end_byte, new) for e, new in _outermost(cands, key=lambda c: c[0])]


# --------------------------------------------------------------------------
# Transform: rename_variables
# --------------------------------------------------------------------------
_RESERVED = set("""auto break case char const continue default do double else enum extern float
for goto if inline int long register restrict return short signed sizeof static struct switch
typedef union unsigned void volatile while bool true false NULL class new delete this template
typename namespace using public private protected virtual operator try catch throw nullptr
main""".split())

_DECL_WRAPPERS = {"init_declarator", "pointer_declarator", "array_declarator",
                  "parenthesized_declarator", "reference_declarator", "attributed_declarator"}
_PREPROC_TYPES = {"preproc_def", "preproc_function_def", "preproc_call", "preproc_include",
                  "preproc_directive"}


def _declared_ident(d: Optional[Node]) -> Optional[Node]:
    """Dig the variable name out of a declarator (`*p`, `a[3]`, `x = 1`, ...)."""
    while d is not None:
        if d.type == "identifier":
            return d
        if d.type not in _DECL_WRAPPERS:
            return None                  # function_declarator (prototype), structured binding, ...
        nxt = d.child_by_field_name("declarator")
        if nxt is None:
            nxt = next((c for c in d.named_children
                        if c.type in _DECL_WRAPPERS or c.type == "identifier"), None)
        d = nxt
    return None


def _function_declarator(fn: Node) -> Optional[Node]:
    d = fn.child_by_field_name("declarator")
    while d is not None and d.type != "function_declarator":
        d = d.child_by_field_name("declarator")
    return d


# Nodes that open a new block scope for the declarations inside them.
_SCOPE_TYPES = {"compound_statement", "for_statement", "for_range_loop", "if_statement",
                "while_statement", "switch_statement", "catch_clause", "lambda_expression",
                "function_definition"}

# ALL_CAPS function-like macros that are known to only use their explicit
# arguments. Any *other* ALL_CAPS macro call (or ALL_CAPS macro used as a whole
# statement) might reach a local/parameter implicitly by name, e.g. tcpdump's
# ND_TCHECK uses `ndo`, PHP's RETURN_* use `return_value`, so the function is
# not renamed at all.
_HYGIENIC_MACRO = re.compile(
    r"(?:D?CHECK|ASSERT|EXPECT|D?VLOG|D?LOG|ALOG[EWIDV]?)(?:_\w+)?"
    r"|IS_ERR\w*|PTR_ERR\w*|ERR_PTR|ERR_CAST|WARN_ON\w*|WARN|BUG_ON|BUILD_BUG_ON\w*"
    r"|ARRAY_SIZE|MIN|MAX|ABS|FF(?:MIN|MAX|ABS|SWAP|ALIGN)|INIT_LIST_HEAD|READ_ONCE|WRITE_ONCE"
    r"|BIT|BIT_ULL|GENMASK\w*|ALIGN|PTR_ALIGN|DIV_ROUND_UP\w*|ROUND_(?:UP|DOWN)|IS_ENABLED|UNUSED"
    r"|TEMP_FAILURE_RETRY|AVERROR|MKTAG|AV_[RW][LB]\d+|EXTRACT_\w*BITS|S_IS\w+|NOTREACHED"
    r"|TF_LITE_ENSURE\w*|TF_LITE_KERNEL_LOG|OP_REQUIRES\w*|TF_RETURN_IF_ERROR"
)
# Kernel-style macros whose arguments include a struct *member* name
# (`list_for_each_entry(pos, head, member)`, `container_of(p, T, member)`).
_MEMBER_MACRO = re.compile(r"container_of|offsetof|_entry|for_each|member|field", re.I)


def _macro_call_declaration(ctx: _Ctx, n: Node) -> Optional[str]:
    """Name of the macro if declaration `n` is really a macro call misread as one.

    `TF_LITE_FILL(int32_t);` parses as a declaration of a variable `int32_t`
    whose type is `TF_LITE_FILL`. Nobody parenthesises a real declarator
    after an ALL_CAPS type, so treat that shape as a macro invocation.
    """
    t = n.child_by_field_name("type")
    if t is None or t.type != "type_identifier" or not _is_macro_name(ctx.text(t)):
        return None
    for d in n.children_by_field_name("declarator"):
        if d.type == "init_declarator":
            d = d.child_by_field_name("declarator")
        if d is not None and d.type == "parenthesized_declarator":
            return ctx.text(t)
    return None


def _function_uses_unknown_macro(ctx: _Ctx, fn: Node, defined: Set[str]) -> bool:
    """`defined`: macros #defined in the snippet itself (their bodies are checked separately)."""
    for n in _walk(fn):
        if n.type == "declaration":
            name = _macro_call_declaration(ctx, n)
            if name is not None and name not in defined and not _HYGIENIC_MACRO.fullmatch(name):
                return True                   # `LIST_HEAD(list);`
        elif n.type == "call_expression":
            f = n.child_by_field_name("function")
            if f is not None and f.type == "identifier":
                name = ctx.text(f)
                if _is_macro_name(name) and name not in defined and not _HYGIENIC_MACRO.fullmatch(name):
                    return True
        elif n.type == "expression_statement":
            kids = _real_children(n)
            if (kids and kids[0].type == "identifier" and _is_macro_name(ctx.text(kids[0]))
                    and ctx.text(kids[0]) not in defined):
                return True                   # `RETURN_FALSE;`
    return False


def _unsafe_names(ctx: _Ctx, fn: Node, scopes: Dict[str, List[Tuple[int, int]]]) -> Set[str]:
    """Names that cannot be safely alpha-renamed inside `fn`.

    * an `identifier` with that spelling lies outside every scope where a
      local/parameter of that name is declared, so it refers to something else
      (a global, a function, a C++ class member);
    * the spelling also appears as another kind of token (a type name, a
      label, or a macro argument the parser misread as a parameter);
    * it is passed to a macro that takes a struct member name.
    """
    unsafe: Set[str] = set()
    for n in _walk(fn):
        if n.type == "call_expression":
            f = n.child_by_field_name("function")
            args = n.child_by_field_name("arguments")
            if f is not None and args is not None and _MEMBER_MACRO.search(ctx.text(f)):
                unsafe.update(ctx.text(a) for a in args.named_children if a.type == "identifier")
            continue
        if not n.type.endswith("identifier") or n.child_count:
            continue
        name = ctx.text(n)
        if name not in scopes:
            continue
        if n.type == "identifier":
            if n.parent is not None and n.parent.type in ("qualified_identifier", "scoped_identifier"):
                continue                      # ns::name is never renamed
            if not any(s <= n.start_byte and n.end_byte <= e for s, e in scopes[name]):
                unsafe.add(name)
        elif n.type != "field_identifier":    # `p->name` is a member, unaffected
            unsafe.add(name)
    return unsafe


def rename_variables(ctx: _Ctx) -> List[Edit]:
    """Rename every local variable and parameter to a fresh name (var1.., arg1..).

    This is alpha-renaming: every identifier spelled `name` inside the
    function becomes `new_name`, so binding/shadowing structure is untouched
    as long as `new_name` is genuinely fresh. Struct fields (`s.len`,
    `p->len`) are a different node type and are never touched.
    """
    all_text = {ctx.text(n) for n in _walk(ctx.root) if n.type.endswith("identifier")}
    preproc_nodes = []
    for n in _walk(ctx.root):
        if n.type in _PREPROC_TYPES:
            preproc_nodes.append(n)
        elif n.type in ("preproc_if", "preproc_elif"):
            cond = n.child_by_field_name("condition")
            if cond is not None:
                preproc_nodes.append(cond)
    preproc_text = "\n".join(ctx.text(n) for n in preproc_nodes)
    preproc_words = set(re.findall(r"[A-Za-z_]\w*", preproc_text))
    defined = {ctx.text(n.child_by_field_name("name")) for n in preproc_nodes
               if n.type in ("preproc_def", "preproc_function_def") and n.child_by_field_name("name") is not None}
    used = all_text | preproc_words | _RESERVED
    counters = {"arg": 0, "var": 0}

    def fresh(prefix: str) -> str:
        while True:
            counters[prefix] += 1
            cand = f"{prefix}{counters[prefix]}"
            if cand not in used:
                used.add(cand)
                return cand

    functions = _outermost(n for n in _walk(ctx.root) if n.type == "function_definition")
    edits: List[Edit] = []
    for fn in functions:
        if _function_uses_unknown_macro(ctx, fn, defined):
            continue
        kinds: Dict[str, str] = {}            # old name -> "arg" | "var"
        scopes: Dict[str, List[Tuple[int, int]]] = {}   # old name -> byte ranges where it is bound
        externs: Set[str] = set()
        fd = _function_declarator(fn)
        fn_name = None
        if fd is not None:
            nm = fd.child_by_field_name("declarator")
            fn_name = ctx.text(nm) if nm is not None else None
            params = fd.child_by_field_name("parameters")
            for p in (params.named_children if params is not None else []):
                ident = _declared_ident(p.child_by_field_name("declarator"))
                if ident is not None:
                    kinds.setdefault(ctx.text(ident), "arg")
                    scopes.setdefault(ctx.text(ident), []).append((params.start_byte, fn.end_byte))
        body = fn.child_by_field_name("body")
        for n in (_walk(body) if body is not None else []):
            if n.type == "declaration":
                declared = [_declared_ident(d) for d in n.children_by_field_name("declarator")]
                if any(c.type == "storage_class_specifier" and ctx.text(c) == "extern"
                       for c in n.children):
                    externs.update(ctx.text(i) for i in declared if i is not None)
                    continue                  # refers to a global: must keep its name
                if _macro_call_declaration(ctx, n) is not None:
                    externs.update(ctx.text(i) for i in declared if i is not None)
                    continue                  # a macro argument (maybe a type), not a variable
                scope = n.parent
                while scope is not None and scope.type not in _SCOPE_TYPES:
                    scope = scope.parent
                for ident in declared:
                    if ident is not None:
                        kinds.setdefault(ctx.text(ident), "var")
                        if scope is not None:
                            scopes.setdefault(ctx.text(ident), []).append((n.start_byte, scope.end_byte))
            elif n.type == "for_range_loop":
                ident = _declared_ident(n.child_by_field_name("declarator"))
                if ident is not None:
                    kinds.setdefault(ctx.text(ident), "var")
                    scopes.setdefault(ctx.text(ident), []).append((n.start_byte, n.end_byte))
        unsafe = _unsafe_names(ctx, fn, scopes) | externs

        mapping: Dict[str, str] = {}
        for old, kind in kinds.items():
            if old in ctx.skip_names or old == fn_name or old in _RESERVED or old in unsafe:
                continue
            if re.search(rf"\b{re.escape(old)}\b", preproc_text):
                continue                      # a #define / #if mentions it
            if ctx.chance():
                mapping[old] = fresh(kind)
        if not mapping:
            continue
        for n in _walk(fn):
            if n.type != "identifier":
                continue
            name = ctx.text(n)
            if name not in mapping:
                continue
            if n.parent is not None and n.parent.type in ("qualified_identifier", "scoped_identifier"):
                continue                      # ns::name is not our variable
            edits.append((n.start_byte, n.end_byte, mapping[name]))
    return edits


# --------------------------------------------------------------------------
# Insertions: insert_comments, insert_dead_code
# --------------------------------------------------------------------------
# Deliberately neutral: nothing about checks, bounds, safety or validation.
_COMMENTS = [
    "Proceed to the next step.",
    "Continue with the main logic.",
    "This part handles the current case.",
    "Local processing starts here.",
    "See the surrounding code for context.",
    "Carry on with the remaining work.",
    "The following statement is part of the normal flow.",
    "Move on to the next part of the function.",
]

# `{0}` is a fresh variable name. Each block can never run, declares only its
# own variable, and `(void)` marks that variable as used so -Werror builds
# do not trip over unused-variable warnings.
_DEAD_CODE = [
    "if (0) {{ int {0} = 0; {0}++; (void){0}; }}",
    "if (0) {{ int {0} = 0; while ({0} < 10) {{ {0}++; }} (void){0}; }}",
    "if (0) {{ int {0}; for ({0} = 0; {0} < 4; {0}++) {{ }} (void){0}; }}",
    "if (0) {{ unsigned int {0} = 1u; {0} = {0} * 2u; (void){0}; }}",
]
_DEAD_NAMES = ["tmp_flag", "tmp_count", "tmp_index", "tmp_value"]


def _statement_slots(ctx: _Ctx) -> List[Tuple[Node, bool]]:
    """(statement, dead_code_ok) for every statement directly inside a block of
    a function body, i.e. every place a new statement can go in front of.

    dead_code_ok is False before a declaration or anywhere a declaration still
    follows in the same block (keeps C89 "declarations first" code valid), and
    inside switch bodies (code before the first `case` is unreachable).
    """
    slots: List[Tuple[Node, bool]] = []
    for fn in _outermost(n for n in _walk(ctx.root) if n.type == "function_definition"):
        if any(ctx.text(c) in ("constexpr", "consteval") for c in _walk(fn)
               if c.type in ("type_qualifier", "storage_class_specifier", "constexpr", "consteval")):
            continue
        body = fn.child_by_field_name("body")
        for block in (_walk(body) if body is not None else []):
            if block.type != "compound_statement":
                continue
            in_switch = block.parent is not None and block.parent.type == "switch_statement"
            stmts = [c for c in block.named_children if c.type != "comment"]
            last_decl = max((i for i, s in enumerate(stmts) if s.type == "declaration"), default=-1)
            for i, s in enumerate(stmts):
                slots.append((s, i > last_decl and not in_switch))
    return slots


def _insert_before(ctx: _Ctx, stmt: Node, text: str) -> Edit:
    """Insert `text` in front of `stmt`, on its own line when stmt starts one."""
    line_start = ctx.src.rfind(b"\n", 0, stmt.start_byte) + 1
    indent = ctx.src[line_start:stmt.start_byte]
    if indent.strip():
        return (stmt.start_byte, stmt.start_byte, text + " ")
    return (stmt.start_byte, stmt.start_byte, text + "\n" + indent.decode("utf-8"))


def insert_comments(ctx: _Ctx) -> List[Edit]:
    """Put a neutral `/* ... */` comment in front of about one statement in four
    (at least one per snippet). Comments never change behavior."""
    slots = [s for s, _ in _statement_slots(ctx)]
    if not slots:
        return []
    k = max(1, round(len(slots) / 4))
    chosen = sorted(ctx.rng.sample(range(len(slots)), k))
    return [_insert_before(ctx, slots[i], f"/* {ctx.rng.choice(_COMMENTS)} */") for i in chosen]


def insert_dead_code(ctx: _Ctx) -> List[Edit]:
    """Put 1-3 `if (0) { ... }` blocks (about one per ten statements) in front
    of statements. They never run and only touch their own fresh variable."""
    slots = [s for s, ok in _statement_slots(ctx) if ok]
    if not slots:
        return []
    used = {ctx.text(n) for n in _walk(ctx.root) if n.type.endswith("identifier")}
    used |= set(re.findall(r"[A-Za-z_]\w*", ctx.src.decode("utf-8", "replace")))
    k = min(3, max(1, len(slots) // 10))
    edits = []
    for i in sorted(ctx.rng.sample(range(len(slots)), k)):
        base, n = ctx.rng.choice(_DEAD_NAMES), 1
        name = base
        while name in used:
            n += 1
            name = f"{base}{n}"
        used.add(name)
        edits.append(_insert_before(ctx, slots[i], ctx.rng.choice(_DEAD_CODE).format(name)))
    return edits


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
# name -> (function, expression_level). Expression-level transforms assume
# built-in types (no overloaded operators).
TRANSFORMS: Dict[str, Tuple[Callable[[_Ctx], List[Edit]], bool]] = {
    "add_braces": (add_braces, False),
    "explicit_conditions": (explicit_conditions, True),
    "expand_compound_ops": (expand_compound_ops, True),
    "flip_comparisons": (flip_comparisons, True),
    "swap_if_else": (swap_if_else, False),
    "rename_variables": (rename_variables, False),
    "insert_comments": (insert_comments, False),
    "insert_dead_code": (insert_dead_code, False),
}
# The insertions are opt-in, so the default ("all") pipeline is unchanged.
DEFAULT_TRANSFORMS = [n for n in TRANSFORMS if n not in ("insert_comments", "insert_dead_code")]


def _apply(src: bytes, edits: List[Edit]) -> bytes:
    out, pos = [], 0
    # No de-duplication: nested bodies that end at the same byte each need
    # their own closing brace, so identical insertions are legitimate.
    for start, end, repl in sorted(edits):
        if start < pos:                       # overlaps an earlier edit: drop it
            continue
        out.append(src[pos:start])
        out.append(repl.encode("utf-8"))
        pos = end
    out.append(src[pos:])
    return b"".join(out)


def _clang_format(code: str) -> str:
    exe = shutil.which("clang-format")
    if exe is None:
        raise RuntimeError("reformat=True needs clang-format (pip install clang-format)")
    style = "{BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 0, SortIncludes: Never}"
    res = subprocess.run([exe, f"--style={style}", "--assume-filename=snippet.c"],
                         input=code, capture_output=True, text=True, check=True)
    return res.stdout


def refactor_code(
    code: str,
    transforms: Optional[Sequence[str]] = None,
    *,
    lang: str = "auto",
    seed: Optional[int] = 0,
    prob: float = 1.0,
    rounds: int = 1,
    assume_builtin_types: bool = False,
    skip_names: Iterable[str] = (),
    reformat: bool = False,
    strict: bool = False,
) -> str:
    """Return `code` refactored without (intended) change in behavior.

    transforms           names from TRANSFORMS (default: all, in a sensible order)
    lang                 "c", "cpp" or "auto" (try C first, then C++)
    seed / prob          each eligible site is rewritten with probability `prob`,
                         using a seeded RNG, so results are reproducible
    rounds               repeat the whole pipeline (reaches nested if/else swaps)
    assume_builtin_types allow expression-level transforms on code that only
                         parses as C++ (promise: no overloaded operators)
    skip_names           variable names that must never be renamed
    reformat             pass the result through clang-format (tidies braces)
    strict               raise UnparseableCode instead of returning `code` unchanged
    """
    names = list(transforms) if transforms is not None else list(DEFAULT_TRANSFORMS)
    unknown = [n for n in names if n not in TRANSFORMS]
    if unknown:
        raise ValueError(f"unknown transforms {unknown}; choose from {sorted(TRANSFORMS)}")

    src = code.encode("utf-8")
    tree, used_lang = _parse(src, lang)
    if tree is None:
        if strict:
            raise UnparseableCode("snippet does not parse cleanly")
        return code

    rng = random.Random(seed)
    skip = frozenset(skip_names)
    for _ in range(rounds):
        for name in names:
            fn, expr_level = TRANSFORMS[name]
            if expr_level and used_lang == "cpp" and not assume_builtin_types:
                continue
            edits = fn(_Ctx(src, tree.root_node, used_lang, rng, prob, skip))
            if not edits:
                continue
            new_src = _apply(src, edits)
            new_tree = _parser(used_lang).parse(new_src)
            if new_tree.root_node.has_error:            # safety net
                log.warning("transform %s produced a syntax error; discarded", name)
                continue
            src, tree = new_src, new_tree

    result = src.decode("utf-8")
    return _clang_format(result) if reformat else result


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Behavior-preserving C/C++ refactoring")
    ap.add_argument("file", nargs="?", help="source file (default: stdin)")
    ap.add_argument("-t", "--transform", action="append", choices=sorted(TRANSFORMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prob", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--format", action="store_true", help="run clang-format on the result")
    ap.add_argument("--assume-builtin-types", action="store_true")
    a = ap.parse_args()
    text = open(a.file).read() if a.file else sys.stdin.read()
    sys.stdout.write(refactor_code(text, a.transform, seed=a.seed, prob=a.prob, rounds=a.rounds,
                                   reformat=a.format, assume_builtin_types=a.assume_builtin_types))
