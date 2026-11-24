"""Parser for the LaTeX subset used by eval step strings, producing a small layout tree.

Covers what `evals/data/cases.jsonl` uses: digits, letters, + - = < > \\le \\ge \\neq \\pm, parentheses,
implicit multiplication, \\cdot \\times \\div, ^{..} _{..}, \\frac{}{} (and \\dfrac/\\tfrac), \\sqrt{} and
\\sqrt[n]{}, \\left( \\right), \\text{...}, commas and spacing commands. Unicode (× ÷ − ² √ π ≤ ≥) and a little
ASCII (<=, >=, **) are accepted too. Unknown commands are kept as `Cmd` nodes so callers can detect them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Commands that render as a single symbol. Value: canonical symbol name used by the renderer.
SYMBOL_COMMANDS: dict[str, str] = {
    "cdot": "cdot", "times": "times", "div": "div", "pm": "pm", "mp": "mp",
    "le": "le", "leq": "le", "leqslant": "le", "ge": "ge", "geq": "ge", "geqslant": "ge",
    "ne": "neq", "neq": "neq", "lt": "<", "gt": ">", "pi": "pi", "infty": "infty",
    "approx": "approx", "Rightarrow": "implies", "implies": "implies", "to": "implies",
    "rightarrow": "implies", "therefore": "therefore", "ast": "times", "colon": ":",
    "{": "(", "}": ")", "lbrace": "(", "rbrace": ")", "vert": "|", "mid": "|", "lvert": "|", "rvert": "|",
    "%": "%",
}
SPACE_COMMANDS: dict[str, float] = {
    ",": 0.15, ":": 0.2, ";": 0.25, "!": 0.0, " ": 0.3, "quad": 0.8, "qquad": 1.4,
    "enspace": 0.4, "thinspace": 0.15,
}
TEXT_COMMANDS = {"text", "mathrm", "textrm", "mbox", "operatorname", "textit", "mathit", "textbf", "mathbf"}
FRAC_COMMANDS = {"frac", "dfrac", "tfrac", "cfrac"}
IGNORED_COMMANDS = {"displaystyle", "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr",
                    "Bigl", "Bigr", "middle", "limits"}
UNICODE_MAP: dict[str, str] = {
    "−": "-", "–": "-", "×": "\\times ", "÷": "\\div ", "·": "\\cdot ", "⋅": "\\cdot ", "≤": "\\le ",
    "≥": "\\ge ", "≠": "\\neq ", "±": "\\pm ", "π": "\\pi ", "²": "^{2}", "³": "^{3}", "√": "\\sqrt ",
    "⇒": "\\implies ", "→": "\\implies ", "∞": "\\infty ", "≈": "\\approx ",
}


@dataclass
class Node:
    """Base node."""


@dataclass
class Char(Node):
    c: str  # one printable character (digit, letter, operator, punctuation)


@dataclass
class Sym(Node):
    name: str  # canonical symbol from SYMBOL_COMMANDS values


@dataclass
class Space(Node):
    em: float


@dataclass
class Text(Node):
    s: str


@dataclass
class Group(Node):
    children: list[Node] = field(default_factory=list)


@dataclass
class Frac(Node):
    num: Group
    den: Group


@dataclass
class Sqrt(Node):
    body: Group
    index: Group | None = None


@dataclass
class Script(Node):
    base: Node
    sup: Group | None = None
    sub: Group | None = None


@dataclass
class Delim(Node):
    """\\left( ... \\right) pair: delimiters scale with content height."""

    left: str
    body: Group
    right: str


@dataclass
class Cmd(Node):
    """Unknown command: kept so callers can report it; rendered as its name."""

    name: str


class _Parser:
    def __init__(self, text: str) -> None:
        self.s = self._preprocess(text)
        self.i = 0

    @staticmethod
    def _preprocess(text: str) -> str:
        out = text.strip()
        if out.startswith("$") and out.endswith("$"):
            out = out.strip("$")
        for k, v in UNICODE_MAP.items():
            out = out.replace(k, v)
        out = out.replace("<=", "\\le ").replace(">=", "\\ge ").replace("!=", "\\neq ").replace("**", "^")
        return out

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def read_command(self) -> str:
        """Called with self.s[self.i] == '\\'. Returns the command name."""
        self.i += 1
        if self.i >= len(self.s):
            return " "
        if self.s[self.i].isalpha():
            j = self.i
            while j < len(self.s) and self.s[j].isalpha():
                j += 1
            name = self.s[self.i:j]
            self.i = j
            return name
        name = self.s[self.i]
        self.i += 1
        return name

    def skip_ws(self) -> None:
        while self.peek().isspace():
            self.i += 1

    def parse_row(self, stop: str = "") -> Group:
        children: list[Node] = []
        while self.i < len(self.s):
            ch = self.peek()
            if stop and ch == stop:
                self.i += 1
                return Group(children)
            if ch in "^_":
                self.i += 1
                arg = self.parse_arg()
                base = children.pop() if children else Group([])
                if not isinstance(base, Script):
                    base = Script(base)
                if ch == "^":
                    base.sup = arg
                else:
                    base.sub = arg
                children.append(base)
                continue
            if ch == "\\" and self.s.startswith("\\right", self.i) and stop == "\x00right":
                self.i += len("\\right")
                return Group(children)
            node = self.parse_atom()
            if node is not None:
                children.append(node)
        return Group(children)

    def parse_arg(self) -> Group:
        """A braced group or a single token (as in \\frac12 or x^2)."""
        self.skip_ws()
        ch = self.peek()
        if ch == "{":
            self.i += 1
            return self.parse_row("}")
        if ch == "\\":
            node = self.parse_atom()
            return Group([node] if node is not None else [])
        if ch == "":
            return Group([])
        self.i += 1
        return Group([Char(ch)])

    def parse_delim_char(self) -> str:
        self.skip_ws()
        ch = self.peek()
        if ch == "\\":
            name = self.read_command()
            return {"{": "(", "}": ")", "lbrace": "(", "rbrace": ")", "vert": "|", "lvert": "|",
                    "rvert": "|", "|": "|", "langle": "<", "rangle": ">"}.get(name, "")
        self.i += 1
        return "" if ch == "." else ch

    def parse_atom(self) -> Node | None:
        ch = self.peek()
        if ch == "{":
            self.i += 1
            return self.parse_row("}")
        if ch == "}":
            self.i += 1
            return None
        if ch.isspace():
            j = self.i
            while j < len(self.s) and self.s[j].isspace():
                j += 1
            self.i = j
            return Space(0.25)
        if ch == "~":
            self.i += 1
            return Space(0.3)
        if ch != "\\":
            self.i += 1
            return Char(ch)
        name = self.read_command()
        if name == "left":
            left = self.parse_delim_char()
            body = self.parse_row("\x00right")
            right = self.parse_delim_char()
            return Delim(left, body, right)
        if name in FRAC_COMMANDS:
            num = self.parse_arg()
            den = self.parse_arg()
            return Frac(num, den)
        if name == "sqrt":
            self.skip_ws()
            index = None
            if self.peek() == "[":
                self.i += 1
                index = self.parse_row("]")
            return Sqrt(self.parse_arg(), index)
        if name in TEXT_COMMANDS:
            self.skip_ws()
            if self.peek() == "{":
                depth, j = 0, self.i
                while j < len(self.s):
                    if self.s[j] == "{":
                        depth += 1
                    elif self.s[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                txt = self.s[self.i + 1:j]
                self.i = j + 1
                return Text(txt)
            return Text("")
        if name in SPACE_COMMANDS:
            return Space(SPACE_COMMANDS[name])
        if name in SYMBOL_COMMANDS:
            return Sym(SYMBOL_COMMANDS[name])
        if name in IGNORED_COMMANDS:
            return None
        return Cmd(name)


def parse_latex(text: str) -> Group:
    """Parse one step string into a layout tree (never raises)."""
    return _Parser(text).parse_row()


def unknown_commands(node: Node) -> list[str]:
    """Names of commands the renderer does not understand, anywhere in the tree."""
    out: list[str] = []
    if isinstance(node, Cmd):
        out.append(node.name)
    for child in _children(node):
        out.extend(unknown_commands(child))
    return out


def _children(node: Node) -> list[Node]:
    if isinstance(node, Group):
        return list(node.children)
    if isinstance(node, Frac):
        return [node.num, node.den]
    if isinstance(node, Sqrt):
        return [node.body] + ([node.index] if node.index else [])
    if isinstance(node, Script):
        return [node.base] + [g for g in (node.sup, node.sub) if g is not None]
    if isinstance(node, Delim):
        return [node.body]
    return []
