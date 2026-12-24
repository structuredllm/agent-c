from lark import Lark, Transformer, v_args
from typing import Union, List
from z3 import z3

# Grammar for regular expressions
regex_grammar = r"""
    ?start: alternation

    ?alternation: concatenation ("|" concatenation)*

    ?concatenation: repetition+

    ?repetition: atom quantifier?

    quantifier: "*"           -> kleene_star
              | "+"           -> plus
              | "?"           -> question
              | "{" NUMBER "}"          -> exact_count
              | "{" NUMBER "," "}"      -> min_count  
              | "{" NUMBER "," NUMBER "}"  -> range_count

    ?atom: character
         | "."               -> dot
         | "^"               -> start_anchor
         | "$"               -> end_anchor
         | "(" alternation ")" -> group
         | "[" char_class "]"  -> character_class
         | "[^" char_class "]" -> negated_character_class

    char_class: char_range+

    char_range: character "-" character -> range
             | character              -> single_char

    character: /[^|*+?{}()[\]^$.\\]/
             | "\\" ESCAPED_CHAR     -> escaped

    ESCAPED_CHAR: /[\\|*+?{}()[\]^$.\s\d\w]/

    NUMBER: /\d+/
"""


class RegexNode:
    """Base class for regex AST nodes"""

class Character(RegexNode):
    def __init__(self, char: str):
        self.char = char

    def __repr__(self):
        return f"Char({self.char!r})"


class Escaped(RegexNode):
    def __init__(self, char: str):
        self.char = char

    def __repr__(self):
        return f"Escaped({self.char!r})"


class Dot(RegexNode):
    def __repr__(self):
        return "Dot()"


class StartAnchor(RegexNode):
    def __repr__(self):
        return "StartAnchor()"


class EndAnchor(RegexNode):
    def __repr__(self):
        return "EndAnchor()"


class Group(RegexNode):
    def __init__(self, pattern):
        self.pattern = pattern

    def __repr__(self):
        return f"Group({self.pattern!r})"


class Alternation(RegexNode):
    def __init__(self, alternatives: List[RegexNode]):
        self.alternatives = alternatives

    def __repr__(self):
        return f"Alt({self.alternatives!r})"


class Concatenation(RegexNode):
    def __init__(self, parts: List[RegexNode]):
        self.parts = parts

    def __repr__(self):
        return f"Concat({self.parts!r})"


class KleeneStar(RegexNode):
    def __init__(self, pattern):
        self.pattern = pattern

    def __repr__(self):
        return f"Star({self.pattern!r})"


class Plus(RegexNode):
    def __init__(self, pattern):
        self.pattern = pattern

    def __repr__(self):
        return f"Plus({self.pattern!r})"


class Question(RegexNode):
    def __init__(self, pattern):
        self.pattern = pattern

    def __repr__(self):
        return f"Question({self.pattern!r})"


class ExactCount(RegexNode):
    def __init__(self, pattern, count: int):
        self.pattern = pattern
        self.count = count

    def __repr__(self):
        return f"Exact({self.pattern!r}, {self.count})"


class MinCount(RegexNode):
    def __init__(self, pattern, min_count: int):
        self.pattern = pattern
        self.min_count = min_count

    def __repr__(self):
        return f"MinCount({self.pattern!r}, {self.min_count})"


class RangeCount(RegexNode):
    def __init__(self, pattern, min_count: int, max_count: int):
        self.pattern = pattern
        self.min_count = min_count
        self.max_count = max_count

    def __repr__(self):
        return f"RangeCount({self.pattern!r}, {self.min_count}, {self.max_count})"


class CharacterClass(RegexNode):
    def __init__(self, ranges: List, negated: bool = False):
        self.ranges = ranges
        self.negated = negated

    def __repr__(self):
        return f"CharClass({self.ranges!r}, negated={self.negated})"


class CharRange(RegexNode):
    def __init__(self, start: str, end: str):
        self.start = start
        self.end = end

    def __repr__(self):
        return f"Range({self.start!r}, {self.end!r})"


@v_args(inline=True)
class RegexTransformer(Transformer):
    def character(self, char):
        return Character(str(char))

    def escaped(self, char):
        # Only literal escapes are supported, including inside character classes.
        if char.isalnum():
            raise ValueError(f"Unsupported regex escape: \\{char}")
        return Escaped(str(char))

    def dot(self):
        return Dot()

    def start_anchor(self):
        return StartAnchor()

    def end_anchor(self):
        return EndAnchor()

    def group(self, pattern):
        return Group(pattern)

    def alternation(self, *alternatives):
        if len(alternatives) == 1:
            return alternatives[0]
        return Alternation(list(alternatives))

    def concatenation(self, *parts):
        if len(parts) == 1:
            return parts[0]
        return Concatenation(list(parts))

    def kleene_star(self):
        return lambda pattern: KleeneStar(pattern)

    def plus(self):
        return lambda pattern: Plus(pattern)

    def question(self):
        return lambda pattern: Question(pattern)

    def exact_count(self, count):
        count = int(count)
        if count > 0x7FFFFFFF:
            raise ValueError(f"Invalid regex repetition count: {count}")
        return lambda pattern: ExactCount(pattern, count)

    def min_count(self, min_count):
        lo = int(min_count)
        if lo > 0x7FFFFFFF:
            raise ValueError(f"Invalid regex repetition minimum: {lo}")
        return lambda pattern: MinCount(pattern, lo)

    def range_count(self, min_count, max_count):
        lo, hi = int(min_count), int(max_count)
        # Larger bounds wrap to negative or smaller values in Z3.
        if lo > hi or hi > 0x7FFFFFFF:
            raise ValueError(f"Invalid regex repetition bounds: {lo}, {hi}")
        return lambda pattern: RangeCount(pattern, lo, hi)

    def repetition(self, atom, quantifier=None):
        if quantifier is None:
            return atom
        return quantifier(atom)

    def character_class(self, ranges):
        return CharacterClass(list(ranges))

    def negated_character_class(self, ranges):
        return CharacterClass(list(ranges), negated=True)

    def single_char(self, char):
        return char

    def range(self, start, end):
        if start.char > end.char:
            raise ValueError(f"Invalid character range: {start.char}-{end.char}")
        return CharRange(start.char, end.char)
    
    def char_class(self, *ranges):
        return ranges


class RegexParser:
    def __init__(self):
        self.parser = Lark(regex_grammar, parser="lalr", transformer=RegexTransformer())

    def parse(self, regex_string: str) -> RegexNode:
        """Parse a regex string into an AST"""
        if any(ord(char) > 0x2FFFF for char in regex_string):
            raise ValueError("Regex contains a character outside Z3's Unicode range")
        try:
            return self.parser.parse(regex_string)
        except Exception as e:
            raise ValueError(f"Failed to parse regex '{regex_string}': {e}")

    def to_python_regex(self, node: RegexNode) -> str:
        """Convert AST back to Python regex string (for verification)"""
        if isinstance(node, Character):
            # Escape special regex characters
            if node.char in r"\.^$*+?{}[]|()":
                return "\\" + node.char
            return node.char

        elif isinstance(node, Escaped):
            return "\\" + node.char

        elif isinstance(node, Dot):
            return "."

        elif isinstance(node, StartAnchor):
            return "^"

        elif isinstance(node, EndAnchor):
            return "$"

        elif isinstance(node, Group):
            return "(" + self.to_python_regex(node.pattern) + ")"

        elif isinstance(node, Alternation):
            return "|".join(self.to_python_regex(alt) for alt in node.alternatives)

        elif isinstance(node, Concatenation):
            return "".join(self.to_python_regex(part) for part in node.parts)

        elif isinstance(node, KleeneStar):
            return self.to_python_regex(node.pattern) + "*"

        elif isinstance(node, Plus):
            return self.to_python_regex(node.pattern) + "+"

        elif isinstance(node, Question):
            return self.to_python_regex(node.pattern) + "?"

        elif isinstance(node, ExactCount):
            return self.to_python_regex(node.pattern) + f"{{{node.count}}}"

        elif isinstance(node, MinCount):
            return self.to_python_regex(node.pattern) + f"{{{node.min_count},}}"

        elif isinstance(node, RangeCount):
            return (
                self.to_python_regex(node.pattern)
                + f"{{{node.min_count},{node.max_count}}}"
            )

        elif isinstance(node, CharacterClass):
            prefix = "[^" if node.negated else "["
            ranges = []
            for r in node.ranges:
                if isinstance(r, CharRange):
                    ranges.append(f"{r.start}-{r.end}")
                else:  # single character
                    ranges.append(self.to_python_regex(r))
            return prefix + "".join(ranges) + "]"

        else:
            raise ValueError(f"Unknown node type: {type(node)}")

    def to_z3(self, node: RegexNode, ctx=None, *, at_start=True, at_end=True) -> z3.ReRef:
        """Encode a full-string match. Anchors are redundant only at known boundaries."""
        if isinstance(node, (Character, Escaped)):
            return z3.Re(node.char, ctx=ctx)

        elif isinstance(node, Dot):
            return z3.AllChar(z3.ReSort(z3.StringSort(ctx=ctx)), ctx=ctx)

        elif isinstance(node, StartAnchor):
            if not at_start:
                raise ValueError("Regex anchor ^ requires the start of the string")
            return z3.Re("", ctx=ctx)

        elif isinstance(node, EndAnchor):
            if not at_end:
                raise ValueError("Regex anchor $ requires the end of the string")
            return z3.Re("", ctx=ctx)

        elif isinstance(node, (KleeneStar, Plus, Question, ExactCount, RangeCount, MinCount)):
            pattern = self.to_z3(node.pattern, ctx, at_start=False, at_end=False)
            if isinstance(node, KleeneStar):
                return z3.Star(pattern)
            if isinstance(node, Plus):
                return z3.Plus(pattern)
            if isinstance(node, Question):
                return z3.Option(pattern)
            if isinstance(node, MinCount):
                return z3.Loop(pattern, node.min_count)
            if isinstance(node, ExactCount):
                lo = hi = node.count
            else:
                lo, hi = node.min_count, node.max_count
            # Z3 interprets an upper bound of zero as unbounded, not {0,0}.
            return z3.Re("", ctx=ctx) if hi == 0 else z3.Loop(pattern, lo, hi)

        elif isinstance(node, Concatenation):
            if not node.parts:
                return z3.Re("", ctx=ctx)
            return z3.Concat(*[
                self.to_z3(
                    part, ctx,
                    at_start=at_start and i == 0,
                    at_end=at_end and i == len(node.parts) - 1,
                )
                for i, part in enumerate(node.parts)
            ])

        elif isinstance(node, Alternation):
            if not node.alternatives:
                return z3.Re("", ctx=ctx)
            return z3.Union(*[
                self.to_z3(alt, ctx, at_start=at_start, at_end=at_end)
                for alt in node.alternatives
            ])

        elif isinstance(node, Group):
            return self.to_z3(node.pattern, ctx, at_start=at_start, at_end=at_end)

        elif isinstance(node, CharacterClass):
            ranges = []
            for r in node.ranges:
                if isinstance(r, CharRange):
                    ranges.append(z3.Range(r.start, r.end, ctx=ctx))
                else:  # single character
                    ranges.append(z3.Re(r.char, ctx=ctx))
            chars = z3.Union(*ranges)
            if node.negated:
                # Complement alone would also match empty and multi-character strings.
                return z3.Intersect(z3.AllChar(chars.sort(), ctx=ctx), z3.Complement(chars))
            return chars

        else:
            raise ValueError(f"Unknown node type: {type(node)}")
