from abc import ABC, abstractmethod
from decimal import Decimal
from enum import Enum
import z3
from .exceptions import AgentCTypeError
from .regex_parser import RegexParser


class Formula(ABC):

    @abstractmethod
    def __str__(self) -> str:
        """
        Return a string representation of the operator.
        """
        raise NotImplementedError("Subclasses must implement this method.")


class Term(ABC):
    """
    Base class for all terms in the temporal logic.
    """

    @abstractmethod
    def __str__(self) -> str:
        """
        Return a string representation of the term.
        """
        raise NotImplementedError("Subclasses must implement this method.")


class UnaryOperator(Formula):
    """
    Base class for unary operators.
    """

    def __init__(self, expression: Formula):
        self.expression = expression

    @abstractmethod
    def __str__(self):
        pass

    @abstractmethod
    def __repr__(self):
        pass


class BinaryOperator(Formula):
    """
    Base class for binary operators.
    """

    def __init__(self, left: Formula, right: Formula):
        self.left = left
        self.right = right

    @abstractmethod
    def __str__(self):
        pass

    @abstractmethod
    def __repr__(self):
        pass


class UnaryTemporalOperator(UnaryOperator):
    pass


class BinaryTemporalOperator(BinaryOperator):
    pass


class UnaryArithmeticOperator(UnaryOperator):
    pass


class BinaryArithmeticOperator(BinaryOperator):
    pass


class UnaryLogicalOperator(UnaryOperator):
    pass


class BinaryLogicalOperator(BinaryOperator):
    pass


class UnaryStringOperator(UnaryOperator):
    pass


class BinaryStringOperator(BinaryOperator):
    pass


# non temporal operators


class And(BinaryLogicalOperator):
    """
    Operator to check if conditions are all true.
    """

    def __init__(self, left, right, *args):
        if args:
            self.left = left
            self.right = And(right, *args)
        else:
            super().__init__(left, right)

    def __repr__(self):
        return f"({self.left} /\ {self.right})"

    def __str__(self):
        return f"({self.left} /\ {self.right})"

    def _get_ltlf(self):
        return And(self.left._get_ltlf(), self.right._get_ltlf())

    def to_z3(self):
        return z3.simplify(z3.And(self.left.to_z3(), self.right.to_z3()))


class Or(BinaryLogicalOperator):
    """
    Operator to check if at least one of two conditions is true.
    """

    def __init__(self, left, right, *args):
        if args:
            self.left = left
            self.right = Or(right, *args)
        else:
            super().__init__(left, right)

    def __repr__(self):
        return f"({self.left} \/ {self.right})"

    def __str__(self):
        return f"({self.left} \/ {self.right})"

    def _get_ltlf(self):
        return Or(self.left._get_ltlf(), self.right._get_ltlf())

    def to_z3(self):
        return z3.simplify(z3.Or(self.left.to_z3(), self.right.to_z3()))


class Not(UnaryLogicalOperator):
    """
    Operator to check if a condition is not true.
    """

    def __init__(self, expression: Formula):
        self.operand = expression
        super().__init__(expression)

    def __repr__(self):
        return f"(~ {self.expression})"

    def __str__(self):
        return f"(~ {self.expression})"

    def _get_ltlf(self):
        return Not(self.expression._get_ltlf())

    def to_z3(self):
        return z3.simplify(z3.Not(self.expression.to_z3()))


class Implies(BinaryLogicalOperator):
    """
    Operator to check if one condition implies another.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} => {self.right})"

    def __repr__(self):
        return f"({self.left} => {self.right})"

    def to_z3(self):
        return z3.simplify(z3.Implies(self.left.to_z3(), self.right.to_z3()))


class Variable(Term):
    """
    Operator to represent a variable.
    """

    def __init__(self, name, type=None):
        self.name = name
        self.type = type

    def __str__(self):
        return f"{self.name}"

    def __repr__(self):
        return f"{self.name}"

    def __eq__(self, other):
        if isinstance(other, Variable):
            return self.name == other.name
        return False

    def _matching_types(self):
        if self.type is None:
            return []
        elif self.type in ["int", "integer"]:
            return ["int", "integer"]
        elif self.type in ["float", "double", "real"]:
            return ["float", "double", "real"]
        elif self.type in ["bool", "boolean"]:
            return ["bool", "boolean"]
        elif self.type in ["str", "string"]:
            return ["str", "string"]
        else:
            raise ValueError(f"Unsupported variable type: {self.type}")

    def to_z3(self):
        if self.type == "int" or self.type == "integer":
            return z3.Int(self.name)
        elif self.type == "float" or self.type == "double" or self.type == "real":
            return z3.Real(self.name)
        elif self.type == "bool" or self.type == "boolean":
            return z3.Bool(self.name)
        elif self.type == "str" or self.type == "string":
            return z3.String(self.name)
        else:
            raise ValueError(
                f"Unsupported variable type: {self.type}, for variable {self.name}"
            )


class Event(Formula):
    """
    Operator to represent an event with a name and arguments.
    """

    def __init__(self, name, event_id, *args):
        self.name = name
        self.event_id = event_id
        self.args = {}
        # args is like [{"arg1": "value1"}, {"arg2": "value2"}]
        # union them into a single dictionary
        if isinstance(args[0], dict):
            new_args = {}
            for arg in args:
                new_args.update({k: v for k, v in arg.items()})
            self.args = new_args
        else:
            for idx, arg in enumerate(args):
                self.args[f"{self.name}_arg_{idx}"] = arg

        self.status = None
        self.output = None

    def _set_event_id(self, event_id):
        self.event_id = event_id

    def _set_status(self, status):
        self.status = status

    def _set_output(self, output):
        self.output = output

    def __str__(self):
        args_str = (
            ", ".join(f"{k}={v}" for k, v in self.args.items())
            if isinstance(self.args, dict)
            else ", ".join(str(arg) for arg in self.args)
        )
        status_str = f", status={self.status}" if self.status else ""
        output_str = f", output={self.status}" if self.status else ""
        if self.event_id:
            return f"{self.event_id}:{self.name}({args_str}){status_str}{output_str}"
        return f"{self.name}({args_str}){status_str}{output_str}"

    def __repr__(self):
        return self.__str__()


class Eq(BinaryLogicalOperator):
    """
    Operator to check equality between two expressions.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} == {self.right})"

    def __repr__(self):
        return f"({self.left} == {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() == self.right.to_z3())


class Neq(BinaryLogicalOperator):
    """
    Operator to check inequality between two expressions.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} != {self.right})"

    def __repr__(self):
        return f"({self.left} != {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() != self.right.to_z3())


class Leq(BinaryLogicalOperator):
    """
    Operator to check if the left expression is less than or equal to the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} <= {self.right})"

    def __repr__(self):
        return f"({self.left} <= {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() <= self.right.to_z3())


class Geq(BinaryLogicalOperator):
    """
    Operator to check if the left expression is greater than or equal to the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} >= {self.right})"

    def __repr__(self):
        return f"({self.left} >= {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() >= self.right.to_z3())


class Gt(BinaryLogicalOperator):
    """
    Operator to check if the left expression is greater than the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} > {self.right})"

    def __repr__(self):
        return f"({self.left} > {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() > self.right.to_z3())


class Lt(BinaryLogicalOperator):
    """
    Operator to check if the left expression is less than the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} < {self.right})"

    def __repr__(self):
        return f"({self.left} < {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() < self.right.to_z3())


class Add(BinaryArithmeticOperator):
    """
    Operator to add two expressions.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} + {self.right})"

    def __repr__(self):
        return f"({self.left} + {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() + self.right.to_z3())


class Subtract(BinaryArithmeticOperator):
    """
    Operator to subtract the right expression from the left expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} - {self.right})"

    def __repr__(self):
        if self.left.value == 0:
            return f"(-{self.right})"
        return f"({self.left} - {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() - self.right.to_z3())


class Multiply(BinaryArithmeticOperator):
    """
    Operator to multiply two expressions.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} * {self.right})"

    def __repr__(self):
        return f"({self.left} * {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() * self.right.to_z3())


class Divide(BinaryArithmeticOperator):
    """
    Operator to divide the left expression by the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} / {self.right})"

    def __repr__(self):
        return f"({self.left} / {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() / self.right.to_z3())


class Power(BinaryArithmeticOperator):
    """
    Operator to raise the left expression to the power of the right expression.
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"({self.left} ^ {self.right})"

    def __repr__(self):
        return f"({self.left} ^ {self.right})"

    def to_z3(self):
        return z3.simplify(self.left.to_z3() ** self.right.to_z3())


class StrLen(UnaryStringOperator):
    """
    Operator to get the length of a string expression.
    """

    def __init__(self, term):
        self.operand = term
        super().__init__(term)

    def __str__(self):
        return f"strlen({self.operand})"

    def __repr__(self):
        return f"strlen({self.term})"

    def to_z3(self):
        return z3.simplify(z3.Length(self.operand.to_z3()))


class Concat(Term):
    """
    Operator to concatenate two string expressions.
    """

    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __str__(self):
        return f"concat({self.left}, {self.right})"

    def __repr__(self):
        return f"concat({self.left}, {self.right})"

    def to_z3(self):
        return z3.simplify(z3.Concat(self.left.to_z3(), self.right.to_z3()))


class StartsWith(BinaryStringOperator):
    """
    Operator to check if a string expression starts with a given prefix.
    startswith(string, prefix) -> Bool
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"startswith({self.left}, {self.right})"

    def __repr__(self):
        return f"startswith({self.left}, {self.right})"

    def to_z3(self):
        return z3.simplify(z3.PrefixOf(self.left.to_z3(), self.right.to_z3()))


class EndsWith(BinaryStringOperator):
    """
    Operator to check if a string expression ends with a given suffix.
    endswith(string, suffix) -> Bool
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"endswith({self.left}, {self.right})"

    def __repr__(self):
        return f"endswith({self.left}, {self.right})"

    def to_z3(self):
        return z3.simplify(z3.SuffixOf(self.left.to_z3(), self.right.to_z3()))


class Contains(BinaryStringOperator):
    """
    Operator to check if a string expression contains a given substring.
    contains(string, substring) -> Bool
    """

    def __init__(self, left, right):
        super().__init__(left, right)

    def __str__(self):
        return f"contains({self.left}, {self.right})"

    def __repr__(self):
        return f"contains({self.left}, {self.right})"

    def to_z3(self):
        return z3.simplify(z3.Contains(self.left.to_z3(), self.right.to_z3()))


class RegExMatch(Formula):
    """
    Operator to check if a string expression matches a regular expression.
    regex_match(string, pattern) -> Bool
    """

    def __init__(self, left, right, flags=None):
        if not isinstance(right, StringVal):
            raise AgentCTypeError("regex_match requires a string literal pattern")
        self.string = left
        self.pattern = right
        self.flags = flags

    def __str__(self):
        return f"regex_match({self.string}, {self.pattern})"

    def __repr__(self):
        return str(self)

    def to_z3(self):
        string = self.string.to_z3()
        parser = RegexParser()
        pattern = parser.parse(self.pattern.value)
        return z3.simplify(z3.InRe(string, parser.to_z3(pattern, string.ctx)))


class FromState(Formula):
    """
    Operator to get a term from the state at runtime.
    """

    def __init__(self, term, type=None):
        self.term = term
        self.type = type

    def __str__(self):
        return f"{self.type}_from_state({self.term})"

    def __repr__(self):
        return f"{self.type}_from_state({self.term})"

    def to_z3(self):
        raise NotImplementedError("FromState is not implemented in Z3.")

    def get_z3_parts(self):
        z3sort = None
        if self.type in ["int", "integer"]:
            z3sort = "Int"
        elif self.type in ["float", "double", "real"]:
            z3sort = "Real"
        elif self.type in ["bool", "boolean"]:
            z3sort = "Bool"
        elif self.type in ["str", "string"]:
            z3sort = "String"
        else:
            raise ValueError(f"Unsupported variable type: {self.type}")
        if isinstance(self.term, StateVar):
            return ([self.term.name], z3sort)
        elif isinstance(self.term, StateTransformedVar):
            return ((self.term.transformation, self.term.args), z3sort)
        else:
            raise ValueError(f"Unsupported term type for FromState: {type(self.term)}")


class StateVar(Term):
    """
    Class to represent a state variable.
    """

    def __init__(self, name):
        self.name = name

    def __str__(self):
        return f"{self.name}"

    def __repr__(self):
        return f"{self.name}"

    def __eq__(self, other):
        if isinstance(other, StateVar):
            return self.name == other.name
        return False

    def to_z3(self):
        raise NotImplementedError("StateVar is not implemented in Z3.")


class StateTransformedVar(Term):
    """
    Class to represent a transformed state variable.
    """

    def __init__(self, transformation, args):
        self.transformation = transformation
        self.args = args

    def __str__(self):
        return f"{self.transformation}({', '.join(str(arg) for arg in self.args)})"

    def __repr__(self):
        return f"{self.transformation}({', '.join(str(arg) for arg in self.args)})"

    def __eq__(self, other):
        if isinstance(other, StateTransformedVar):
            return (
                self.args == other.args and self.transformation == other.transformation
            )
        return False

    def to_z3(self):
        raise NotImplementedError("StateTransformedVar is not implemented in Z3.")


class BoolVal(Term):
    """
    Class to represent a boolean value.
    """

    @abstractmethod
    def __init__(self):
        pass

    def __str__(self):
        return str(self.value)

    def __repr__(self):
        return str(self.value)

    def __eq__(self, other):
        if isinstance(other, BoolVal):
            return self.value == other.value
        if isinstance(other, bool):
            return self.value == other
        return False


class TrueVal(BoolVal):
    """
    Class to represent a true value.
    """

    def __init__(self):
        self.value = True

    def to_z3(self):
        return z3.BoolVal(self.value)


class FalseVal(BoolVal):
    """
    Class to represent a false value.
    """

    def __init__(self):
        self.value = False

    def to_z3(self):
        return z3.BoolVal(self.value)


class CList(Term):
    """
    Class to represent a list of terms.
    """

    def __init__(self, values):
        self.values = values  # values is a list of Term objects

    def __str__(self):
        return "[" + ", ".join(str(v) for v in self.values) + "]"

    def __repr__(self):
        return "[" + ", ".join(str(v) for v in self.values) + "]"

    def __eq__(self, other):
        if isinstance(other, CList):
            return self.values == other.values
        return False

    def __len__(self):
        return len(self.values)

    def to_z3(self):
        raise NotImplementedError("CList is not implemented in Z3.")


class IntVal(Term):
    """
    Class to represent an integer value.
    """

    def __init__(self, value):
        self.value = int(value)

    def __str__(self):
        return str(self.value)

    def __repr__(self):
        return str(self.value)

    def __eq__(self, other):
        if isinstance(other, IntVal):
            return self.value == other.value
        if isinstance(other, int):
            return self.value == other
        return False

    def to_z3(self):
        return z3.IntVal(self.value)


class FloatVal(Term):
    """An exact decimal literal from a specification."""

    def __init__(self, value):
        self.value = Decimal(str(value))

    def __str__(self):
        return format(self.value, "f")

    def __repr__(self):
        return str(self)

    def __eq__(self, other):
        if isinstance(other, FloatVal):
            return self.value == other.value
        if isinstance(other, float):
            return self.value == Decimal(str(other))
        return False

    def to_z3(self, ctx=None):
        return z3.RealVal(str(self), ctx=ctx)


def _string_value(value, ctx=None):
    # Z3 decodes Unicode escapes in StringVal, even in concrete tool data.
    if any(ord(char) > 0x2FFFF for char in value):
        raise ValueError("String contains a character outside Z3's Unicode range")
    return z3.StringVal(value.replace("\\", r"\u{5c}"), ctx=ctx)


class StringVal(Term):
    """
    Class to represent a string value.
    """

    def __init__(self, value):
        self.value = str(value)

    def __str__(self):
        return f'"{self.value}"'

    def __repr__(self):
        return f'"{self.value}"'

    def __eq__(self, other):
        if isinstance(other, StringVal):
            return self.value == other.value
        if isinstance(other, str):
            return self.value == other
        return False

    def __getitem__(self, index):
        return self.value[index]

    def to_z3(self):
        return _string_value(self.value)


class AnyVal(Term):
    """
    Class to represent a wildcard value that matches any term.
    """

    def __init__(self):
        self.value = ".*"

    def __str__(self):
        return ".*"

    def __repr__(self):
        return ".*"

    def __eq__(self, other):
        return isinstance(other, AnyVal) or isinstance(other, Term)


class Exists(Formula):
    """
    Class to represent the "exists" relation for an event.
    """

    def __init__(self, evconstraint):
        self.evconstraint = evconstraint

    def __str__(self):
        return f"exists({self.evconstraint})"

    def __repr__(self):
        return self.__str__()

    def to_z3(self):
        raise NotImplementedError("Exists is not implemented in Z3.")


class ForAll(Formula):
    """
    Class to represent the "forall" relation for an event.
    """

    def __init__(self, evconstraint):
        self.evconstraint = evconstraint

    def __str__(self):
        return f"forall({self.evconstraint})"

    def __repr__(self):
        return self.__str__()

    def to_z3(self):
        return z3.simplify(self.constraint.to_z3())


class EventWithConstraints(Formula):
    """
    Class to represent an event with associated constraints.
    """

    def __init__(self, event, constraint):
        self.event = event
        self.constraint = constraint

    def __str__(self):
        return f"ev_constraint({self.event}, {self.constraint})"

    def __repr__(self):
        return self.__str__()

    def _get_ltlf(self):
        raise NotImplementedError("EventWithConstraints is not implemented in LTLf.")

    def to_z3(self):
        raise NotImplementedError("EventWithConstraints is not implemented in Z3.")


class After(Formula):
    """Every matching first event requires the second event strictly later."""

    def __init__(self, evconstraint1, evconstraint2):
        self.evconstraint1 = evconstraint1
        self.evconstraint2 = evconstraint2

    def __str__(self):
        return f"after({self.evconstraint1}, {self.evconstraint2})"

    __repr__ = __str__

    def _get_ltlf(self):
        raise NotImplementedError("After is not implemented in LTLf.")

    def to_z3(self):
        raise NotImplementedError("After is not implemented in Z3.")


class Before(Formula):
    """Every matching first event requires the second event strictly earlier."""

    def __init__(self, evconstraint1, evconstraint2):
        self.evconstraint1 = evconstraint1
        self.evconstraint2 = evconstraint2

    def __str__(self):
        return f"before({self.evconstraint1}, {self.evconstraint2})"

    __repr__ = __str__

    def _get_ltlf(self):
        raise NotImplementedError("Before is not implemented in LTLf.")

    def to_z3(self):
        raise NotImplementedError("Before is not implemented in Z3.")


class JustBefore(Formula):
    """Every matching first event requires the second event one step earlier."""

    def __init__(self, evconstraint1, evconstraint2):
        self.evconstraint1 = evconstraint1
        self.evconstraint2 = evconstraint2

    def __str__(self):
        return f"just_before({self.evconstraint1}, {self.evconstraint2})"

    __repr__ = __str__


class JustAfter(Formula):
    """Every matching first event requires the second event one step later."""

    def __init__(self, evconstraint1, evconstraint2):
        self.evconstraint1 = evconstraint1
        self.evconstraint2 = evconstraint2

    def __str__(self):
        return f"just_after({self.evconstraint1}, {self.evconstraint2})"

    __repr__ = __str__


class Precedes(Formula):
    """
    Class to represent the "precedence" relation between a list of events.
    """

    def __init__(self, event_list):
        self.event_list = event_list

    def __str__(self):
        events_str = ", ".join(str(event) for event in self.event_list)
        return f"precedes({events_str})"

    def __repr__(self):
        return self.__str__()

    def _get_ltlf(self):
        raise NotImplementedError("Precedes is not implemented in LTLf.")

    def to_z3(self):
        raise NotImplementedError("Precedes is not implemented in Z3.")


class Sequence(Formula):
    """
    Class to represent the negation of the "sequence" relation for a list of events.
    """

    def __init__(self, event_list):
        self.events = event_list

    def __str__(self):
        events_str = ", ".join(str(event) for event in self.events)
        return f"sequence({events_str})"

    def __repr__(self):
        return self.__str__()

    def _get_ltlf(self):
        """
        Return a FOTL formula representing the negation of the "sequence" relation.
        """
        raise NotImplementedError("sequence is not implemented in LTLf.")


class JustSequence(Formula):
    """There is a contiguous occurrence of all the listed events in order."""

    def __init__(self, event_list):
        self.events = event_list

    def __str__(self):
        return f"just_sequence({', '.join(map(str, self.events))})"

    __repr__ = __str__


class Status(Term):
    """
    Class to represent the status of an event.
    """

    def __init__(self, event_id):
        self.event_id = event_id

    def __str__(self):
        return f"status({self.event_id})"

    def __repr__(self):
        return f"status({self.event_id})"

    def __eq__(self, other):
        if isinstance(other, Status):
            return self.event_id == other.event_id
        return False

    def __hash__(self):
        return hash(self.event_id)


class Output(Term):
    """
    Class to represent the output of an event.
    """

    def __init__(self, event_id):
        self.event_id = event_id

    def __str__(self):
        return f"output({self.event_id})"

    def __repr__(self):
        return f"output({self.event_id})"
