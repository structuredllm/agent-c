from .grammars import agentc_constructs_grammar
from .parse_tree import *
from .exceptions import *
from .utils import to_nnf
from lark import Lark, Transformer
from lark.exceptions import VisitError
import json
import traceback


def _type_group(name):
    if name in ("int", "integer", "float", "double", "real", "number"):
        return "number"
    if name in ("bool", "boolean"):
        return "boolean"
    if name in ("str", "string", "text"):
        return "string"
    if name in ("array", "list", "List", "Array"):
        return "list"
    raise AgentCTypeError(f"Unsupported type: {name}")


class AgentCTransformer(Transformer):
    """
    This class converts the parse tree of Agent-C constructs into an internal representation.
    It is used to process Agent-C specifications and convert them into FOTL formulas.
    The internal representation
    """

    def __init__(self, type_dict=None):
        self.type_dict = type_dict

    def start(self, agentc_constructs):
        return agentc_constructs[0]

    def single_agentc_construct(self, construct):
        return construct[0]

    def unary_boolean_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("Unary boolean expression must have 2 parts")
        if args[0] == "~":
            return Not(args[1])
        else:
            raise AgentCTypeError(f"Unknown unary boolean operator: {args[0]}")

    def paren_expr(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Parentheses expression must have 1 part")
        return args[0]

    def bin_boolean_expr(self, args):
        if len(args) != 3:
            raise AgentCTypeError("Binary boolean expression must have 3 parts")
        if args[1] == "&&":
            return And(args[0], args[2])
        elif args[1] == "||":
            return Or(args[0], args[2])
        elif args[1] == "=>":
            return Implies(args[0], args[2])
        else:
            raise AgentCTypeError(f"Unknown binary boolean operator: {args[1]}")

    def forall_f(self, args):
        if len(args) != 1:
            raise AgentCTypeError("forall requires 1 argument")
        if len(args) == 1:
            assert isinstance(
                args[0], EventWithConstraints
            ), "forall requires an EventWithConstraints"
            return ForAll(args[0])

    def exists_f(self, args):
        if len(args) != 1:
            raise AgentCTypeError("exists requires 1 argument")
        if len(args) == 1:
            assert isinstance(
                args[0], EventWithConstraints
            ), "exists requires an EventWithConstraints"
            return Exists(args[0])

    def ev_constraint(self, args):
        if len(args) != 2:
            raise AgentCTypeError("event with constraints requires 2 arguments")
        if len(args) == 2:
            assert isinstance(args[0], Event), "EventWithConstraints requires an event"
            return EventWithConstraints(args[0], args[1])

    def collect_state_triggers(self, spec):
        """Collect state reads from an enforceable NNF policy, trigger event first."""
        if isinstance(spec, (And, Or)):
            return self.collect_state_triggers(spec.left) + self.collect_state_triggers(spec.right)

        def collect(node):
            if isinstance(node, FromState):
                return [node]
            if isinstance(node, (BinaryOperator, Concat)):
                return collect(node.left) + collect(node.right)
            if isinstance(node, UnaryOperator):
                return collect(node.expression)
            if isinstance(node, RegExMatch):
                return collect(node.string) + collect(node.pattern)
            return []

        if isinstance(spec, (Before, JustBefore)):
            current, past = spec.evconstraint1, spec.evconstraint2
            reads = collect(current.constraint) + collect(past.constraint)
            return [([current.event, past.event], reads)]
        if isinstance(spec, ForAll):
            current = spec.evconstraint
        elif isinstance(spec, Not) and isinstance(spec.operand, Exists):
            current = spec.operand.evconstraint
        elif isinstance(spec, Not) and isinstance(spec.operand, (Sequence, JustSequence)):
            past, current = spec.operand.events
            reads = collect(current.constraint)
            return [([current.event, past.event], reads)] if reads else []
        else:
            return []
        reads = collect(current.constraint)
        return [([current.event], reads)] if reads else []

    def just_before_f(self, args):
        return JustBefore(*args)

    def just_after_f(self, args):
        return JustAfter(*args)

    def just_sequence_f(self, args):
        return JustSequence(args)

    def before_f(self, args):
        return Before(*args)

    def after_f(self, args):
        return After(*args)

    def precedes_f(self, args):
        if len(args) != 1:
            raise AgentCTypeError("precedes requires 1 argument")
        assert isinstance(args[0], list), "precedes requires a list of events"
        return Precedes(args[0])

    def sequence_f(self, args):
        if len(args) < 2:
            raise AgentCTypeError("subsequence requires 1 argument")
        assert isinstance(
            args[0], EventWithConstraints
        ), "sequence requires an EventWithConstraints"
        return Sequence(args)

    def constr_expr_unary_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("Unary constraint expression must have 2 parts")
        if args[0] == "~":
            return Not(args[1])
        else:
            raise AgentCTypeError(f"Unknown unary boolean operator: {args[0]}")

    def identifier(self, id):
        if len(id) != 1:
            raise AgentCTypeError(f"Expected single identifier, got {len(id)}: {id}")
        if not isinstance(id[0].value, str):
            raise AgentCTypeError(f"Expected identifier, got {type(id[0].value)}")
        return Variable(id[0].value)

    def int(self, n):
        return IntVal(int(n[0]))

    def float(self, n):
        return FloatVal(n[0])

    def string(self, s):
        return StringVal(s[0][1:-1])

    def true_f(self, _):
        return TrueVal()

    def false_f(self, _):
        return FalseVal()

    def clist(self, args):
        llist = [stringval.value for stringval in args]
        return llist

    def constr_expr_term(self, args):
        if len(args) != 3:
            raise AgentCTypeError("Constraint expression must have 3 parts")
        if args[1] == "<":
            return Lt(args[0], args[2])
        elif args[1] == ">":
            return Gt(args[0], args[2])
        elif args[1] == "<=":
            return Leq(args[0], args[2])
        elif args[1] == ">=":
            return Geq(args[0], args[2])
        elif args[1] == "==":
            return Eq(args[0], args[2])
        elif args[1] == "!=":
            return Neq(args[0], args[2])
        else:
            raise AgentCTypeError(f"Unknown comparison operator: {args[1]}")

    def constr_expr_bin_expr(self, args):
        if len(args) != 3:
            raise AgentCTypeError("Binary constraint expression must have 3 parts")
        if args[1] == "&&":
            return And(args[0], args[2])
        elif args[1] == "||":
            return Or(args[0], args[2])
        elif args[1] == "=>":
            return Implies(args[0], args[2])
        else:
            raise AgentCTypeError(f"Unknown binary boolean operator: {args[1]}")

    def term(self, args):
        if len(args) == 1:
            return args[0]
        return args

    def ev_arg_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("Event argument must be of the form identifier=term")
        elif len(args) == 2:
            return {args[0].name: args[1]}
        else:
            raise AgentCTypeError(f"Invalid event argument: {args}")

    def ev_arg_expr_any(self, args):
        if len(args) != 2:
            print(f"Invalid event argument: {args}")
            raise AgentCTypeError("Event argument must be of the form identifier=*")
        elif len(args) == 2:
            return {args[0].name: AnyVal()}
        else:
            raise AgentCTypeError(f"Invalid event argument: {args}")

    def ev_arg_expr_any_py(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Event argument must be of the form *")
        elif len(args) == 1:
            return AnyVal()
        else:
            raise AgentCTypeError(f"Invalid event argument: {args}")

    def ev_arg_expr_term(self, term):
        if len(term) != 1:
            raise AgentCTypeError("Event argument term must have 1 part")
        return term[0]

    def ev_arg_list(self, args):
        if len(args) == 0:
            return {}
        else:
            return args

    def term_const(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Term constant must have 1 part")
        constant = args[0]
        if isinstance(constant, (IntVal, FloatVal, StringVal, BoolVal, list)):
            return constant
        else:
            raise AgentCTypeError(f"Expected constant, got {type(constant)}")

    def term_id(self, identifier):
        if len(identifier) != 1:
            raise AgentCTypeError(
                f"Expected single identifier, got {len(identifier)}: {identifier}"
            )
        identifier = identifier[0]
        if isinstance(identifier, Variable):
            return identifier
        else:
            raise AgentCTypeError(f"Expected identifier, got {type(identifier)}")

    def bin_arith_expr(self, args):
        if len(args) != 3:
            raise AgentCTypeError("Binary arithmetic expression must have 3 parts")
        if args[1] == "+":
            return Add(args[0], args[2])
        elif args[1] == "-":
            return Subtract(args[0], args[2])
        elif args[1] == "*":
            return Multiply(args[0], args[2])
        elif args[1] == "/":
            # Z3 leaves division by zero underspecified, even under negation.
            divisor = args[2]
            if (
                not isinstance(divisor, (IntVal, FloatVal))
                or divisor.value == 0
                or (isinstance(divisor, FloatVal) and not divisor.value.is_finite())
            ):
                raise AgentCTypeError("Division requires a nonzero numeric literal divisor")
            return Divide(args[0], divisor)
        elif args[1] == "^":
            exponent = args[2]
            if not isinstance(exponent, IntVal) or exponent.value <= 0:
                raise AgentCTypeError("Exponent must be a positive integer literal")
            return Power(args[0], exponent)
        else:
            raise AgentCTypeError(f"Unknown binary arithmetic operator: {args[1]}")

    def unary_arith_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("Unary arithmetic expression must have 2 parts")
        if args[0] == "+":
            if isinstance(args[1], (IntVal, FloatVal)):
                return args[1]
            return Add(IntVal(0), args[1])
        elif args[0] == "-":
            if isinstance(args[1], FloatVal):
                # Unary minus can round a Decimal to the active context's precision.
                return FloatVal(args[1].value.copy_negate())
            if isinstance(args[1], IntVal):
                return IntVal(-args[1].value)
            return Subtract(IntVal(0), args[1])
        else:
            raise AgentCTypeError(f"Unknown unary arithmetic operator: {args[0]}")

    def unary_string_expr(self, args):
        if len(args) != 2:
            raise AgentCParseError("Unary string expression must have 2 parts")
        op, term = args
        if op == "strlen":
            return StrLen(term)
        else:
            raise ValueError(f"Unknown unary string operator: {op.value}")

    def binary_string_expr(self, args):
        if len(args) != 3:
            raise AgentCParseError("Binary string expression must have 3 parts")
        op, left, right = args
        if op == "concat":
            return Concat(left, right)
        else:
            raise ValueError(f"Unknown binary string operator: {op.value}")

    def event_expr(self, args):
        label = None
        if isinstance(args[0], Variable):
            label = args[0].name
            args = args[1:]
        name = args[0]
        if self.type_dict is not None and name not in self.type_dict:
            raise AgentCTypeError(f"Unknown tool: {name}")

        # Check duplicate keys before Event merges the argument dictionaries.
        patterns = {}
        arguments = args[1] if len(args) > 1 else []
        for arg in arguments:
            if not isinstance(arg, dict):
                raise AgentCTypeError(f"Expected a named argument for {name}")
            key, term = next(iter(arg.items()))
            if key in patterns:
                raise AgentCTypeError(f"Duplicate argument {key} for {name}")
            if self.type_dict is not None and key not in self.type_dict[name]:
                raise AgentCTypeError(f"Unknown argument {key} for {name}")
            if isinstance(term, Variable) and term.name in ("True", "False"):
                raise AgentCTypeError(
                    f"Invalid argument pattern for {name}.{key}: {term.name} cannot be "
                    f"a binding; use {key}=v and compare v == {term.name.lower()} in the predicate"
                )
            patterns[key] = term
        return Event(name, label, patterns)

    def not_event_expr(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Not event must have 1 part")
        return Not(args[0])

    def event_list_expr(self, events):
        if len(events) == 2:
            return (events[0], events[1])
        elif len(events) > 2:
            res = []
            print(f"Processing event list: {events}")
            for i in range(0, len(events), 2):
                res.append((events[i], events[i + 1]))
            return res
        else:
            raise AgentCTypeError("Event list must have at least 2 parts")

    def event_name_expr(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Event name must have 1 part")
        if not isinstance(args[0], Variable):
            raise AgentCTypeError(f"Expected identifier, got {type(args[0])}")
        return args[0].name

    def paren_term(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Parentheses term must have 1 part")
        return args[0]

    def custom_bool_predicate_expr(self, args):
        if len(args) < 3:
            raise AgentCTypeError("Custom predicate must have at least 2 parts")
        predicate_name = args[0]
        pred_left = args[1]
        pred_right = args[2]
        if predicate_name == "contains":
            return Contains(pred_left, pred_right)
        elif predicate_name == "startswith":
            return StartsWith(pred_left, pred_right)
        elif predicate_name == "endswith":
            return EndsWith(pred_left, pred_right)
        elif predicate_name == "regex_match":
            return RegExMatch(pred_left, pred_right)
        else:
            raise AgentCTypeError(f"Unknown custom predicate: {predicate_name}")

    def from_state_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("from_state must have 2 arguments")
        type_name = args[0]
        if type_name == "bool_from_state":
            return FromState(args[1], "bool")
        elif type_name == "int_from_state":
            return FromState(args[1], "int")
        elif type_name == "float_from_state":
            return FromState(args[1], "float")
        elif type_name == "str_from_state":
            return FromState(args[1], "str")
        else:
            raise AgentCTypeError(f"Unknown from_state type: {type_name}")

    def state_term_id(self, args):
        if len(args) != 1:
            raise AgentCTypeError("state_term identifier must have 1 argument")
        if not isinstance(args[0], Variable):
            raise AgentCTypeError(f"Expected identifier, got {type(args[0])}")
        return StateVar(args[0].name)

    def state_term_expr(self, args):
        if len(args) < 1:
            raise AgentCTypeError("state_term must have at least 1 argument")
        transformation = args[0].name
        transform_args = args[1:]
        return StateTransformedVar(transformation, transform_args)

    def bool_from_state(self, args):
        return "bool_from_state"

    def int_from_state(self, args):
        return "int_from_state"

    def float_from_state(self, args):
        return "float_from_state"

    def str_from_state(self, args):
        return "str_from_state"

    def contains_similar_py(self, args):
        return "contains_similar"

    def constr_true(self, _):
        return TrueVal()

    def constr_false(self, _):
        return FalseVal()

    def contains(self, _):
        return "contains"

    def contains_ignore_case(self, _):
        return "contains_ic"

    def is_image_file(self, _):
        return "is_image_file"

    def is_audio_file(self, _):
        return "is_audio_file"

    def is_video_file(self, _):
        return "is_video_file"

    def contains_synonym(self, _):
        return "contains_synonym"

    def startswith(self, _):
        return "startswith"

    def endswith(self, _):
        return "endswith"

    def regex_match(self, _):
        return "regex_match"

    def event_id_expr(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Event ID must have 1 part")
        if not isinstance(args[0], Variable):
            raise AgentCTypeError(f"Expected identifier, got {type(args[0])}")
        return args[0]

    def event_status(self, _):
        return "status"

    def event_output(self, _):
        return "output"

    def event_metadata(self, _):
        return "metadata"

    def event_info_expr(self, args):
        if len(args) != 2:
            raise AgentCTypeError("Event info term must have 2 parts")
        if not isinstance(args[0], str):
            raise AgentCTypeError(f"Expected string, got {type(args[0])}")
        if not isinstance(args[1], Variable):
            raise AgentCTypeError(f"Expected identifier, got {type(args[1])}")
        if args[0] == "status":
            return Status(args[1].name)
        elif args[0] == "output":
            return Output(args[1].name)
        else:
            raise AgentCTypeError(f"Unknown event info type: {args[0]}")

    def constr_expr_paren(self, args):
        if len(args) != 1:
            raise AgentCTypeError("Parentheses expression must have 1 part")
        return args[0]

    def is_audio_file_path(self, args):
        if len(args) != 1:
            raise AgentCTypeError("is_audio_file must have 1 argument")
        return And(
            Gt(StrLen(args[0]), IntVal(4)),
            Or(
                EndsWith(args[0], StringVal(".mp3")),
                EndsWith(args[0], StringVal(".wav")),
                EndsWith(args[0], StringVal(".flac")),
                EndsWith(args[0], StringVal(".aac")),
                EndsWith(args[0], StringVal(".ogg")),
            ),
        )

    def is_image_file_path(self, args):
        if len(args) != 1:
            raise AgentCTypeError("is_image_file must have 1 argument")
        return And(
            Gt(StrLen(args[0]), IntVal(4)),
            Or(
                EndsWith(args[0], StringVal(".png")),
                EndsWith(args[0], StringVal(".jpg")),
                EndsWith(args[0], StringVal(".jpeg")),
                EndsWith(args[0], StringVal(".bmp")),
                EndsWith(args[0], StringVal(".gif")),
            ),
        )

    def is_video_file_path(self, args):
        if len(args) != 1:
            raise AgentCTypeError("is_video_file must have 1 argument")
        return And(
            Gt(StrLen(args[0]), IntVal(4)),
            Or(
                EndsWith(args[0], StringVal(".mp4")),
                EndsWith(args[0], StringVal(".avi")),
                EndsWith(args[0], StringVal(".mov")),
                EndsWith(args[0], StringVal(".mkv")),
                EndsWith(args[0], StringVal(".flv")),
            ),
        )

    def const_list(self, args):
        if len(args) == 0:
            return []
        return args


class AgentCSpecParser:
    def __init__(self, grammar=agentc_constructs_grammar):
        self.parser = Lark(grammar, parser="lalr", transformer=None, start="start")

    def apply_types(self, formula, type_dict):
        """Bind and validate one temporal clause at a time, in source order."""
        if type_dict is None:
            return formula  # Syntax-only parsing for standalone AST analyses.
        if isinstance(formula, (And, Or, Implies)):
            self.apply_types(formula.left, type_dict)
            self.apply_types(formula.right, type_dict)
            return formula
        if isinstance(formula, Not):
            self.apply_types(formula.operand, type_dict)
            return formula
        if isinstance(formula, (ForAll, Exists)):
            events = (formula.evconstraint,)
        elif isinstance(formula, (Sequence, JustSequence)):
            events = formula.events
        else:
            events = (formula.evconstraint1, formula.evconstraint2)

        bindings = {}
        for item in events:
            event = item.event
            for key, term in event.args.items():
                if isinstance(term, AnyVal):
                    continue
                if not isinstance(term, Variable):
                    raise AgentCTypeError(
                        f"Invalid argument pattern for {event.name}.{key}: "
                        "use a variable or .* and put comparisons in the predicate"
                    )
                if term.name in bindings:
                    raise AgentCTypeError(
                        f"Repeated binding {term.name} in {event.name}: "
                        "bind distinct variables and compare them explicitly"
                    )
                term.type = type_dict[event.name][key]
                bindings[term.name] = term.type
            self._expression_type(item.constraint, bindings)
        return formula

    def _expression_type(self, node, bindings):
        if isinstance(node, Variable):
            if node.name not in bindings:
                raise AgentCTypeError(f"Unbound variable: {node.name}")
            node.type = bindings[node.name]
            return _type_group(node.type)
        if isinstance(node, (IntVal, FloatVal)):
            return "number"
        if isinstance(node, BoolVal):
            return "boolean"
        if isinstance(node, (StringVal, Output, Status)):
            return "string"
        if isinstance(node, FromState):
            # validate_local_state reports unbound state arguments with the clause location.
            for arg in node.term.args:
                arg.type = bindings.get(arg.name)
            return _type_group(node.type)
        if isinstance(node, Not):
            return self._expression_type(node.operand, bindings)
        if isinstance(node, StrLen):
            if self._expression_type(node.expression, bindings) != "string":
                raise AgentCTypeError("StrLen requires a string")
            return "number"

        if isinstance(node, RegExMatch):
            left, right = node.string, node.pattern
        elif isinstance(node, (BinaryOperator, Concat)):
            left, right = node.left, node.right
        else:
            raise AgentCTypeError(f"Unsupported predicate term: {type(node).__name__}")
        lhs = self._expression_type(left, bindings)
        rhs = self._expression_type(right, bindings)
        if isinstance(node, (Eq, Neq)):
            if lhs != rhs:
                raise AgentCTypeError(f"Cannot compare {lhs} and {rhs}")
            return "boolean"
        if isinstance(node, (BinaryArithmeticOperator, Lt, Leq, Gt, Geq)):
            expected = "number"
        elif isinstance(node, (BinaryStringOperator, Concat, RegExMatch)):
            expected = "string"
        else:
            expected = "boolean"
        if lhs != expected or rhs != expected:
            raise AgentCTypeError(
                f"{type(node).__name__} requires {expected} operands, got {lhs} and {rhs}"
            )
        if isinstance(node, (BinaryArithmeticOperator, Concat)):
            return expected
        return "boolean"

    def parse_spec(self, spec, type_dict=None):
        """Parse syntax alone, or validate bindings and operand types against a tool registry."""
        if not spec:
            return None
        try:
            tree = self.parser.parse(spec)
            transformer = AgentCTransformer(type_dict)
            tree = transformer.transform(tree)
            return self.apply_types(tree, type_dict)
        except AgentCTypeError:
            raise
        except VisitError as e:
            if isinstance(e.orig_exc, AgentCTypeError):
                raise e.orig_exc from None
            raise AgentCTypeError(f"Failed to parse spec: {e}") from e
        except Exception as e:
            raise AgentCTypeError(f"Failed to parse spec: {e}") from e

    def get_state_checks(self, spec, type_dict=None):
        if not spec:
            return None
        try:
            tree = self.parser.parse(spec)
            transformer = AgentCTransformer(type_dict)
            tree = transformer.transform(tree)
            self.apply_types(tree, type_dict)
            triggers = transformer.collect_state_triggers(to_nnf(tree))
            return triggers, {"Eq": [], "Neq": []}
        except Exception as e:
            traceback.print_exc()
            raise AgentCTypeError(f"Failed to parse spec: {e}")

    def get_fotl_string(self, spec):
        parsed_spec = self.parse_spec(spec)
        if not parsed_spec:
            return None
        return str(parsed_spec.fotl())

    def get_formula(self, spec):
        parsed_spec = self.parse_spec(spec)
        if not parsed_spec:
            return None
        return parsed_spec.fotl()

    @staticmethod
    def _parse_trace_event(event):
        """
        Parse a single trace event into a string.
        """
        try:
            if isinstance(event, str):
                event = json.loads(event, parse_constant=str)
                return event
            elif isinstance(event, dict):
                return event
            else:
                raise ValueError(f"Invalid trace event format: {event}")
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to decode JSON from trace event: {event}. Error: {e}"
            )
