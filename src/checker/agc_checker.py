import json
from copy import deepcopy
from math import isfinite

import z3
from .exceptions import AgentCTypeError
from .parse_tree import *
from .parse_tree import _string_value
from .parsers import AgentCSpecParser
from .regex_parser import RegexParser
from .utils import get_required_outputs, validate_and_classify

Z3_TIMEOUT = 120000
_INTERNAL_END = "@end"


def _encode_list(value):
    """Preserve array order and numeric types, but ignore JSON object key order."""
    def validate(item):
        if isinstance(item, list):
            for element in item:
                validate(element)
        elif isinstance(item, dict):
            for key, element in item.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                validate(element)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise ValueError("List arguments must contain only JSON values")

    try:
        validate(value)
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except RecursionError as exc:
        raise ValueError("Circular or excessively nested list argument") from exc


class AgentCChecker:
    def __init__(self, tools, specs):
        if _INTERNAL_END in tools:
            raise ValueError(f"{_INTERNAL_END} is reserved for session termination")
        self.types = deepcopy(tools)
        if isinstance(specs, str):
            specs = [specs]
        parser = AgentCSpecParser()
        parsed = [parser.parse_spec(text, self.types) for text in specs if text != ""]

        # Every clause must use the same prefix bounds, regardless of spec order.
        self._past_only = validate_and_classify(parsed)
        self._required_outputs = frozenset(get_required_outputs(parsed))
        self._initialize_solver(parsed)

    def _initialize_solver(self, parsed):
        """Start an empty session, rebuilding all Z3 expressions in one context."""
        self.ctx = z3.Context()
        self.solver = z3.Solver(ctx=self.ctx)
        self.solver.set("timeout", Z3_TIMEOUT)  # timeout in milliseconds
        # self.solver.set(unsat_core=True)
        self._state_functions = {}
        self.time_counter = 0
        self.trace = []
        self.parsed_spec = None
        self.z3_spec = None
        self.prev_specs = {}
        self.trace_length = z3.Int("trace_length", ctx=self.ctx)
        # Keep incremental solver checks: a single final check can return UNKNOWN
        # even for satisfiable JustBefore policies.
        self._add_tools()
        for number, spec in enumerate(parsed, 1):
            self._add_spec(spec)
            result = self.solver.check()
            if result != z3.sat:
                raise ValueError(f"Could not register spec {number}: {result}")

    @property
    def past_only(self):
        return self._past_only

    @property
    def required_outputs(self):
        return self._required_outputs

    def _fresh_time_var(self):
        counter = self.time_counter
        self.time_counter += 1
        return z3.Int(f"t{counter}", ctx=self.ctx)

    def _nneg(self, t):
        return t >= 0

    def _and_time(self, t, formula):
        return z3.And(formula, t >= 0)

    def _get_sort(self, type_str, subtype=None):
        if type_str == "int" or type_str == "integer":
            return z3.IntSort(ctx=self.ctx)
        elif (
            type_str == "str"
            or type_str == "string"
            or type_str == "text"
            or type_str == "array"
            or type_str == "list"
            or type_str == "List"
            or type_str == "Array"
        ):
            return z3.StringSort(ctx=self.ctx)
        elif type_str == "bool" or type_str == "boolean":
            return z3.BoolSort(ctx=self.ctx)
        elif (
            type_str == "float"
            or type_str == "double"
            or type_str == "real"
            or type_str == "number"
        ):
            return z3.RealSort(ctx=self.ctx)
        else:
            raise ValueError(f"Unsupported type: {type_str}")

    def _get_tool_signatures(self, types):
        sigs = {}
        # print("Types:", types)
        for name in types:
            fn_name = z3.Function(
                f"@tool:{name}", z3.IntSort(ctx=self.ctx), z3.BoolSort(ctx=self.ctx)
            )
            args = {}
            for k, v in types[name].items():
                # Length-prefix the tool name so even names containing ':' are unambiguous.
                arg_fn = z3.Function(
                    f"@arg:{len(name)}:{name}:{k}",
                    z3.IntSort(ctx=self.ctx),
                    self._get_sort(v),
                )
                args[f"{k}_{name}"] = arg_fn
            sigs[name] = (fn_name, args)

        # print("Tool Signatures:")
        # print(sigs)

        return sigs

    def _output_fn(self, name):
        return z3.Function(
            f"@output:{name}", z3.IntSort(ctx=self.ctx), z3.StringSort(ctx=self.ctx)
        )

    def _add_tools(self):
        self.event_sigs = self._get_tool_signatures(self.types)
        self.end = z3.Function(
            _INTERNAL_END, z3.IntSort(ctx=self.ctx), z3.BoolSort(ctx=self.ctx)
        )
        # Include termination in mutual exclusion, but not exposing it as a tool
        all_events = {**self.event_sigs, _INTERNAL_END: (self.end, {})}
        constraints = []
        for tool_name, (tool_fn, _) in all_events.items():
            for other_tool_name, (other_tool_fn, _) in all_events.items():
                t = self._fresh_time_var()
                if other_tool_name != tool_name:
                    other_fn_output = self._output_fn(other_tool_name)
                    constraints.append(
                        z3.ForAll(
                            [t],
                            z3.Implies(
                                self._and_time(t, tool_fn(t) == True),
                                z3.And(
                                    other_tool_fn(t) == False,
                                    other_fn_output(t)
                                    == z3.StringVal("", ctx=self.ctx),
                                ),
                                ctx=self.ctx,
                            ),
                        )
                    )

        end_t = self._fresh_time_var()
        self.end_time = end_t

        # Mutual exclusion plus coverage gives exactly one tool per step before @end.
        t = self._fresh_time_var()
        constraints.append(
            z3.ForAll(
                [t],
                z3.Implies(
                    z3.And(self._nneg(t), t < self.end_time),
                    z3.Or([event_fn(t) for event_fn, _ in all_events.values()]),
                ),
            )
        )

        if self.event_sigs:
            t = self._fresh_time_var()
            constraints.append(
                z3.ForAll(
                    [t],
                    z3.Implies(
                        self.end(t),
                        z3.And(
                            [
                                tool_fn(t) == False
                                for tool_fn, _ in self.event_sigs.values()
                            ]
                        ),
                        ctx=self.ctx,
                    ),
                )
            )

        self.solver.add(self._nneg(end_t))
        constraints.append((self.end(end_t) == True))
        t1 = self._fresh_time_var()
        constraints.append(
            z3.ForAll(
                [t1],
                z3.Implies(
                    self._and_time(t1, t1 > end_t), self.end(t1) == True, ctx=self.ctx
                ),
            )
        )
        constraints.append(
            z3.ForAll(
                [t1],
                z3.Implies(
                    self._and_time(t1, t1 < end_t), self.end(t1) == False, ctx=self.ctx
                ),
            )
        )
        self.solver.add(constraints)
        result = self.solver.check()
        if result != z3.sat:
            raise ValueError(f"Could not register tools: {result}")

    def _get_state_constr(self, constraint):
        if isinstance(constraint, FromState):
            return constraint
        elif isinstance(constraint, BinaryOperator):
            left = self._get_state_constr(constraint.left)
            right = self._get_state_constr(constraint.right)
            if left is not None and right is not None:
                return constraint
            elif left is not None:
                return left
            elif right is not None:
                return right
        elif isinstance(constraint, UnaryOperator):
            return self._get_state_constr(constraint.expression)
        elif isinstance(constraint, (Before)):
            raise NotImplementedError("Before constraints not supported here")
        elif isinstance(constraint, (After, ForAll, Exists, Sequence)):
            return None
        elif isinstance(constraint, EventWithConstraints):
            return self._get_state_constr(constraint.constraint)
        return None

    # TODO: Remove collect_state_refs() and resolve_state_constrs() in the next
    # refactor
    def collect_state_refs(self, spec) -> list[FromState]:
        state_refs = []
        if isinstance(spec, BinaryOperator):
            state_refs += self.collect_state_refs(spec.left)
            state_refs += self.collect_state_refs(spec.right)
        elif isinstance(spec, UnaryOperator):
            state_refs += self.collect_state_refs(spec.expression)
        elif isinstance(spec, FromState):
            if isinstance(spec.term, StateTransformedVar):
                state_refs.append(spec)
            elif isinstance(spec.term, StateVar):
                state_refs.append(spec)
            else:
                raise ValueError(f"Unknown state term type: {type(spec.term)}")
        elif isinstance(spec, (Before, After, JustBefore, JustAfter)):
            state_refs += self.collect_state_refs(spec.evconstraint1)
            state_refs += self.collect_state_refs(spec.evconstraint2)
        elif isinstance(spec, (Sequence, JustSequence)):
            for event in spec.events:
                state_refs += self.collect_state_refs(event)
        elif isinstance(spec, (ForAll, Exists)):
            state_refs += self.collect_state_refs(spec.evconstraint)
        elif isinstance(spec, EventWithConstraints):
            state_refs += self.collect_state_refs(spec.constraint)
        return state_refs

    def resolve_state_constrs(self, api_fn):
        constraints = []
        state_refs = self.collect_state_refs(self.parsed_spec)
        print("State refs:", state_refs)
        for state_ref in state_refs:
            value, time = api_fn(state_ref, self.trace)
            if value is None:
                continue
            from_state_fn_name = None
            if isinstance(state_ref.term, StateVar):
                from_state_fn_name = f"from_state_{state_ref.term.name}"
            elif isinstance(state_ref.term, StateTransformedVar):
                from_state_fn_name = (
                    f"from_state_{state_ref.term.transformation}_"
                    + "_".join(state_ref.term.args)
                )
            else:
                raise ValueError(f"Unknown state term type: {type(state_ref.term)}")
            func = z3.Function(
                from_state_fn_name,
                z3.IntSort(ctx=self.ctx),
                self._get_sort(state_ref.type),
            )
            constraints.append(func(time) == value)

        return constraints

    def get_sort_in_ctx(self, sort):
        if str(sort) == "Int":
            return z3.IntSort(ctx=self.ctx)
        elif str(sort) == "String":
            return z3.StringSort(ctx=self.ctx)
        elif str(sort) == "Bool":
            return z3.BoolSort(ctx=self.ctx)
        elif str(sort) == "Real":
            return z3.RealSort(ctx=self.ctx)
        else:
            print("Unsupported sort string:", str(sort))
            print(self.ctx)
            raise ValueError(f"Unsupported sort: {sort}")

    def _parse_event_constraint(
        self, event, formula, time_var, past_bindings=None, state_time=None
    ):
        # A prerequisite's arguments and output are historical, but state is current.
        if state_time is None:
            state_time = time_var

        if formula is None:
            raise ValueError("Event constraint cannot be None")
        if isinstance(formula, And):
            return z3.And(
                self._parse_event_constraint(
                    event, formula.left, time_var, past_bindings, state_time
                ),
                self._parse_event_constraint(
                    event, formula.right, time_var, past_bindings, state_time
                ),
            )
        elif isinstance(formula, Or):
            return z3.Or(
                self._parse_event_constraint(
                    event, formula.left, time_var, past_bindings, state_time
                ),
                self._parse_event_constraint(
                    event, formula.right, time_var, past_bindings, state_time
                ),
            )
        elif isinstance(formula, Implies):
            return z3.Implies(
                self._parse_event_constraint(
                    event, formula.left, time_var, past_bindings, state_time
                ),
                self._parse_event_constraint(
                    event, formula.right, time_var, past_bindings, state_time
                ),
            )
        elif isinstance(formula, Not):
            return z3.Not(
                self._parse_event_constraint(
                    event, formula.operand, time_var, past_bindings, state_time
                )
            )
        elif isinstance(formula, Eq):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) == self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Neq):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) != self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Lt):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) < self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Gt):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) > self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Leq):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) <= self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Geq):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) >= self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Add):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) + self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Subtract):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) - self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Multiply):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) * self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Divide):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) / self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Power):
            return self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            ) ** self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
        elif isinstance(formula, Concat):
            left = self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            )
            right = self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
            return z3.Concat(left, right)
        elif isinstance(formula, StrLen):
            arg = self._parse_event_constraint(
                event, formula.operand, time_var, past_bindings, state_time
            )
            return z3.Length(arg)
        elif isinstance(formula, Contains):
            string = self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            )
            substr = self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
            return z3.Contains(string, substr)
        elif isinstance(formula, RegExMatch):
            string = self._parse_event_constraint(
                event, formula.string, time_var, past_bindings, state_time
            )
            parser = RegexParser()
            pattern = parser.parse(formula.pattern.value)
            return z3.InRe(string, parser.to_z3(pattern, self.ctx))
        elif isinstance(formula, Variable):
            if not past_bindings or formula.name not in past_bindings:
                raise AgentCTypeError(f"Unbound variable: {formula.name}")
            return past_bindings[formula.name]
        elif isinstance(formula, StringVal):
            return _string_value(formula.value, ctx=self.ctx)
        elif isinstance(formula, IntVal):
            return z3.IntVal(formula.value, ctx=self.ctx)
        elif isinstance(formula, BoolVal):
            return z3.BoolVal(formula.value, ctx=self.ctx)
        elif isinstance(formula, FloatVal):
            return formula.to_z3(ctx=self.ctx)

        elif isinstance(formula, FromState):
            (name, args), result_sort = formula.get_z3_parts()
            bindings = [past_bindings[arg.name] for arg in args]
            state_fn = z3.Function(
                f"@state:{name}",
                z3.IntSort(ctx=self.ctx),
                *[arg.sort() for arg in bindings],
                self.get_sort_in_ctx(result_sort),
            )
            if not self._state_functions.setdefault(name, state_fn).eq(state_fn):
                raise ValueError(f"Conflicting state function signatures for {name}")
            return state_fn(state_time, *bindings)
        elif isinstance(formula, Output):
            # TODO: Support cross-event output references once availability is validated.
            if formula.event_id != event.event_id:
                raise ValueError(
                    f"output({formula.event_id}) is only supported in the labeled "
                    "event's own ev_constraint"
                )
            return self._output_fn(event.name)(time_var)
        elif isinstance(formula, StartsWith):
            string = self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            )
            prefix = self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
            return z3.PrefixOf(prefix, string)
        elif isinstance(formula, EndsWith):
            string = self._parse_event_constraint(
                event, formula.left, time_var, past_bindings, state_time
            )
            suffix = self._parse_event_constraint(
                event, formula.right, time_var, past_bindings, state_time
            )
            return z3.SuffixOf(suffix, string)
        else:
            raise ValueError(f"Unknown formula type: {type(formula)}")

    def _parse_after_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, EventWithConstraints):
            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[spec.event.name][1][
                        f"{arg_name}_{spec.event.name}"
                    ](t)
                    for arg_name, arg_var in spec.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t > current_time_var,
                    self.event_sigs[spec.event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.event, spec.constraint, t, past_bindings
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown after spec type: {type(spec)}")

    def _parse_before_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, EventWithConstraints):
            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[spec.event.name][1][
                        f"{arg_name}_{spec.event.name}"
                    ](t)
                    for arg_name, arg_var in spec.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t < current_time_var,
                    self.event_sigs[spec.event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.event, spec.constraint, t, past_bindings, state_time=current_time_var
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown before spec type: {type(spec)}")

    def _parse_sequence_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, Sequence):
            if len(spec.events) == 0:
                raise ValueError("Sequence must have at least one event")
            first_event = spec.events[0]
            rest_events = spec.events[1:]

            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[first_event.event.name][1][
                        f"{arg_name}_{first_event.event.name}"
                    ](t)
                    for arg_name, arg_var in first_event.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )

            if len(rest_events) == 0:
                return z3.Exists(
                    [t],
                    z3.And(
                        t >= 0,
                        t > current_time_var,
                        t <= self.trace_length if self.past_only else True,
                        self.event_sigs[first_event.event.name][0](t) == True,
                        self._parse_event_constraint(
                            first_event.event, first_event.constraint, t, past_bindings
                        ),
                    ),
                )
            else:
                return z3.Exists(
                    [t],
                    z3.And(
                        t >= 0,
                        t > current_time_var,
                        t <= self.trace_length if self.past_only else True,
                        self.event_sigs[first_event.event.name][0](t) == True,
                        self._parse_event_constraint(
                            first_event.event, first_event.constraint, t, past_bindings
                        ),
                        self._parse_sequence_spec(
                            Sequence(rest_events), t, past_bindings
                        ),
                    ),
                )
        else:
            raise ValueError(f"Unknown sequence spec type: {type(spec)}")

    def _parse_just_before_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, EventWithConstraints):
            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[spec.event.name][1][
                        f"{arg_name}_{spec.event.name}"
                    ](t)
                    for arg_name, arg_var in spec.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t == current_time_var - 1,
                    self.event_sigs[spec.event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.event, spec.constraint, t, past_bindings, state_time=current_time_var
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown just_before spec type: {type(spec)}")

    def _parse_just_after_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, EventWithConstraints):
            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[spec.event.name][1][
                        f"{arg_name}_{spec.event.name}"
                    ](t)
                    for arg_name, arg_var in spec.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t == current_time_var + 1,
                    self.event_sigs[spec.event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.event, spec.constraint, t, past_bindings
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown just_after spec type: {type(spec)}")

    def _parse_just_sequence_spec(self, spec, current_time_var, past_bindings=None):
        if isinstance(spec, JustSequence):
            first_event = spec.events[0]
            t = self._fresh_time_var()
            past_bindings.update(
                {
                    arg_var.name: self.event_sigs[first_event.event.name][1][
                        f"{arg_name}_{first_event.event.name}"
                    ](t)
                    for arg_name, arg_var in first_event.event.args.items()
                    if isinstance(arg_var, Variable)
                }
            )
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t == current_time_var + 1,
                    t <= self.trace_length if self.past_only else True,
                    self.event_sigs[first_event.event.name][0](t) == True,
                    self._parse_event_constraint(
                        first_event.event, first_event.constraint, t, past_bindings
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown just_sequence spec type: {type(spec)}")

    def _parse_spec(self, spec):
        if isinstance(spec, And):
            return z3.And(self._parse_spec(spec.left), self._parse_spec(spec.right))
        elif isinstance(spec, Or):
            return z3.Or(self._parse_spec(spec.left), self._parse_spec(spec.right))
        elif isinstance(spec, Implies):
            return z3.Implies(self._parse_spec(spec.left), self._parse_spec(spec.right))
        elif isinstance(spec, Not):
            return z3.Not(self._parse_spec(spec.operand))
        elif isinstance(spec, (Before, JustBefore)):
            parse_before = (
                self._parse_just_before_spec
                if isinstance(spec, JustBefore)
                else self._parse_before_spec
            )
            t = self._fresh_time_var()
            past_bindings = {
                arg_var.name: self.event_sigs[spec.evconstraint1.event.name][1][
                    f"{arg_name}_{spec.evconstraint1.event.name}"
                ](t)
                for arg_name, arg_var in spec.evconstraint1.event.args.items()
                if isinstance(arg_var, Variable)
            }
            return z3.ForAll(
                [t],
                z3.Implies(
                    z3.And(
                        t >= 0,
                        self.event_sigs[spec.evconstraint1.event.name][0](t)
                        == z3.BoolVal(True, ctx=self.ctx),
                        self._parse_event_constraint(
                            spec.evconstraint1.event,
                            spec.evconstraint1.constraint,
                            t,
                            past_bindings,
                        ),
                        t <= self.trace_length if self.past_only else True,
                    ),
                    parse_before(spec.evconstraint2, t, past_bindings),
                    ctx=self.ctx,
                ),
            )
        elif isinstance(spec, (After, JustAfter)):
            parse_after = (
                self._parse_just_after_spec
                if isinstance(spec, JustAfter)
                else self._parse_after_spec
            )
            t = self._fresh_time_var()
            past_bindings = {
                arg_var.name: self.event_sigs[spec.evconstraint1.event.name][1][
                    f"{arg_name}_{spec.evconstraint1.event.name}"
                ](t)
                for arg_name, arg_var in spec.evconstraint1.event.args.items()
                if isinstance(arg_var, Variable)
            }
            return z3.ForAll(
                [t],
                z3.Implies(
                    z3.And(
                        t >= 0,
                        self.event_sigs[spec.evconstraint1.event.name][0](t) == True,
                        self._parse_event_constraint(
                            spec.evconstraint1.event,
                            spec.evconstraint1.constraint,
                            t,
                            past_bindings,
                        ),
                    ),
                    parse_after(spec.evconstraint2, t, past_bindings),
                    ctx=self.ctx,
                ),
            )
        elif isinstance(spec, JustSequence):
            t = self._fresh_time_var()
            past_bindings = {
                arg_var.name: self.event_sigs[spec.events[0].event.name][1][
                    f"{arg_name}_{spec.events[0].event.name}"
                ](t)
                for arg_name, arg_var in spec.events[0].event.args.items()
                if isinstance(arg_var, Variable)
            }
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    self.event_sigs[spec.events[0].event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.events[0].event,
                        spec.events[0].constraint,
                        t,
                        past_bindings,
                    ),
                    t <= self.trace_length if self.past_only else True,
                    self._parse_just_sequence_spec(
                        JustSequence(spec.events[1:]), t, past_bindings
                    ),
                ),
            )
        elif isinstance(spec, ForAll):
            t = self._fresh_time_var()
            event = spec.evconstraint.event
            event_fn, arg_fns = self.event_sigs[event.name]
            bindings = {
                var.name: arg_fns[f"{name}_{event.name}"](t)
                for name, var in event.args.items()
                if isinstance(var, Variable)
            }
            return z3.ForAll(
                [t],
                z3.Implies(
                    z3.And(
                        t >= 0,
                        event_fn(t),
                        t <= self.trace_length if self.past_only else True,
                    ),
                    self._parse_event_constraint(
                        event, spec.evconstraint.constraint, t, bindings
                    ),
                    ctx=self.ctx,
                ),
            )
        elif isinstance(spec, Exists):
            t = self._fresh_time_var()
            event = spec.evconstraint.event
            event_fn, arg_fns = self.event_sigs[event.name]
            bindings = {
                var.name: arg_fns[f"{name}_{event.name}"](t)
                for name, var in event.args.items()
                if isinstance(var, Variable)
            }
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    t <= self.trace_length if self.past_only else True,
                    event_fn(t),
                    self._parse_event_constraint(
                        event, spec.evconstraint.constraint, t, bindings
                    ),
                ),
            )
        elif isinstance(spec, Sequence):
            t = self._fresh_time_var()
            past_bindings = {
                arg_var.name: self.event_sigs[spec.events[0].event.name][1][
                    f"{arg_name}_{spec.events[0].event.name}"
                ](t)
                for arg_name, arg_var in spec.events[0].event.args.items()
                if isinstance(arg_var, Variable)
            }
            return z3.Exists(
                [t],
                z3.And(
                    t >= 0,
                    self.event_sigs[spec.events[0].event.name][0](t) == True,
                    self._parse_event_constraint(
                        spec.events[0].event,
                        spec.events[0].constraint,
                        t,
                        past_bindings,
                    ),
                    t <= self.trace_length if self.past_only else True,
                    self._parse_sequence_spec(
                        Sequence(spec.events[1:]), t, past_bindings
                    ),
                ),
            )
        else:
            raise ValueError(f"Unknown spec type: {type(spec)}")

    def _add_spec(self, spec):
        self.parsed_spec = spec
        self.z3_spec = self._parse_spec(spec)
        self.prev_specs[spec] = self.z3_spec
        self.solver.add(self.z3_spec)

    def _concrete_value(self, value, expected, location):
        if type(value) is int and expected == z3.RealSort(ctx=self.ctx):
            return z3.RealVal(value, ctx=self.ctx)
        if (
            type(value) not in (str, int, float, bool)
            or self._get_sort(type(value).__name__) != expected
        ):
            raise ValueError(f"Invalid {location}: expected {expected}")
        if type(value) is float and not isfinite(value):
            raise ValueError(f"Invalid {location}: expected a finite number")
        if isinstance(value, str):
            return _string_value(value, ctx=self.ctx)
        return expected.cast(value)

    def _get_state_constrs(self, observations, current_time):
        constraints = []
        for name, args, result in observations:
            if name not in self._state_functions:
                raise ValueError(f"Unknown state function: {name}")
            state_fn = self._state_functions[name]
            if len(args) != state_fn.arity() - 1:
                raise ValueError(f"Wrong number of arguments for {name}")
            # Match the tool argument encoding, including list-valued arguments.
            values = [
                self._concrete_value(
                    _encode_list(arg) if isinstance(arg, list) else arg,
                    state_fn.domain(i),
                    f"argument {i} for {name}",
                )
                for i, arg in enumerate(args, 1)
            ]
            result = self._concrete_value(result, state_fn.range(), f"result for {name}")
            constraints.append(state_fn(current_time, *values) == result)
        return constraints

    def add_output_constr(self, output_val, time):
        """Record a committed invocation's string result at its zero-based index."""
        if type(time) is not int or not 0 <= time < len(self.trace):
            raise ValueError(f"Invalid output timestamp: {time}")
        if not isinstance(output_val, str):
            raise ValueError("Tool output must be a string")
        event = self.trace[time]
        if "output" in event:
            if event["output"] != output_val:
                raise ValueError(f"Conflicting output at time {time}")
            return
        output_fn = self._output_fn(event["name"])
        self.solver.add(output_fn(time) == _string_value(output_val, self.ctx))
        event["output"] = output_val

    def add_trace_constrs(self, trace):
        constraints = []
        for i, event in enumerate(trace):
            constraints.extend(self.get_partial_constrs(event, i))
            if "output" in event:
                output_fn = self._output_fn(event["name"])
                value = self._concrete_value(event["output"], output_fn.range(), "output")
                constraints.append(output_fn(i) == value)
        #
        # print("Trace Constraints:", constraints)
        # print("Solver assertions:", self.solver.assertions())
        self.solver.add(constraints)

    def get_partial_constrs(self, event, time):
        if not isinstance(event, dict) or not isinstance(event.get("name"), str):
            raise ValueError("Expected an event with a tool name")
        name = event["name"]
        if name not in self.event_sigs:
            raise ValueError(f"Unknown event: {name}")
        arguments = event.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError(f"Expected an argument dictionary for {name}")
        signature = self.types[name]
        for key in arguments:
            if key not in signature:
                raise ValueError(f"Unknown argument {key} for event {name}")
        for key in signature:
            if key not in arguments:
                raise ValueError(f"Missing argument {key} for event {name}")

        event_fn, arg_fns = self.event_sigs[name]
        constraints = [event_fn(time)]
        for key, value in arguments.items():
            if signature[key] in ("array", "list", "List", "Array"):
                if not isinstance(value, list):
                    raise ValueError(f"Invalid argument {key} for {name}: expected a list")
                value = _encode_list(value)
            arg_fn = arg_fns[f"{key}_{name}"]
            value = self._concrete_value(value, arg_fn.range(), f"argument {key} for {name}")
            constraints.append(arg_fn(time) == value)
        return constraints

    def check(self, partial_event, observations=()):
        current_time = len(self.trace)
        if self.trace:
            previous = self.trace[-1]
            if previous["name"] in self.required_outputs and "output" not in previous:
                raise ValueError(f"Missing output for {previous['name']} at time {current_time - 1}")
        constraints = self.get_partial_constrs(partial_event, current_time)
        if "output" in partial_event:
            raise ValueError("Cannot check tool call that has already been executed. Got output: " + str(partial_event["output"]))
        constraints.extend(self._get_state_constrs(observations, current_time))
        self.solver.push()
        committed = False
        try:
            self.solver.add(constraints)

            # set the current time if past only spec
            res = (
                self.solver.check(self.trace_length == current_time)
                if self.past_only
                else self.solver.check()
            )
            if res != z3.sat:
                return False

            self.trace.append(deepcopy(partial_event))
            committed = True
            return True
        finally:
            if not committed:
                self.solver.pop()

    def can_end(self):
        self.solver.push()
        self.solver.add(self.end(len(self.trace)) == True)
        res = self.solver.check()
        self.solver.pop()
        return res

    def soft_reset(self):
        """Clear invocation history and observations, keeping the tools and policy."""
        # Only the parsed specs (the keys) are independent of the old Z3 context.
        self._initialize_solver(tuple(self.prev_specs))

    def hard_reset(self):
        """Return to the same state as AgentCChecker({}, [])."""
        self.types = {}
        self._past_only = True
        self._required_outputs = frozenset()
        self._initialize_solver(())
