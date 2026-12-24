agentc_constructs_grammar = r"""
	start: agentc_constructs -> start

    ?agentc_constructs: agentc_or
        | agentc_or IMPLIES agentc_constructs -> bin_boolean_expr

    ?agentc_or: agentc_and
        | agentc_or OR agentc_and -> bin_boolean_expr

    ?agentc_and: agentc_unary
        | agentc_and AND agentc_unary -> bin_boolean_expr

    agentc_unary : agentc_construct     -> single_agentc_construct
                | unary_boolean_op agentc_unary -> unary_boolean_expr
                | "(" agentc_constructs ")" -> paren_expr
        
	agentc_construct: "before" "(" ev_constraint "," ev_constraint ")" -> before_f
        | "after" "(" ev_constraint "," ev_constraint ")" -> after_f
        | "forall" "(" ev_constraint ")" -> forall_f
        | "exists" "(" ev_constraint ")" -> exists_f
        | "sequence" "(" ev_constraint "," ev_constraint ")" -> sequence_f
        | "just_before" "(" ev_constraint "," ev_constraint ")" -> just_before_f
        | "just_after" "(" ev_constraint "," ev_constraint ")" -> just_after_f
        | "just_sequence" "(" ev_constraint "," ev_constraint ")" -> just_sequence_f

    ev_constraint: event "," constraint

    event: event_id? event_name "(" arg_list? ")" -> event_expr

    event_name : identifier -> event_name_expr

    event_list: event "," constraint ("," event "," constraint)+ -> event_list_expr

    event_id: identifier ":" -> event_id_expr

    arg_list: ev_arg ("," ev_arg)*  -> ev_arg_list

	ev_arg: identifier "=" term     -> ev_arg_expr
        | identifier "=" /\.\*/ -> ev_arg_expr_any
        | term                  -> ev_arg_expr_term
        | /\.\*/ -> ev_arg_expr_any_py

    ?term: product
        | term ADD_OP product -> bin_arith_expr

    ?product: signed_term
        | product MUL_OP signed_term -> bin_arith_expr

    ?signed_term: power
        | ADD_OP signed_term -> unary_arith_expr

    ?power: atom
        | atom POW signed_term -> bin_arith_expr

    ?atom: constant -> term_const
        | "(" term ")" -> paren_term
        | identifier -> term_id
        | unary_string_op "(" term ")"  -> unary_string_expr
        | binary_string_op "(" term "," term ")" -> binary_string_expr
        | from_state "(" state_term ")" -> from_state_expr
        | event_info_type "(" identifier ")" -> event_info_expr


    unary_regex_operators: "Star" | "Plus" | "Optional" | "Complement"
    binary_regex_operators: "Union" | "Intersect" | "Concat" | "Range"

    ?unary_string_op: STRLEN
    STRLEN: "strlen"

	?unary_boolean_op: /~/
    ADD_OP: "+" | "-"
    MUL_OP: "*" | "/"
    POW: "^"

    ?binary_string_op: CONCAT
    CONCAT: "concat"

    AND: "&&"
    OR: "||"
    IMPLIES: "=>"
	?bin_comparison_op: GTE | LTE | EQ | NEQ | GT | LT

    GTE: ">="
    LTE: "<="
    EQ: "=="
    NEQ: "!="
    GT: ">"
    LT: "<"

	?constant: int | float | string | boolean | clist
    clist: "[" (constant ("," constant)*)? "]"
	identifier: /[a-zA-Z_][a-zA-Z0-9_]*/    -> identifier

    datatype: /int|float|string|bool/

	int: /\d+/
	float: /\d+\.(\d+)?|\d+\.|\d+\.(\d+)?[eE][+-]?\d+/
	string: /"[^"]*"/ | /'[^']*'/
	boolean: "true"     -> true_f
        | "false"   -> false_f

    ?constraint: constraint_or
        | constraint_or IMPLIES constraint -> constr_expr_bin_expr

    ?constraint_or: constraint_and
        | constraint_or OR constraint_and -> constr_expr_bin_expr

    ?constraint_and: constraint_unary
        | constraint_and AND constraint_unary -> constr_expr_bin_expr

    ?constraint_unary: term bin_comparison_op term -> constr_expr_term
        | "(" constraint ")" -> constr_expr_paren
        | custom_bool_pred "(" term "," term ")" -> custom_bool_predicate_expr
        | unary_boolean_op constraint_unary -> constr_expr_unary_expr
        | "True" -> constr_true
        | "False" -> constr_false

    ?custom_bool_pred: "contains"   -> contains
        | "startswith"      -> startswith
        | "endswith"        -> endswith
        | "regex_match"    -> regex_match

    ?event_info_type: "status"  -> event_status 
        | "output"    -> event_output

    ?from_state: bool_from_state | str_from_state | int_from_state | float_from_state

    ?bool_from_state: "bool_from_state"
    ?str_from_state: "str_from_state"
    ?int_from_state: "int_from_state"
    ?float_from_state: "float_from_state"

    state_term: identifier "(" identifier ("," identifier)* ")" -> state_term_expr

	%import common.WS
	%ignore WS
"""
