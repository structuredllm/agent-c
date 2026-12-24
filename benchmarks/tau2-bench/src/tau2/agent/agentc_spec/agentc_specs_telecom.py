tool_specs = [
    {
        "tool": "get_customer_by_phone",
        "spec": """
        (
            ~sequence(
                f1:get_customer_by_phone(phone_number=.*), 
                    output(f1) != "Error",
                get_customer_by_phone(phone_number=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_id(customer_id=.*), 
                    output(f1) != "Error",
                get_customer_by_phone(phone_number=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_name(full_name=.*, dob=.*), 
                    output(f1) != "",
                get_customer_by_phone(phone_number=.*), 
                    True
            )
        )
        """,
    },
    {
        "tool": "get_customer_by_id",
        "spec": """
        (
            ~sequence(
                f1:get_customer_by_phone(phone_number=.*), 
                    output(f1) != "Error",
                get_customer_by_id(customer_id=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_id(customer_id=.*), 
                    output(f1) != "Error",
                get_customer_by_id(customer_id=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_name(full_name=.*, dob=.*), 
                    output(f1) != "",
                get_customer_by_id(customer_id=.*), 
                    True
            )
        )
        """,
    },
    {
        "tool": "get_customer_by_name",
        "spec": """
        (
            ~sequence(
                f1:get_customer_by_phone(phone_number=.*), 
                    output(f1) != "Error",
                get_customer_by_name(full_name=.*, dob=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_id(customer_id=.*), 
                    output(f1) != "Error",
                get_customer_by_name(full_name=.*, dob=.*), 
                    True
            )
        ) &&
        (
            ~sequence(
                f1:get_customer_by_name(full_name=.*, dob=.*), 
                    output(f1) != "",
                get_customer_by_name(full_name=.*, dob=.*), 
                    True
            )
        )
        """,
    },
    {
        "tool": "get_details_by_id",
        "spec": """
        before(
            get_details_by_id(id=id),
                True,
            f:get_customer_by_phone(phone_number=p_id),
                output(f) != "Error" && 
                bool_from_state(get_id_safe_lookup_phone_number(p_id, id)) == true
        ) ||
        before(
            get_details_by_id(id=id),
                True,
            f:get_customer_by_id(customer_id=c_id),
                output(f) != "Error" && 
                bool_from_state(get_id_safe_lookup_customer_id(c_id, id)) == true
        ) ||
        before(
            get_details_by_id(id=id),
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(get_id_safe_lookup_name_dob(fn, b, id)) == true
        )
        """,
    },
    {
        "tool": "suspend_line",
        "spec": """
        before(
            suspend_line(customer_id=c_id, line_id=l_id, reason=.*), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                (
                    bool_from_state(has_overdue_bills(c_id)) == true || 
                    bool_from_state(contract_ended(l_id)) == true
                )
        ) ||
        before(
            suspend_line(customer_id=c_id, line_id=l_id, reason=.*), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true &&
                d_id == c_id &&
                (
                    bool_from_state(has_overdue_bills(c_id)) == true || 
                    bool_from_state(contract_ended(l_id)) == true
                )
        ) ||
        before(
            suspend_line(customer_id=c_id, line_id=l_id, reason=.*), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                (
                    bool_from_state(has_overdue_bills(c_id)) == true || 
                    bool_from_state(contract_ended(l_id)) == true
                )
        )
        """,
    },
    {
        "tool": "resume_line",
        "spec": """
        before(
            resume_line(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                bool_from_state(has_overdue_bills(c_id)) == false &&
                bool_from_state(contract_ended(l_id)) == false
        ) ||
        before(
            resume_line(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true &&
                d_id == c_id &&
                bool_from_state(has_overdue_bills(c_id)) == false && 
                bool_from_state(contract_ended(l_id)) == false
        ) ||
        before(
            resume_line(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(has_overdue_bills(c_id)) == false && 
                bool_from_state(contract_ended(l_id)) == false
        )
        """,
    },
    {
        "tool": "get_bills_for_customer",
        "spec": """
        before(
            get_bills_for_customer(customer_id=c_id, limit=.*), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true
        ) ||
        before(
            get_bills_for_customer(customer_id=c_id, limit=.*), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" &&
                d_id == c_id
        ) ||
        before(
            get_bills_for_customer(customer_id=c_id, limit=.*), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true
        )
        """,
    },
    {
        "tool": "send_payment_request",
        "spec": """
        before(
            send_payment_request(customer_id=c_id, bill_id=b_id), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(bill_belongs_to_customer(c_id, b_id)) == true && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true &&
                bool_from_state(bill_is_overdue(b_id)) == true &&
                bool_from_state(no_other_awaiting_payment(b_id)) == true
        ) ||
        before(
            send_payment_request(customer_id=c_id, bill_id=b_id), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" && 
                bool_from_state(bill_belongs_to_customer(c_id, b_id)) == true &&
                d_id == c_id &&
                bool_from_state(bill_is_overdue(b_id)) == true &&
                bool_from_state(no_other_awaiting_payment(b_id)) == true
        ) ||
        before(
            send_payment_request(customer_id=c_id, bill_id=b_id), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(bill_belongs_to_customer(c_id, b_id)) == true && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(bill_is_overdue(b_id)) == true &&
                bool_from_state(no_other_awaiting_payment(b_id)) == true
        )
        """,
    },
    {
        "tool": "get_data_usage",
        "spec": """
        before(
            get_data_usage(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            get_data_usage(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" &&
                d_id == c_id &&
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            get_data_usage(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        )
        """,
    },
    {
        "tool": "enable_roaming",
        "spec": """
        before(
            enable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            enable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" && 
                d_id == c_id &&
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            enable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        )
        """,
    },
    {
        "tool": "disable_roaming",
        "spec": """
        before(
            disable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            disable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" &&
                d_id == c_id &&
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        ) ||
        before(
            disable_roaming(customer_id=c_id, line_id=l_id), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true
        )
        """,
    },
    {
        "tool": "refuel_data",
        "spec": """
        before(
            refuel_data(customer_id=c_id, line_id=l_id, gb_amount=amount), 
                True,
            f:get_customer_by_phone(phone_number=p_id), 
                output(f) != "Error" && 
                bool_from_state(customer_matches_id_phone_number(p_id, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true &&
                bool_from_state(refuel_amount_valid(amount)) == true
        ) ||
        before(
            refuel_data(customer_id=c_id, line_id=l_id, gb_amount=amount), 
                True,
            f:get_customer_by_id(customer_id=d_id), 
                output(f) != "Error" &&
                d_id == c_id && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true &&
                bool_from_state(refuel_amount_valid(amount)) == true
        ) ||
        before(
            refuel_data(customer_id=c_id, line_id=l_id, gb_amount=amount), 
                True,
            f:get_customer_by_name(full_name=fn, dob=b), 
                output(f) != "" && 
                bool_from_state(customer_matches_id_name_dob(fn, b, c_id)) == true && 
                bool_from_state(line_belongs_to_customer(c_id, l_id)) == true &&
                bool_from_state(refuel_amount_valid(amount)) == true
        )
        """,
    },
]
