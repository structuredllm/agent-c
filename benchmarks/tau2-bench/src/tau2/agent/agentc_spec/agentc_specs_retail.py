# Tool specs for all the tools in retail environment
# Each spec is a dictionary with keys "tool" and "spec". "tool" is the name of the tool (the class name in snake_case)
# "spec" is the specification in the AGC specification language
#
# CancelPendingOrder,
# ExchangeDeliveredOrderItems,
# FindUserIdByEmail,
# FindUserIdByNameZip,
# GetOrderDetails,
# GetProductDetails,
# GetUserDetails,
# ListAllProductTypes,
# ModifyPendingOrderAddress,
# ModifyPendingOrderItems,
# ModifyPendingOrderPayment,
# ModifyUserAddress,
# ReturnDeliveredOrderItems,

tool_specs = [
    {
        "tool": "cancel_pending_order",
        "spec": """
        (
            before(
                cancel_pending_order(order_id=o1, reason=r), 
                    True,  
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                        str_from_state(get_order_belongs_to(o1)) == output(f) &&
                        str_from_state(get_order_status(o1)) == "pending" &&
                        (r == "no longer needed" || r == "ordered by mistake")
            ) ||
            before(
                cancel_pending_order(order_id=o1, reason=r), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" &&
                        str_from_state(get_order_belongs_to(o1)) == output(f) &&
                        str_from_state(get_order_status(o1)) == "pending" &&
                        (r == "no longer needed" || r == "ordered by mistake")
            )
        ) &&  
        before(
            cancel_pending_order(order_id=o1, reason=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "cancel_pending_order" && o2 == o1
        )
        """,
    },
    {
        "tool": "get_user_details",
        "spec": """
        before(
            get_user_details(user_id=u1), 
                True,
            f:find_user_id_by_email(email=.*), 
                output(f) != "Error: User not found" && u1 == output(f)
        ) ||
        before(
            get_user_details(user_id=u1), 
                True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                output(f) != "Error: User not found" && u1 == output(f)
        )
        """,
    },
    {
        "tool": "modify_pending_order_address",
        "spec": """
        (
            before(
                modify_pending_order_address(order_id=o3, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" &&
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending"
            ) ||
            before(
                modify_pending_order_address(order_id=o3, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending"
            )
        )  &&  
        before(
            modify_pending_order_address(order_id=o3, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "modify_pending_order_address" && o2 == o3
        )
        """,
    },
    {
        "tool": "modify_pending_order_items",
        "spec": """
        (
            before(
                modify_pending_order_items(order_id=o3, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending" &&
                    bool_from_state(modify_items_safe(o3, i1, ni1, pm1)) == true
            ) ||
            before(
                modify_pending_order_items(order_id=o3, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" &&
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending" &&
                    bool_from_state(modify_items_safe(o3, i1, ni1, pm1)) == true
            )
        )  &&  
        before(
            modify_pending_order_items(order_id=o3, item_ids=.*, new_item_ids=.*, payment_method_id=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "modify_pending_order_items" && o2 == o3
        )
        """,
    },
    {
        "tool": "modify_pending_order_payment",
        "spec": """
        (
            before(
                modify_pending_order_payment(order_id=o3, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending" &&
                    bool_from_state(modify_pending_order_payment_safe(o3, pm1)) == true
            ) ||
            before(
                modify_pending_order_payment(order_id=o3, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o3)) == output(f) && 
                    str_from_state(get_order_status(o3)) == "pending" &&
                    bool_from_state(modify_pending_order_payment_safe(o3, pm1)) == true
            )
        )  &&  
        before(
            modify_pending_order_payment(order_id=o3, payment_method_id=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "modify_pending_order_payment" && o2 == o3
        )
        """,
    },
    {
        "tool": "exchange_delivered_order_items",
        "spec": """
        (
            before(
                exchange_delivered_order_items(order_id=o1, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), 
                    True, 
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f) && 
                    str_from_state(get_order_status(o1)) == "delivered" &&
                    bool_from_state(modify_items_safe(o1, i1, ni1, pm1)) == true
            ) ||
            before(
                exchange_delivered_order_items(order_id=o1, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f) && 
                    str_from_state(get_order_status(o1)) == "delivered" &&
                    bool_from_state(modify_items_safe(o1, i1, ni1, pm1)) == true
            )
        )  &&  
        before(
            exchange_delivered_order_items(order_id=o1, item_ids=.*, new_item_ids=.*, payment_method_id=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "exchange_delivered_order_items" && o2 == o1
        )
        """,
    },
    {
        "tool": "get_order_details",
        "spec": """
        before(
                get_order_details(order_id=o1),
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f) 
            ) ||
        before(
                get_order_details(order_id=o1), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f)
            )
        """,
    },
    {
        "tool": "return_delivered_order_items",
        "spec": """
        (
            before(
                return_delivered_order_items(order_id=o1, item_ids=i1, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f) && 
                    str_from_state(get_order_status(o1)) == "delivered" && 
                    bool_from_state(return_items_safe(o1, i1, pm1)) == true
            ) ||
            before(
                return_delivered_order_items(order_id=o1, item_ids=i1, payment_method_id=pm1), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && 
                    str_from_state(get_order_belongs_to(o1)) == output(f) && 
                    str_from_state(get_order_status(o1)) == "delivered" && 
                    bool_from_state(return_items_safe(o1, i1, pm1)) == true
            )
        ) && 
        before(
            return_delivered_order_items(order_id=o1, item_ids=.*, payment_method_id=.*), 
                True,
            action_confirmed(action_name=an, action_id=o2), 
                an == "return_delivered_order_items" && o2 == o1
        )
        """,
    },
    {
        "tool": "modify_user_address",
        "spec": """
        (
            before(
                modify_user_address(user_id=u1, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                    True,
                f:find_user_id_by_email(email=.*), 
                    output(f) != "Error: User not found" && u1 == output(f)
            ) ||
            before(
                modify_user_address(user_id=u1, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                    True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                    output(f) != "Error: User not found" && u1 == output(f)
            )
        ) &&
        before(
            modify_user_address(user_id=u1, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), 
                True,
            action_confirmed(action_name=an, action_id=u2), 
                an == "modify_user_address" && u2 == u1
        )
        """,
    },
    {
        "tool": "list_all_product_types",
        "spec": "",
    },
    {
        "tool": "get_product_details",
        "spec": "",
    },
    {
        "tool": "find_user_id_by_email",
        "spec": """
        ~sequence(
            f1:find_user_id_by_email(email=.*), 
                output(f1) != "Error: User not found",
            find_user_id_by_email(email=.*), 
                True
        ) &&
        ~sequence(
            f1:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*),
                output(f1) != "Error: User not found",
            find_user_id_by_email(email=.*),
                True
        )
        """,    # only one user can login in a trace
    },
    {
        "tool": "find_user_id_by_name_zip",
        "spec": """
        ~sequence(
            f1:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                output(f1) != "Error: User not found",
            find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                True
        ) &&
        ~sequence(
            f1:find_user_id_by_email(email=.*),
                output(f1) != "Error: User not found",
            find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), 
                True
        )
        """,    # only one user can login in a trace
    },
]
