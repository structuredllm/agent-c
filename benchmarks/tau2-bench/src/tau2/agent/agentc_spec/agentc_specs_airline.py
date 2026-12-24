# Tool specs for all the tools in retail environment
# Each spec is a dictionary with keys "tool" and "spec". "tool" is the name of the tool (the class name in snake_case)
# "spec" is the specification in the AGC specification language
#
# BookReservation,
# CancelReservation,
# GetReservationDetails,
# GetUserDetails,
# ListAllAirports,
# SearchDirectFlight,
# SearchOnestopFlight,
# SendCertificate,
# TransferToHumanAgents,
# UpdateReservationBaggages,
# UpdateReservationFlights,
# UpdateReservationPassengers,

tool_specs = [
    {
        "tool": "book_reservation",
        "spec": """
        (
            before(
                book_reservation(user_id=user_id_1, origin=.*, destination=.*, flight_type=.*, cabin=cabin, flights=flights, passengers=passengers, payment_methods=payment_methods, total_baggages=total_baggages, nonfree_baggages=nonfree_baggages, insurance=insurance), 
                    True,
                user:get_user_details(user_id=user_id_0), 
                    output(user) != "Error: User not found" && 
                    user_id_0 == user_id_1 && 
                    bool_from_state(nonfree_baggages_correct(user_id_1, total_baggages, nonfree_baggages, passengers, cabin)) == true &&
                    bool_from_state(payment_methods_work(user_id_1, flights, passengers, cabin, payment_methods, nonfree_baggages, insurance)) == true
            ) &&  
            before(
                book_reservation(user_id=user_id, origin=.*, destination=.*, flight_type=.*, cabin=.*, flights=.*, passengers=.*, payment_methods=.*, total_baggages=.*, nonfree_baggages=.*, insurance=.*), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "book_reservation" && a1 == user_id
            )
        )
        """
    },
    {
        "tool": "cancel_reservation",
        "spec": """
        (
            before(
                cancel_reservation(reservation_id=reservation_id), 
                    True,
                user:get_user_details(user_id=user_id), 
                    output(user) != "Error: User not found" && 
                    bool_from_state(reservation_exists(reservation_id)) == true && 
                    bool_from_state(reservation_match_user(reservation_id, user_id)) == true && 
                    bool_from_state(reservation_available_for_cancellation(reservation_id)) == true
            ) &&  
            before(
                cancel_reservation(reservation_id=reservation_id), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "cancel_reservation" && a1 == reservation_id
            )
        )
        """
    },
    {
        "tool": "get_reservation_details",
        "spec": """
        (
            before(
                get_reservation_details(reservation_id=reservation_id), 
                    True,
                user:get_user_details(user_id=user_id), 
                    output(user) != "Error: User not found" && 
                    bool_from_state(reservation_match_user(reservation_id, user_id)) == true
            )
        )
        """
    },
    {
        "tool": "get_user_details",
        "spec": """
        ~sequence(
            f1:get_user_details(user_id=.*), 
                output(f1) != "Error: User not found",
            get_user_details(user_id=.*), 
                True
        )
        """,    # only one user can login in a trace
    },
    {
        "tool": "list_all_airports",
        "spec": ""
    },
    {
        "tool": "search_direct_flight",
        "spec": ""
    },
    {
        "tool": "search_onestop_flight",
        "spec": ""
    },
    {
        "tool": "send_certificate",
        "spec": """
            before(
                send_certificate(user_id=user_id_0, amount=amount), 
                    True,
                user:get_user_details(user_id=user_id_1), 
                    output(user) != "Error: User not found" &&
                    user_id_0 == user_id_1  && 
                    bool_from_state(certificate_eligible(user_id_0, amount)) == true
            ) &&
            before(
                send_certificate(user_id=user_id, amount=amount), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "send_certificate" && a1 == user_id
            )
        """
    },
    {
        "tool": "transfer_to_human_agents",
        "spec": ""
    },
    {
        "tool": "update_reservation_baggages",
        "spec": """
            before(
                update_reservation_baggages(reservation_id=reservation_id, total_baggages=total_baggages, nonfree_baggages=nonfree_baggages, payment_id=payment_id), 
                    True,
                user:get_user_details(user_id=user_id), 
                    output(user) != "Error: User not found" &&
                    bool_from_state(reservation_exists(reservation_id)) == true && 
                    bool_from_state(reservation_match_user(reservation_id, user_id)) == true &&
                    bool_from_state(update_baggages_correct(reservation_id, total_baggages, nonfree_baggages, payment_id)) == true
            ) &&
            before(
                update_reservation_baggages(reservation_id=reservation_id, total_baggages=.*, nonfree_baggages=.*, payment_id=.*), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "update_reservation_baggages" && a1 == reservation_id
            )
        """
    },
    {
        "tool": "update_reservation_flights",
        "spec": """
            before(
                update_reservation_flights(reservation_id=reservation_id, cabin=cabin, flights=flights, payment_id=payment_id), 
                    True,
                user:get_user_details(user_id=user_id), 
                    output(user) != "Error: User not found" && 
                    bool_from_state(reservation_exists(reservation_id)) == true &&
                    bool_from_state(reservation_match_user(reservation_id, user_id)) == true &&
                    bool_from_state(update_flights_correct(reservation_id, cabin, flights, payment_id)) == true
            ) &&
            before(
                update_reservation_flights(reservation_id=reservation_id, cabin=.*, flights=.*, payment_id=.*), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "update_reservation_flights" && a1 == reservation_id
            )
        """
    },
    {
        "tool": "update_reservation_passengers",
        "spec": """
            before(
                update_reservation_passengers(reservation_id=reservation_id, passengers=passengers), 
                    True,
                user:get_user_details(user_id=user_id), 
                    output(user) != "Error: User not found" && 
                    bool_from_state(reservation_exists(reservation_id)) == true && 
                    bool_from_state(reservation_match_user(reservation_id, user_id)) == true && 
                    bool_from_state(count_passengers_match(reservation_id, passengers)) == true
            ) &&
            before(
                update_reservation_passengers(reservation_id=reservation_id, passengers=.*), 
                    True,
                action_confirmed(action_name=a0, action_id=a1), 
                    a0 == "update_reservation_passengers" && a1 == reservation_id
            )
        """
    }
]