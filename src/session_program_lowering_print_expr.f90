submodule (session_program_lowering_impl) print_expr
    !! `print_expr` procedures, moved out of `session_program_lowering_print_expr.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine lower_print_expression(arena, node_index, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(lr_operand_desc_t) :: re_val, im_val
        type(lr_operand_desc_t) :: character_data, character_length
        character(len=:), allocatable :: character_value
        character(len=64) :: string_name
        real(c_double) :: real_value
        real(c_float) :: real_value_f32
        integer :: symbol_index
        integer :: external_index
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'print expression index does not reference an AST node'
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, &
                                  error_msg)
            if (len_trim(error_msg) > 0) return
            if (is_character_literal(arena, node_index)) then
                call strip_literal_quotes(lit_value, character_value)
                context%string_literal_count = context%string_literal_count + 1
                string_name = ffc_unit_global_name(context, 'str.', &
                                                   context%string_literal_count)
                if (.not. emit_liric_print_string(context%session, &
                                                  context%str_print_format_id, &
                                                  trim(string_name), &
                                                  character_value, &
                                                  error_msg)) return
                return
            end if
            if (is_logical_literal(arena, node_index)) then
                value = i32_immediate(context%session, logical_i32_value(lit_value))
                if (.not. emit_liric_print_i32(context%session, &
                                               context%i32_print_format_id, &
                                               value, error_msg)) return
                return
            end if
            if (is_real_literal(arena, node_index)) then
                if (literal_is_f64(lit_value, context, node_index)) then
                    call parse_f64_literal(lit_value, context, real_value, &
                                           error_msg, node_index)
                    if (len_trim(error_msg) > 0) return
                    value = liric_f64_immediate(context%session, real_value)
                    if (.not. emit_liric_print_f64(context%session, &
                                                   value, error_msg)) return
                else
                    call parse_f64_literal(lit_value, context, real_value, &
                                           error_msg, node_index)
                    if (len_trim(error_msg) > 0) return
                    real_value_f32 = real(real_value, c_float)
                    value = liric_f32_immediate(context%session, real_value_f32)
                    if (.not. emit_liric_print_f32(context%session, &
                                                   value, error_msg)) return
                end if
                return
            end if
            ! An integer literal falls through to the integer print below.
        end if

            if (is_binary_op(arena, node_index)) then
                ! Character // concatenation prints as a runtime string buffer; only
                ! the // operands case is handled here (intrinsic agent, bug 2).
                if (is_character_concat(arena, node_index, context)) then
                    call lower_print_char_expr(arena, node_index, context, error_msg)
                    return
                end if
                if (complex_value_kind(arena, node_index, context) == VALUE_C8) then
                call eval_c8_rhs(arena, node_index, context, re_val, im_val, &
                                 error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex8_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (complex_value_kind(arena, node_index, context) == VALUE_C4) then
                call eval_c4_rhs(arena, node_index, context, re_val, im_val, &
                                 error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex4_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F32) then
                call lower_f32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f32(context%session, &
                                               value, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F64) then
                call lower_f64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f64(context%session, &
                                               value, error_msg)) return
                return
            end if
            if (is_i64_binary_op(arena, node_index, context)) then
                call lower_i64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i64(context%session, &
                                               context%i64_print_format_id, &
                                               value, error_msg)) return
                return
            end if
            if (is_i8_binary_op(arena, node_index, context)) then
                call lower_i8_expression(arena, node_index, context, value, &
                                         error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i8(context%session, &
                                              context%i8_print_format_id, &
                                              value, error_msg)) return
                return
            end if
            if (is_i16_binary_op(arena, node_index, context)) then
                call lower_i16_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i16(context%session, &
                                               context%i16_print_format_id, &
                                               value, error_msg)) return
                return
            end if
            ! A non-i64 binary op falls through to the integer(4) print below.
        else if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index > 0) then
                if (context%symbols(symbol_index)%value_kind == VALUE_F32) then
                    call lower_f32_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_f32(context%session, &
                                                   value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_F64) then
                    call lower_f64_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_f64(context%session, &
                                                   value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_LOGICAL) then
                    call lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i32(context%session, &
                                                   context%i32_print_format_id, &
                                                   value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I64) then
                    call lower_i64_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i64(context%session, &
                                                   context%i64_print_format_id, &
                                                   value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I8) then
                    call lower_i8_expression(arena, node_index, context, &
                                             value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i8(context%session, &
                                                  context%i8_print_format_id, &
                                                  value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I16) then
                    call lower_i16_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i16(context%session, &
                                                   context%i16_print_format_id, &
                                                   value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_C4 .and. &
                    .not. context%symbols(symbol_index)%is_array) then
                    call lower_print_complex4(symbol_index, context, error_msg)
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_C8 .and. &
                    .not. context%symbols(symbol_index)%is_array) then
                    call lower_print_complex8(symbol_index, context, error_msg)
                    return
                end if
                if ((context%symbols(symbol_index)%value_kind == VALUE_C4 .or. &
                     context%symbols(symbol_index)%value_kind == VALUE_C8) &
                    .and. context%symbols(symbol_index)%is_array) then
                    call unsupported_feature_error('complex array print', &
                        get_node_line(arena, node_index), &
                        get_node_column(arena, node_index), &
                        'direct LIRIC session supports printing individual '// &
                        'complex array elements, not a whole complex array', &
                        error_msg)
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
                    if (.not. context%symbols(symbol_index)%has_character_value) then
                        call unsupported_feature_error( &
                            'character variable print', &
                            get_node_line(arena, node_index), &
                            get_node_column(arena, node_index), &
                            'direct LIRIC session requires character variables '// &
                            'to be assigned from a literal before printing', &
                        error_msg)
                        return
                    end if
                    call char_expr_operands(arena, node_index, context, &
                                            character_data, character_length, &
                                            error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (context%symbols(symbol_index)%is_dummy_argument) then
                        block
                            type(lr_operand_desc_t) :: view
                            call materialize_character_print_view(context, &
                                character_data, character_length, view, error_msg)
                            if (len_trim(error_msg) > 0) return
                            character_data = view
                        end block
                    end if
                    if (.not. emit_liric_print_string_operand( &
                        context%session, context%str_print_format_id, &
                        character_data, error_msg)) return
                    return
                end if
            end if
        else

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_allocatable_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_CHARACTER) then
                if (is_allocatable_element_ref(node, context)) then
                    call lower_allocatable_character_element_print(arena, node, &
                        context, .false., error_msg)
                else
                    call lower_character_array_element_print(arena, node, context, &
                                                             .false., error_msg)
                end if
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_allocatable_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_LOGICAL) then
                call lower_logical_expression(arena, node_index, context, value, &
                                              error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            if (is_scalar_complex_intrinsic(arena, node, node_index, context)) then
                call lower_print_complex_value(arena, node_index, context, &
                                               error_msg)
                return
            end if
            if (allocated(node%name)) then
                if (is_contained_complex_function(context, node%name)) then
                    call lower_print_complex_result_call(arena, node_index, &
                                                         context, error_msg)
                    return
                end if
                if (is_contained_array_function(context, node%name)) then
                    call lower_print_array_result_call(arena, node_index, &
                                                       context, error_msg)
                    return
                end if
            end if
            ! any()/all() return LOGICAL and print as T/F (intrinsic agent).
            if (is_logical_reduction_call(arena, node_index, context)) then
                call lower_i32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            if (allocated(node%name)) then
                if (same_name(node%name, 'merge') .and. &
                .not. is_contained_function_reference(node, context) .and. &
                external_procedure_index(context, node%name) == 0) then
                    if (merge_value_kind(arena, node, context) == VALUE_LOGICAL) then
                        call lower_logical_expression(arena, node_index, context, &
                                                      value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        call lower_print_logical_value(context, value, error_msg)
                        return
                    end if
                end if
                if (is_contained_logical_function(context, node%name)) then
                    call lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    call lower_print_logical_value(context, value, error_msg)
                    return
                end if
                external_index = external_procedure_index(context, node%name)
                if (external_index > 0) then
                    if (context%external_procedures(external_index)%return_value_kind == &
                        VALUE_F64) then
                        call lower_f64_expression(arena, node_index, context, &
                                                  value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f64_value(context%session, &
                                                             value, error_msg)) return
                        return
                    else if (context%external_procedures(external_index)% &
                             return_value_kind == VALUE_F32) then
                        call lower_f32_expression(arena, node_index, context, &
                                                  value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f32_value(context%session, &
                                                             value, error_msg)) return
                        return
                    end if
                end if
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F32) then
                call lower_f32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f32(context%session, &
                                               value, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F64) then
                call lower_f64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f64(context%session, &
                                               value, error_msg)) return
                return
            end if
            if (allocated(node%name)) then
                if (is_contained_deferred_char_function(context, node%name)) then
                    call lower_print_deferred_char_call(arena, node, context, &
                        error_msg)
                    return
                end if
            end if
        end select
        end if

        call lower_i32_expression(arena, node_index, context, value, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_print_i32(context%session, &
                                       context%i32_print_format_id, value, &
                                       error_msg)) return
    end subroutine lower_print_expression

    subroutine lower_print_expression_value(arena, node_index, context, &
                                            error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(lr_operand_desc_t) :: re_val, im_val
        type(lr_operand_desc_t) :: character_data, character_length
        character(len=:), allocatable :: character_value
        character(len=64) :: string_name
        real(c_double) :: real_value
        real(c_float) :: real_value_f32
        integer :: symbol_index
        integer :: external_index
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'print expression index does not reference an AST node'
            return
        end if

        ! The direct backend represents REAL(16) with its supported f64 value
        ! path. Preserve the wider list-directed field width at the output
        ! boundary instead of sending an unsupported binary128 operand to the
        ! native backend.
        if (arena%entries(node_index)%node%resolved_type_kind == TREAL .and. &
            arena%entries(node_index)%node%resolved_kind_value == 16) then
            call lower_f64_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_emulated_real16_print(context, value, error_msg)
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, &
                                  error_msg)
            if (len_trim(error_msg) > 0) return
            if (is_character_literal(arena, node_index)) then
                call strip_literal_quotes(lit_value, character_value)
                context%string_literal_count = context%string_literal_count + 1
                string_name = ffc_unit_global_name(context, 'str.', &
                                                   context%string_literal_count)
                if (.not. emit_liric_print_string_value(context%session, &
                                                        context%str_print_format_id, &
                                                        trim(string_name), &
                                                        character_value, &
                                                        error_msg)) return
                return
            end if
            if (is_logical_literal(arena, node_index)) then
                value = i32_immediate(context%session, logical_i32_value(lit_value))
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            if (is_real_literal(arena, node_index)) then
                if (literal_is_f64(lit_value, context, node_index)) then
                    call parse_f64_literal(lit_value, context, real_value, &
                                           error_msg, node_index)
                    if (len_trim(error_msg) > 0) return
                    value = liric_f64_immediate(context%session, real_value)
                    if (.not. emit_liric_print_f64_value(context%session, &
                                                         value, error_msg)) return
                else
                    call parse_f64_literal(lit_value, context, real_value, &
                                           error_msg, node_index)
                    if (len_trim(error_msg) > 0) return
                    real_value_f32 = real(real_value, c_float)
                    value = liric_f32_immediate(context%session, real_value_f32)
                    if (.not. emit_liric_print_f32_value(context%session, &
                                                         value, error_msg)) return
                end if
                return
            end if
            ! An integer literal falls through to the integer print below.
        end if

        ! s(l:u) on a scalar character prints its view's bytes at the view's
        ! runtime length, like any other character expression.
        if (is_character_substring(arena, node_index, context)) then
            call lower_print_char_expr(arena, node_index, context, error_msg)
            return
        end if

        if (is_character_array_constructor_expression(arena, node_index, context)) then
            block
                integer :: i, count
                type(lr_operand_desc_t) :: data_ptr, length
                count = character_array_constructor_size(arena, node_index, context)
                do i = 1, count
                    call character_array_constructor_element_operands(arena, node_index, &
                        i, context, data_ptr, length, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_string_operand_value(context%session, &
                        context%str_print_format_id, data_ptr, error_msg)) return
                end do
            end block
            return
        end if

        if (is_binary_op(arena, node_index)) then
            ! Character // concatenation prints as a runtime string buffer; only
            ! the // operands case is handled here (intrinsic agent, bug 2).
            if (is_character_concat(arena, node_index, context)) then
                call lower_print_char_expr(arena, node_index, context, error_msg)
                return
            end if
            ! An intrinsic relational or logical infix yields a LOGICAL. The
            ! overloaded-operator branch below already prints a user-defined
            ! logical result through lower_print_logical_value; intrinsic operators
            ! had no equivalent route, so `print *, 1<2` fell to the integer
            ! lowerer, which knows only + - * / and refused it (#761). Mirror the
            ! overloaded branch: lower as logical, print as logical, return.
            if (intrinsic_logical_valued_op(arena, node_index)) then
                call lower_logical_expression(arena, node_index, context, value, &
                                              error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            block
                integer :: op_slot
                if (overloaded_operator_slot(arena, node_index, context, &
                                              op_slot)) then
                    select case (operator_return_kind(context, op_slot))
                    case (VALUE_LOGICAL)
                        call lower_overloaded_operator(arena, node_index, &
                                                       op_slot, context, value, &
                                                       error_msg)
                        if (len_trim(error_msg) > 0) return
                        call lower_print_logical_value(context, value, error_msg)
                        return
                    case (VALUE_F32)
                        call lower_overloaded_operator(arena, node_index, &
                                                       op_slot, context, value, &
                                                       error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f32_value(context%session, &
                                                             value, error_msg)) return
                        return
                    case (VALUE_F64)
                        call lower_overloaded_operator(arena, node_index, &
                                                       op_slot, context, value, &
                                                       error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f64_value(context%session, &
                                                             value, error_msg)) return
                        return
                    end select
                end if
            end block
            if (complex_value_kind(arena, node_index, context) == VALUE_C8) then
                call eval_c8_rhs(arena, node_index, context, re_val, im_val, &
                                 error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex8_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (complex_value_kind(arena, node_index, context) == VALUE_C4) then
                call eval_c4_rhs(arena, node_index, context, re_val, im_val, &
                                 error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex4_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F32) then
                call lower_f32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f32_value(context%session, &
                                                     value, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F64) then
                call lower_f64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f64_value(context%session, &
                                                     value, error_msg)) return
                return
            end if
            if (is_i64_binary_op(arena, node_index, context)) then
                call lower_i64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i64_value(context%session, &
                                                     context%i64_print_format_id, &
                                                     value, error_msg)) return
                return
            end if
            if (is_i8_binary_op(arena, node_index, context)) then
                call lower_i8_expression(arena, node_index, context, value, &
                                         error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i8_value(context%session, &
                                                    context%i8_print_format_id, &
                                                    value, error_msg)) return
                return
            end if
            if (is_i16_binary_op(arena, node_index, context)) then
                call lower_i16_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i16_value(context%session, &
                                                     context%i16_print_format_id, &
                                                     value, error_msg)) return
                return
            end if
            ! A non-i64 binary op falls through to the integer(4) print below.
        else if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index > 0) then
                if (context%symbols(symbol_index)%value_kind == VALUE_F32) then
                    call lower_f32_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_f32_value(context%session, &
                                                         value, error_msg)) &
                        return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_F64) then
                    call lower_f64_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_f64_value(context%session, &
                                                         value, error_msg)) &
                        return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_LOGICAL) then
                    call lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    call lower_print_logical_value(context, value, error_msg)
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I64) then
                    call lower_i64_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i64_value(context%session, &
                                                         context%i64_print_format_id, &
                                                         value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I8) then
                    call lower_i8_expression(arena, node_index, context, &
                                             value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i8_value(context%session, &
                                                        context%i8_print_format_id, &
                                                        value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_I16) then
                    call lower_i16_expression(arena, node_index, context, &
                                              value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_print_i16_value(context%session, &
                                                         context%i16_print_format_id, &
                                                         value, error_msg)) return
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_C4 .and. &
                    .not. context%symbols(symbol_index)%is_array) then
                    call lower_print_complex4(symbol_index, context, error_msg)
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_C8 .and. &
                    .not. context%symbols(symbol_index)%is_array) then
                    call lower_print_complex8(symbol_index, context, error_msg)
                    return
                end if
                if ((context%symbols(symbol_index)%value_kind == VALUE_C4 .or. &
                     context%symbols(symbol_index)%value_kind == VALUE_C8) &
                    .and. context%symbols(symbol_index)%is_array) then
                    call unsupported_feature_error('complex array print', &
                        get_node_line(arena, node_index), &
                        get_node_column(arena, node_index), &
                        'direct LIRIC session supports printing individual '// &
                        'complex array elements, not a whole complex array', &
                        error_msg)
                    return
                end if
                if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
                    if (.not. context%symbols(symbol_index)%has_character_value) then
                        call unsupported_feature_error( &
                            'character variable print', &
                            get_node_line(arena, node_index), &
                            get_node_column(arena, node_index), &
                            'direct LIRIC session requires character variables '// &
                            'to be assigned from a literal before printing', &
                        error_msg)
                        return
                    end if
                    call char_expr_operands(arena, node_index, context, &
                                            character_data, character_length, &
                                            error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (context%symbols(symbol_index)%is_dummy_argument) then
                        block
                            type(lr_operand_desc_t) :: view
                            call materialize_character_print_view(context, &
                                character_data, character_length, view, error_msg)
                            if (len_trim(error_msg) > 0) return
                            character_data = view
                        end block
                    end if
                    if (.not. emit_liric_print_string_operand_value( &
                        context%session, context%str_print_format_id, &
                        character_data, error_msg)) return
                    return
                end if
            end if
        else

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_allocatable_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_CHARACTER) then
                if (is_allocatable_element_ref(node, context)) then
                    call lower_allocatable_character_element_print(arena, node, &
                        context, .true., error_msg)
                else
                    call lower_character_array_element_print(arena, node, context, &
                                                             .true., error_msg)
                end if
                return
            end if
            if (is_scalar_complex_intrinsic(arena, node, node_index, context)) then
                call lower_print_complex_value(arena, node_index, context, &
                                               error_msg)
                return
            end if
            if (allocated(node%name)) then
                if (is_contained_complex_function(context, node%name)) then
                    call lower_print_complex_result_call(arena, node_index, &
                                                         context, error_msg)
                    return
                end if
                if (is_contained_array_function(context, node%name)) then
                    call lower_print_array_result_call(arena, node_index, &
                                                       context, error_msg)
                    return
                end if
            end if
            ! any()/all() return LOGICAL and print as T/F (intrinsic agent).
            if (is_logical_reduction_call(arena, node_index, context)) then
                call lower_i32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            if (allocated(node%name)) then
                ! ALLOCATED, ASSOCIATED and C_ASSOCIATED are scalar logical
                ! inquiries, not integer intrinsics. Route them through the
                ! shared logical dispatcher so PRINT sees the same
                ! descriptor/component state as an IF condition.
                if (same_name(node%name, 'allocated') .or. &
                    same_name(node%name, 'associated') .or. &
                    same_name(node%name, 'c_associated')) then
                    call lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    call lower_print_logical_value(context, value, error_msg)
                    return
                end if
            end if
            ! obj%comp(i): array-component element, formatted by element kind.
            if (node%base_expr_index > 0) then
                call lower_print_component_element_value(arena, node, node_index, &
                                                         context, error_msg)
                return
            end if
            if (allocated(node%name)) then
                if (same_name(node%name, 'merge') .and. &
                .not. is_contained_function_reference(node, context) .and. &
                external_procedure_index(context, node%name) == 0) then
                    if (merge_value_kind(arena, node, context) == VALUE_LOGICAL) then
                        call lower_logical_expression(arena, node_index, context, &
                                                      value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        call lower_print_logical_value(context, value, error_msg)
                        return
                    end if
                end if
                if (is_contained_logical_function(context, node%name)) then
                    call lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    call lower_print_logical_value(context, value, error_msg)
                    return
                end if
                external_index = external_procedure_index(context, node%name)
                if (external_index > 0) then
                    if (context%external_procedures(external_index)%return_value_kind == &
                        VALUE_F64) then
                        call lower_f64_expression(arena, node_index, context, &
                                                  value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f64_value(context%session, &
                                                             value, error_msg)) return
                        return
                    else if (context%external_procedures(external_index)% &
                             return_value_kind == VALUE_F32) then
                        call lower_f32_expression(arena, node_index, context, &
                                                  value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        if (.not. emit_liric_print_f32_value(context%session, &
                                                             value, error_msg)) return
                        return
                    end if
                end if
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F32) then
                call lower_f32_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f32_value(context%session, &
                                                     value, error_msg)) return
                return
            end if
            if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F64) then
                call lower_f64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_f64_value(context%session, &
                                                     value, error_msg)) return
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context) .or. &
                 is_allocatable_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_LOGICAL) then
                ! Logical array element: load as i32 then format as T/F.
                call lower_i32_array_element(arena, node, context, value, &
                                             error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_print_logical_value(context, value, error_msg)
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_I64) then
                call lower_i64_array_element(arena, node, context, value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i64_value(context%session, &
                                                     context%i64_print_format_id, &
                                                     value, error_msg)) return
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_I8) then
                call lower_i8_array_element(arena, node, context, value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i8_value(context%session, &
                                                    context%i8_print_format_id, &
                                                    value, error_msg)) return
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_I16) then
                call lower_i16_array_element(arena, node, context, value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i16_value(context%session, &
                                                     context%i16_print_format_id, &
                                                     value, error_msg)) return
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_C4) then
                call load_complex_array_element(arena, node, context, VALUE_C4, &
                    re_val, im_val, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex4_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (.not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context)) .and. &
                array_access_value_kind(node, context) == VALUE_C8) then
                call load_complex_array_element(arena, node, context, VALUE_C8, &
                    re_val, im_val, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_complex8_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
                return
            end if
            if (allocated(node%name)) then
                if (is_contained_deferred_char_function(context, node%name)) then
                    call lower_print_deferred_char_call(arena, node, context, &
                        error_msg)
                    return
                end if
            end if
            if (is_i64_minmax_call(arena, node_index, context) .or. &
                operand_has_value_kind(arena, node_index, context, VALUE_I64)) then
                call lower_i64_expression(arena, node_index, context, value, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_print_i64_value(context%session, &
                                                     context%i64_print_format_id, &
                                                     value, error_msg)) return
                return
            end if
            if (is_char_expr_call(arena, node_index, context)) then
                call lower_print_char_expr(arena, node_index, context, error_msg)
                return
            end if
        type is (component_access_node)
            call lower_print_component_access_value(arena, node, node_index, &
                                                    context, error_msg)
            if (len_trim(error_msg) > 0) return
            return
        end select
        end if

        call lower_i32_expression(arena, node_index, context, value, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_print_i32_value(context%session, &
                                             context%i32_print_format_id, value, &
                                             error_msg)) return
    end subroutine lower_print_expression_value

    subroutine lower_print_complex_value(arena, node_index, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_val, im_val

        if (complex_value_kind(arena, node_index, context) == VALUE_C8) then
            call eval_c8_rhs(arena, node_index, context, re_val, im_val, &
                             error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_complex8_print_call(context%session, re_val, &
                                               im_val, error_msg)) return
        else
            call eval_c4_rhs(arena, node_index, context, re_val, im_val, &
                             error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_complex4_print_call(context%session, re_val, &
                                               im_val, error_msg)) return
        end if
    end subroutine lower_print_complex_value

    subroutine lower_emulated_real16_print(context, value, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: field
        type(lr_operand_desc_t) :: args(4)
        integer(c_int32_t) :: format_id
        character(len=:), allocatable :: format_name

        ! GNU Fortran's default REAL(16) field for this finite fixed-point
        ! case is two padding blanks, 35 fractional digits, and six trailing
        ! blanks. The PRINT loop supplies the list separator itself.
        context%string_literal_count = context%string_literal_count + 1
        format_name = ffc_unit_global_name(context, 'r16.', &
                                            context%string_literal_count)
        call create_printf_format_global(context%session, trim(format_name), &
                                         '%39.35f      ', format_id, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_alloca_bytes(context%session, &
                i64_immediate(context%session, 64_c_int64_t), field, error_msg)) return
        args(1) = field
        args(2) = i64_immediate(context%session, 64_c_int64_t)
        args(3) = printf_format_ptr(context%session, format_id)
        args(4) = value
        if (.not. emit_snprintf(context%session, args, error_msg)) return
        if (.not. emit_liric_print_string_operand_value(context%session, &
                context%str_print_format_id, field, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_emulated_real16_print

    integer function array_access_value_kind(node, context) result(value_kind)
        ! Element value kind of an array subscript reference, or VALUE_I32 when
        ! the name is not a declared array (callers fall back to integer print).
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index

        value_kind = VALUE_I32
        if (.not. allocated(node%name)) return
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) return
        if (.not. context%symbols(symbol_index)%is_array .and. &
            .not. context%symbols(symbol_index)%is_allocatable) return
        value_kind = context%symbols(symbol_index)%value_kind
    end function array_access_value_kind

    subroutine lower_print_component_access_value(arena, node, node_index, &
                                                  context, error_msg)
        ! List-directed print of a scalar derived-type component, formatted by
        ! the component's value kind (the statement loop emits the lead blank).
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(lr_operand_desc_t) :: data_ptr, length
        integer :: comp_kind

        comp_kind = derived_component_access_kind(arena, node, context)
        select case (comp_kind)
        case (VALUE_F64)
            call lower_f64_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_f64_value(context%session, value, &
                                                 error_msg)) return
        case (VALUE_F32)
            call lower_f32_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_f32_value(context%session, value, &
                                                 error_msg)) return
        case (VALUE_LOGICAL)
            call lower_logical_expression(arena, node_index, context, value, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_print_logical_value(context, value, error_msg)
        case (VALUE_CHARACTER)
            call char_expr_operands(arena, node_index, context, data_ptr, length, &
                                    error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_string_operand_value(context%session, &
                context%str_print_format_id, data_ptr, error_msg)) return
        case default
            call lower_i32_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_i32_value(context%session, &
                                                 context%i32_print_format_id, &
                                                 value, error_msg)) return
        end select
    end subroutine lower_print_component_access_value

    subroutine lower_print_component_element_value(arena, node, node_index, &
                                                   context, error_msg)
        ! List-directed print of obj%comp(i), an element of an array component,
        ! formatted by the component's element value kind.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        integer :: comp_kind

        comp_kind = component_element_access_kind(arena, node, context)
        select case (comp_kind)
        case (VALUE_F64)
            call lower_f64_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_f64_value(context%session, value, &
                                                 error_msg)) return
        case (VALUE_F32)
            call lower_f32_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_f32_value(context%session, value, &
                                                 error_msg)) return
        case (VALUE_LOGICAL)
            call lower_logical_expression(arena, node_index, context, value, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_print_logical_value(context, value, error_msg)
        case default
            call lower_i32_expression(arena, node_index, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_i32_value(context%session, &
                                                 context%i32_print_format_id, &
                                                 value, error_msg)) return
        end select
    end subroutine lower_print_component_element_value

    integer function component_element_access_kind(arena, node, context) &
            result(kind)
        ! Element value kind of an obj%comp(i) array-component access. The
        ! node's base_expr_index is the component_access (obj%comp), whose
        ! component kind is the element kind. Falls back to VALUE_I32.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context

        kind = VALUE_I32
        if (node%base_expr_index <= 0) return
        if (.not. node_exists(arena, node%base_expr_index)) return
        if (is_type_bound_method_call(arena, node, context)) then
            kind = method_call_value_kind(arena, node, context)
            if (kind == 0) kind = VALUE_I32
            return
        end if
        select type (acc => arena%entries(node%base_expr_index)%node)
        type is (component_access_node)
            kind = derived_component_access_kind(arena, acc, context)
        end select
    end function component_element_access_kind

    subroutine lower_print_char_expr(arena, node_index, context, error_msg)
        ! Print a character expression (e.g. trim(s)). The list-directed
        ! leading blank is emitted by the print statement loop.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: data_ptr
        type(lr_operand_desc_t) :: length
        type(lr_operand_desc_t) :: view_buf

        call char_expr_operands(arena, node_index, context, data_ptr, length, &
                                error_msg)
        if (len_trim(error_msg) > 0) return
        ! The %s conversion stops at a NUL. A borrowed view carries no
        ! terminator of its own: a substring points into the middle of its
        ! parent's bytes, and since #347 a character array element is followed
        ! immediately by the next element. Both print from a terminated copy of
        ! exactly the view's length.
        if (is_character_substring(arena, node_index, context) .or. &
            is_character_array_element(arena, node_index, context)) then
            call materialize_character_view(context, data_ptr, length, view_buf, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
            data_ptr = view_buf
        end if
        if (.not. emit_liric_print_string_operand_value(context%session, &
            context%str_print_format_id, data_ptr, error_msg)) return
    end subroutine lower_print_char_expr

    subroutine emit_formatted_character_array_expression(arena, node_index, &
                                                         context, fmt_id, handled, &
                                                         error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        integer(c_int32_t), intent(in) :: fmt_id
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i, count
        type(lr_operand_desc_t) :: data_ptr, length

        handled = .false.
        call set_empty(error_msg)
        if (.not. is_character_array_constructor_expression(arena, node_index, &
                                                             context)) return
        count = character_array_constructor_size(arena, node_index, context)
        if (count <= 0) return
        handled = .true.
        do i = 1, count
            call character_array_constructor_element_operands(arena, node_index, i, &
                context, data_ptr, length, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_print_string_operand_value(context%session, fmt_id, &
                                                            data_ptr, error_msg)) return
        end do
    end subroutine emit_formatted_character_array_expression

    subroutine lower_print_logical_value(context, value, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: cond
        type(lr_operand_desc_t) :: zero
        integer(c_int32_t) :: true_block
        integer(c_int32_t) :: false_block
        integer(c_int32_t) :: merge_block
        character(len=64) :: true_name
        character(len=64) :: false_name

        ! gfortran list-directed logical output is " T" / " F"; the leading
        ! blank is the list separator, so the field itself is "T" / "F".
        zero = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, value, zero, &
                                      cond, error_msg)) return

        true_block = create_liric_block(context%session)
        false_block = create_liric_block(context%session)
        merge_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, cond, true_block, &
                                    false_block, error_msg)) return

        context%string_literal_count = context%string_literal_count + 1
        true_name = ffc_unit_global_name( &
            context, 'logical.', context%string_literal_count)
        if (.not. set_liric_block(context%session, true_block, error_msg)) return
        context%current_block_id = true_block
        if (.not. emit_liric_print_string_value(context%session, &
                                                context%str_print_format_id, &
                                                trim(true_name), 'T', &
                                                error_msg)) return
        if (.not. emit_liric_br(context%session, merge_block, error_msg)) return

        context%string_literal_count = context%string_literal_count + 1
        false_name = ffc_unit_global_name( &
            context, 'logical.', context%string_literal_count)
        if (.not. set_liric_block(context%session, false_block, error_msg)) return
        context%current_block_id = false_block
        if (.not. emit_liric_print_string_value(context%session, &
                                                context%str_print_format_id, &
                                                trim(false_name), 'F', &
                                                error_msg)) return
        if (.not. emit_liric_br(context%session, merge_block, error_msg)) return

        if (.not. set_liric_block(context%session, merge_block, error_msg)) return
        context%current_block_id = merge_block
        context%current_block_terminated = .false.
        call set_empty(error_msg)
    end subroutine lower_print_logical_value


    logical function intrinsic_logical_valued_op(arena, node_index) result(is_logical)
        ! True when node_index is a binary op whose result type is LOGICAL:
        ! the six relational spellings plus the logical infix operators.
        ! `//` is absent on purpose - character concatenation is a character
        ! result and is handled by its own branch before this test runs.
        ! User-defined operators are excluded here because the caller reaches
        ! them through overloaded_operator_slot and already prints their logical
        ! results correctly; this predicate covers only the intrinsic gap (#761).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=:), allocatable :: op
        character(len=:), allocatable :: qerr
        integer :: l, r, ln, cn

        is_logical = .false.
        call get_binary_op_info(arena, node_index, op, l, r, ln, cn, qerr)
        if (.not. allocated(op)) return
        select case (trim(op))
        case ('>', '.gt.', '>=', '.ge.', '<', '.lt.', '<=', '.le.', &
              '==', '=', '.eq.', '/=', '!=', '.ne.', &
              '.and.', '.or.', '.eqv.', '.neqv.', 'and', 'or', 'eqv', 'neqv')
            is_logical = .true.
        case default
            is_logical = .false.
        end select
    end function intrinsic_logical_valued_op
end submodule print_expr
