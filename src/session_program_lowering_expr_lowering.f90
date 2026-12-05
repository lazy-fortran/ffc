submodule (session_program_lowering_impl) expr_lowering
    !! `expr_lowering` procedures, moved out of `session_program_lowering_expr_lowering.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    logical function is_present_call(arena, node_index)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        is_present_call = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (allocated(node%name)) is_present_call = same_name(node%name, &
                                                                  'present')
        end select
    end function is_present_call

    subroutine lower_present_condition(arena, node_index, context, value, &
                                       error_msg)
        ! present(arg) (i1) = the dummy's reference pointer is non-null.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: arg_name
        type(lr_operand_desc_t) :: nullptr
        integer :: symbol_index

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%arg_indices)) then
                error_msg = 'present requires one argument'
                return
            end if
            if (size(node%arg_indices) /= 1) then
                error_msg = 'present takes exactly one argument'
                return
            end if
            call identifier_name(arena, node%arg_indices(1), arg_name, error_msg)
            if (len_trim(error_msg) > 0) return
        class default
            error_msg = 'present requires a dummy argument'
            return
        end select

        symbol_index = find_symbol_compat(context, arg_name)
        if (symbol_index <= 0) then
            error_msg = 'present argument is not a dummy: '//trim(arg_name)
            return
        end if
        if (.not. context%symbols(symbol_index)%has_address) then
            error_msg = 'present requires an optional reference dummy: '// &
                        trim(arg_name)
            return
        end if
        nullptr = context%symbols(symbol_index)%address
        nullptr%kind = LR_OP_KIND_IMM_I64
        nullptr%payload = 0_c_int64_t
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, &
                context%symbols(symbol_index)%address, nullptr, value, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_present_condition

    recursive subroutine lower_logical_expression(arena, node_index, context, &
                                                  value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name
        type(lr_operand_desc_t) :: raw_value, logical_value

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'logical expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_LOGICAL, value, &
                                 error_msg)) return

        ! Lazy/LFortran permits the scalar integer-to-logical conversion used by
        ! its typed array and assignment examples. Keep the conversion at this
        ! shared value boundary so scalar assignments and array constructors use
        ! identical nonzero/zero semantics.
        if (is_integer_operand(arena, node_index, context)) then
            call lower_i32_expression(arena, node_index, context, raw_value, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, raw_value, &
                                         i32_immediate(context%session, &
                                                       0_c_int64_t), logical_value, &
                                         error_msg)) return
            if (.not. emit_liric_i1_to_i32(context%session, logical_value, value, &
                                           error_msg)) return
            return
        end if

        ! A logical-valued binary op (comparison such as x > 3, a chained
        ! comparison rewritten to 1 < x .and. x < 10, or a logical connective)
        ! reuses the IF-condition lowering, which yields the i1 truth value.
        if (is_binary_op(arena, node_index)) then
            call lower_i1_condition(arena, node_index, context, value, error_msg)
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, &
                                  error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. is_logical_literal(arena, node_index)) then
                error_msg = 'direct LIRIC session expected a logical literal: '// &
                            trim(lit_value)//' (type='//trim(lit_type)//')'
                return
            end if
            value = i32_immediate(context%session, logical_i32_value(lit_value))
            call set_empty(error_msg)
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'logical identifier was not declared: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_LOGICAL) then
                error_msg = 'logical expression used non-logical identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_i32_load(context%session,  &
                    context%symbols(symbol_index)%address, value, &
                    error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index > 0 .and. &
                is_type_bound_method_call(arena, node, context)) then
                call lower_method_call_value(arena, node, context, VALUE_LOGICAL, &
                                             value, error_msg)
            else if (node%base_expr_index > 0) then
                call lower_derived_component_element_load(arena, node, context, &
                                                          value, error_msg)
            else if (.not. is_contained_function_reference(node, context) .and. &
                ((node%is_array_access .and. &
                  array_access_value_kind(node, context) == VALUE_LOGICAL) .or. &
                 is_allocatable_element_ref(node, context) .or. &
                 is_declared_array_element_ref(node, context))) then
                ! Logical array element occupies an i32 slot; the load yields the
                ! 0/1 value the logical-context callers expect. Allocatable
                ! logical refs reuse the same i32-slot load.
                call lower_i32_array_element(arena, node, context, value, &
                                             error_msg)
            else
                call lower_logical_call(arena, node, context, value, error_msg)
            end if
        type is (component_access_node)
            call lower_derived_component_load(arena, node, context, value, error_msg)
        class default
            error_msg = 'ffc direct-session lowering only supports logical '// &
                        'literals, identifiers, and contained calls'
        end select
    end subroutine lower_logical_expression

    subroutine lower_logical_call(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: raw
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        character(len=:), allocatable :: call_name
        integer :: call_arg_count
        integer :: call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)
        integer :: external_index

        if (allocated(node%name)) then
            if (same_name(node%name, 'merge') .and. &
            .not. is_contained_function_reference(node, context) .and. &
            external_procedure_index(context, node%name) == 0) then
                call lower_merge_call(arena, node, VALUE_LOGICAL, context, value, &
                                      error_msg)
                return
            end if
        end if

        if (node%is_array_access .and. &
            .not. is_contained_function_reference(node, context)) then
            call unsupported_feature_error('array expression', &
                                           node%line, node%column, &
                                           'direct LIRIC session does not '// &
                                           'support reading array elements', &
                                           error_msg)
            return
        end if
        if (.not. allocated(node%name)) then
            error_msg = 'direct LIRIC session logical function call requires a name'
            return
        end if
        ! Resolve generic -> specific (#249 B7c).
        call call_argument_kinds(arena, node, context, VALUE_LOGICAL, &
                                call_arg_count, call_arg_kinds)
        call call_argument_ranks(arena, node, context, call_arg_count, &
                                 call_arg_ranks)
        call reject_monomorphized_call(context, trim(node%name), node%line, &
                                       node%column, error_msg)
        if (len_trim(error_msg) > 0) return
        call_name = degeneric_call_name(context, node%name, &
            call_arg_count, call_arg_kinds, call_arg_ranks)

        if (same_name(call_name, 'ieee_is_nan') .and. &
            .not. is_contained_logical_function(context, call_name)) then
            call lower_ieee_is_nan_intrinsic(arena, node, context, value, &
                                             error_msg)
            return
        end if
        if (is_ieee_logical_inquiry(call_name) .and. &
            .not. is_contained_logical_function(context, call_name)) then
            call lower_ieee_logical_inquiry(arena, node, context, value, &
                                            error_msg)
            return
        end if

        if (same_name(call_name, 'kind') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_kind_intrinsic(arena, node, context, value, error_msg)
            return
        end if
        if (same_name(call_name, 'c_associated') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_c_associated(arena, node%arg_indices, context, value, &
                                    error_msg)
            return
        end if
        if (same_name(call_name, 'associated') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_associated(arena, node%arg_indices, context, value, &
                                  error_msg)
            return
        end if
        if (same_name(call_name, 'allocated') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_allocated(arena, node%arg_indices, context, value, &
                                 error_msg)
            return
        end if
        if (same_name(call_name, 'btest') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_btest_intrinsic(arena, node, context, value, error_msg)
            return
        end if
        if ((same_name(call_name, 'same_type_as') .or. &
             same_name(call_name, 'extends_type_of')) .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_type_inquiry(arena, node, call_name, context, value, &
                                    error_msg)
            return
        end if
        if (is_lexical_compare_name(call_name) .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_lexical_compare(arena, node, call_name, context, value, &
                                       error_msg)
            return
        end if
        if (same_name(call_name, 'dot_product') .and. .not. &
            is_contained_logical_function(context, call_name)) then
            call lower_logical_dot_product_intrinsic(arena, node, context, &
                                                     value, error_msg)
            return
        end if
        if ((same_name(call_name, 'all') .or. same_name(call_name, 'any')) &
            .and. .not. is_contained_logical_function(context, call_name)) then
            block
                logical :: handled
                call try_alloc_component_mask_reduction(arena, node, context, &
                    same_name(call_name, 'all'), handled, value, error_msg)
                if (handled .or. len_trim(error_msg) > 0) return
            end block
            if (same_name(call_name, 'all')) then
                call lower_logical_array_all_intrinsic(arena, node, context, &
                                                       value, error_msg)
            else
                call lower_logical_array_any_intrinsic(arena, node, context, &
                                                       value, error_msg)
            end if
            return
        end if
        ! Fortran does not short-circuit `.and.`. Resolve the index first and
        ! only inspect the external-procedure table after proving it is valid;
        ! a contained logical function has no external-table entry (#576).
        external_index = external_procedure_index(context, call_name)
        if (external_index > 0) then
            if (context%external_procedures(external_index)%by_reference .and. &
                .not. context%external_procedures(external_index)%is_bind_c) then
                call lower_module_proc_i32_call(arena, node, external_index, &
                    context, value, error_msg, call_name, VALUE_LOGICAL)
                return
            else if (context%external_procedures(external_index)%is_bind_c .or. &
                .not. context%external_procedures(external_index)%by_reference) then
                if (allocated(node%arg_indices)) then
                    call prepare_bind_c_args(arena, node%arg_indices, &
                        external_index, context, args, copyback_indices, error_msg)
                else
                    call prepare_bind_c_args(arena, NO_ACTUAL_ARGS, &
                        external_index, context, args, copyback_indices, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                if (.not. emit_c_i32_call(context%session, &
                        trim(context%external_procedures(external_index)%c_name), &
                        args, value, error_msg)) return
                ! A C _Bool result defines only the low byte of the register.
                if (context%external_procedures(external_index)% &
                    return_logical_bytes == 1) then
                    raw = value
                    if (.not. emit_i32_binary(context%session, LR_OP_AND, raw, &
                            i32_immediate(context%session, 255_c_int64_t), value, &
                            error_msg)) return
                end if
                call copy_back_reference_args(context, args, copyback_indices, &
                                              error_msg)
                return
            end if
        end if
        if (.not. is_contained_logical_function(context, call_name)) then
            call unsupported_feature_error('scalar logical function call', &
                                           node%line, node%column, &
                                           'direct LIRIC session only '// &
                                           'supports contained logical '// &
                                           'functions', error_msg)
            return
        end if

        if (allocated(node%arg_indices)) then
            call prepare_reference_args(arena, node%arg_indices, context, &
                                        VALUE_LOGICAL, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call prepare_reference_args(arena, NO_ACTUAL_ARGS, context, &
                                        VALUE_LOGICAL, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        if (.not. emit_i32_call(context%session, call_emit_name(arena, call_name, &
                                                         context), &
                                args, value, error_msg)) return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_logical_call

    ! Mixed int/real arithmetic: an integer operand in a real expression
    ! coerces to the expression's real kind (Fortran type promotion). Detect
    ! integer-typed subexpressions and emit SITOFP rather than rejecting them.
    recursive subroutine lower_f32_operand(arena, node_index, context, &
                                           value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: int_value
        type(lr_operand_desc_t) :: wide_value
        integer :: integer_kind

        integer_kind = integer_operand_kind(arena, node_index, context)
        if (integer_kind > 0) then
            call lower_integer_operand(arena, node_index, integer_kind, context, &
                                       int_value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_integer_to_f32(context%session, int_value, value, &
                                            error_msg)) return
            return
        end if
        ! A wider real subexpression used in an f32 context is evaluated at its
        ! declared kind and narrowed only after the operation. This matters for
        ! unary expressions such as ``-real8_value``: the unary node itself is
        ! lowered by the f32 expression path when its array/assignment target is
        ! default real, but its operand must not be treated as an f32 identifier.
        if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F64) then
            call lower_f64_expression(arena, node_index, context, wide_value, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_to_f32(context%session, wide_value, value, &
                                            error_msg)) return
            return
        end if
        call lower_f32_expression(arena, node_index, context, value, error_msg)
    end subroutine lower_f32_operand

    recursive subroutine lower_f64_operand(arena, node_index, context, &
                                           value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: int_value
        integer :: integer_kind

        integer_kind = integer_operand_kind(arena, node_index, context)
        if (integer_kind > 0) then
            call lower_integer_operand(arena, node_index, integer_kind, context, &
                                       int_value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_integer_to_f64(context%session, int_value, value, &
                                            error_msg)) return
            return
        end if
        ! A default-real (f32) sub-expression used in an f64 context promotes to
        ! f64, matching Fortran's mixed-kind arithmetic (e.g. an f64 result body
        ! that adds an f32 dummy argument).
        if (scalar_real_expr_kind(arena, node_index, context) == VALUE_F32) then
            call lower_f32_expression(arena, node_index, context, int_value, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_to_f64(context%session, int_value, value, &
                                            error_msg)) return
            return
        end if
        call lower_f64_expression(arena, node_index, context, value, error_msg)
    end subroutine lower_f64_operand

    ! True when the node is an integer-typed scalar subexpression: an integer
    ! literal, an i32 identifier, or a binary op whose operands are both
    ! integer. Used to decide whether a real expression's operand needs
    ! int->real coercion. A mixed op (one real operand) is not integer, so the
    ! coercion happens one level down on the integer sub-operand.
    recursive function is_integer_operand(arena, node_index, context) &
        result(is_int)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        logical :: is_int

        is_int = integer_operand_kind(arena, node_index, context) > 0
    end function is_integer_operand

    recursive integer function integer_operand_kind(arena, node_index, context) &
        result(kind)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index, bl, br, blin, bcol, left_kind, right_kind
        character(len=:), allocatable :: id_name, id_err, bin_op
        integer :: call_arg_count, call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)
        character(len=:), allocatable :: call_name

        kind = 0
        if (.not. node_exists(arena, node_index)) return
        left_kind = bound_cached_kind(context, node_index)
        if (left_kind /= 0) then
            select case (left_kind)
            case (VALUE_I32, VALUE_I64, VALUE_I8, VALUE_I16)
                kind = left_kind
            end select
            return
        end if

        if (is_literal(arena, node_index)) then
            if (is_real_literal(arena, node_index) .or. &
                is_logical_literal(arena, node_index) .or. &
                is_character_literal(arena, node_index)) return
            kind = VALUE_I32
            if (operand_has_value_kind(arena, node_index, context, VALUE_I64)) &
                kind = VALUE_I64
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, id_err)
            if (len_trim(id_err) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) return
            if (context%symbols(symbol_index)%is_array) return
            select case (context%symbols(symbol_index)%value_kind)
            case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64)
                kind = context%symbols(symbol_index)%value_kind
            end select
            return
        end if

        if (is_integer_component_access(arena, node_index, context)) then
            select type (node => arena%entries(node_index)%node)
            type is (component_access_node)
                kind = derived_component_access_kind(arena, node, context)
            end select
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index > 0) return
            if (.not. allocated(node%name)) return
            symbol_index = resolve_symbol_at_node(context, node_index, node%name)
            if (symbol_index > 0) then
                if (is_elementwise_array_operand(context, symbol_index)) then
                    kind = integer_element_kind(arena, node, symbol_index, context)
                    return
                end if
            end if
            if (symbol_index <= 0 .and. .not. &
                is_contained_i32_function(context, node%name) .and. &
                external_procedure_index(context, node%name) <= 0) then
                kind = integer_intrinsic_result_kind(arena, node, context)
                if (kind > 0) return
                ! HUGE, TINY and EPSILON have the kind of their argument.
                if (is_real_inquiry_intrinsic(node%name)) then
                    if (allocated(node%arg_indices)) then
                        if (size(node%arg_indices) == 1) kind = &
                            integer_operand_kind(arena, node%arg_indices(1), context)
                    end if
                    return
                end if
            end if
            call call_argument_kinds(arena, node, context, VALUE_I32, &
                                     call_arg_count, call_arg_kinds)
            call call_argument_ranks(arena, node, context, call_arg_count, &
                                     call_arg_ranks)
            call_name = degeneric_call_name(context, node%name, &
                call_arg_count, call_arg_kinds, call_arg_ranks)
            if (is_contained_i32_function(context, call_name)) then
                kind = VALUE_I32
            else if (.not. is_contained_function_reference(node, context) .and. &
                     external_procedure_index(context, call_name) == 0) then
                kind = frontend_scalar_integer_kind(node)
            end if
            return
        end select

        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bl, br, &
                                    blin, bcol, id_err)
            if (len_trim(id_err) > 0) return
            select case (trim(adjustl(lowercase_text(bin_op))))
            case ('+', '-', '*', '/', '**')
                left_kind = integer_operand_kind(arena, bl, context)
                right_kind = integer_operand_kind(arena, br, context)
                if (left_kind > 0 .and. right_kind > 0) then
                    kind = wider_integer_kind(left_kind, right_kind)
                end if
            end select
        end if
    end function integer_operand_kind

    integer function integer_element_kind(arena, node, symbol_index, context) &
            result(kind)
        ! a(i, j) with one scalar subscript per dimension is an integer scalar
        ! of the array's kind. Sections stay array-valued.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(in) :: context
        integer :: i

        kind = 0
        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) /= context%symbols(symbol_index)%array_rank) &
            return
        do i = 1, size(node%arg_indices)
            if (.not. node_exists(arena, node%arg_indices(i))) return
            select type (arg => arena%entries(node%arg_indices(i))%node)
            type is (range_expression_node)
                return
            type is (array_slice_node)
                return
            end select
            if (expression_value_rank(arena, node%arg_indices(i), context) /= 0) &
                return
        end do
        select case (context%symbols(symbol_index)%value_kind)
        case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64)
            kind = context%symbols(symbol_index)%value_kind
        end select
    end function integer_element_kind

    recursive integer function integer_intrinsic_result_kind(arena, node, &
                                                             context) result(kind)
        ! Integer-valued intrinsic references, so that an integer quotient such
        ! as mod(i, j) / j is not evaluated in real arithmetic (F2018 10.1.5.2.2).
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: i, arg_kind

        kind = 0
        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) < 1) return
        select case (lowercase_text(trim(node%name)))
        case ('ishft', 'ishftc', 'ibset', 'ibclr', 'ibits', 'shiftl', &
                'shiftr', 'shifta', 'bit_size')
            ! The kind of I alone (16.9).
            kind = integer_operand_kind(arena, node%arg_indices(1), context)
        case ('popcnt', 'poppar', 'leadz', 'trailz', 'exponent')
            kind = VALUE_I32
        case ('mod', 'modulo', 'abs', 'iabs', 'min', 'max', 'min0', 'max0', &
                'sign', 'isign', 'dim', 'idim', 'iand', 'ior', 'ieor', 'not')
            do i = 1, size(node%arg_indices)
                arg_kind = integer_operand_kind(arena, node%arg_indices(i), context)
                if (arg_kind <= 0) then
                    kind = 0
                    return
                end if
                if (i == 1) then
                    kind = arg_kind
                else
                    kind = wider_integer_kind(kind, arg_kind)
                end if
            end do
        case ('int', 'nint', 'floor', 'ceiling', 'ifix', 'idint', 'idnint', &
                'len', 'len_trim', 'ichar', 'iachar')
            ! A KIND= argument may select another integer kind.
            if (size(node%arg_indices) == 1) kind = VALUE_I32
        end select
    end function integer_intrinsic_result_kind

    ! The frontend types an intrinsic function reference such as SIZE or
    ! THIS_IMAGE. Its scalar integer result needs int->real coercion.
    integer function frontend_scalar_integer_kind(node) result(kind)
        type(call_or_subscript_node), intent(in) :: node

        kind = 0
        if (.not. node%resolved_type_found) return
        if (node%resolved_type_kind /= TINT .or. node%resolved_rank /= 0) return
        select case (node%resolved_kind_value)
        case (1)
            kind = VALUE_I8
        case (2)
            kind = VALUE_I16
        case (8)
            kind = VALUE_I64
        case default
            kind = VALUE_I32
        end select
    end function frontend_scalar_integer_kind

    integer function wider_integer_kind(left_kind, right_kind) result(kind)
        integer, intent(in) :: left_kind, right_kind

        if (left_kind == VALUE_I64 .or. right_kind == VALUE_I64) then
            kind = VALUE_I64
        else if (left_kind == VALUE_I32 .or. right_kind == VALUE_I32) then
            kind = VALUE_I32
        else if (left_kind == VALUE_I16 .or. right_kind == VALUE_I16) then
            kind = VALUE_I16
        else
            kind = VALUE_I8
        end if
    end function wider_integer_kind

    recursive subroutine lower_integer_operand(arena, node_index, integer_kind, &
                                                context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index, integer_kind
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        select case (integer_kind)
        case (VALUE_I8)
            call lower_i8_expression(arena, node_index, context, value, error_msg)
        case (VALUE_I16)
            call lower_i16_expression(arena, node_index, context, value, error_msg)
        case (VALUE_I64)
            call lower_i64_expression(arena, node_index, context, value, error_msg)
        case default
            call lower_i32_expression(arena, node_index, context, value, error_msg)
        end select
    end subroutine lower_integer_operand

    ! True when the node is a scalar derived-type component read whose
    ! component is integer-valued. Allocatable, pointer and array components
    ! keep their own lowering paths and are excluded.
    logical function is_integer_component_access(arena, node_index, context) &
        result(is_int)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, comp_index

        is_int = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (acc => arena%entries(node_index)%node)
        type is (component_access_node)
            ! A base that is not a declared derived value (a complex %re/%im
            ! access, for instance) has no integer component to read.
            type_index = component_base_type_index(arena, acc%base_expr_index, &
                                                   context)
            if (type_index <= 0) return
            comp_index = find_derived_component(context, type_index, &
                                                acc%component_name)
            if (comp_index <= 0) return
            if (component_is_allocatable(context, type_index, comp_index)) return
            if (component_is_indirect(context, type_index, comp_index)) return
            select case (component_kind(context, type_index, comp_index))
            case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64)
                is_int = .true.
            end select
        end select
    end function is_integer_component_access

    recursive subroutine lower_f32_expression(arena, node_index, context, &
                                              value, error_msg)
        use, intrinsic :: iso_c_binding, only: c_float
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        real(c_float) :: literal_value_f32
        real(c_double) :: literal_value_f64
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        type(lr_operand_desc_t) :: call_args(2)
        integer :: opcode
        integer :: symbol_index
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'real expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_F32, value, &
                                 error_msg)) return

        if (is_statement_function_call(arena, node_index, context)) then
            call lower_statement_function_call(arena, node_index, VALUE_F32, &
                                               context, value, error_msg)
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, &
                                  error_msg)
            if (len_trim(error_msg) > 0) return
            call parse_f64_literal(lit_value, context, literal_value_f64, &
                                   error_msg, node_index)
            if (len_trim(error_msg) > 0) return
            literal_value_f32 = real(literal_value_f64, c_float)
            value = liric_f32_immediate(context%session, literal_value_f32)
            return
        end if

        if (is_binary_op(arena, node_index)) then
            block
                integer :: op_slot
                if (overloaded_operator_slot(arena, node_index, context, op_slot)) &
                    then
                    call lower_overloaded_operator(arena, node_index, op_slot, &
                                                   context, value, error_msg)
                    return
                end if
            end block
            ! An integer operation keeps integer semantics and converts its
            ! result (F2018 10.1.5.2.2), so 7/2 in a real context is 3.0.
            if (integer_operand_kind(arena, node_index, context) > 0) then
                call lower_f32_operand(arena, node_index, context, value, error_msg)
                return
            end if
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_f32_operand(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            ! -x is -0.0 - x, so that -(+0.0) is -0.0 (IEEE 754 negate).
            if (is_unary_minus_op(arena, node_index)) &
                lhs = liric_f32_immediate(context%session, -0.0_c_float)
            call lower_f32_operand(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            if (trim(bin_op) == '**') then
                ! f32 exponentiation: call libm powf(f32, f32).
                call_args(1) = lhs
                call_args(2) = rhs
                if (.not. emit_liric_f32_call(context%session, 'powf', &
                                              call_args, value, error_msg)) &
                    return
                return
            end if
            call real_opcode(bin_op, bin_line, bin_col, opcode, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_binary(context%session, opcode, lhs, rhs, &
                                            value, error_msg)) return
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'real identifier was not declared: '//trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_F32) then
                error_msg = 'real(4) expression used non-f32 identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_liric_f32_load( &
                    context%session, context%symbols(symbol_index)%address, &
                    value, error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index > 0 .and. &
                is_type_bound_method_call(arena, node, context)) then
                call lower_method_call_value(arena, node, context, VALUE_F32, &
                                             value, error_msg)
            else if (node%base_expr_index > 0) then
                call lower_derived_component_element_load(arena, node, context, &
                                                          value, error_msg)
            else
                call lower_f32_call(arena, node, context, value, error_msg)
            end if
        type is (component_access_node)
            block
                logical :: matched
                call lower_complex_component_access_load(arena, node, context, &
                    .true., value, matched, error_msg)
                if (matched .or. len_trim(error_msg) > 0) return
            end block
            if (integer_operand_kind(arena, node_index, context) > 0) then
                call lower_f32_operand(arena, node_index, context, value, &
                                       error_msg)
                return
            end if
            call lower_derived_component_load(arena, node, context, value, error_msg)
        class default
            call unsupported_expression_node(arena, node_index, 'real(4)', &
                                             error_msg)
        end select
    end subroutine lower_f32_expression

    subroutine lower_f32_call(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        type(lr_operand_desc_t) :: element_addr
        type(lr_operand_desc_t) :: wide_value
        integer, allocatable :: copyback_indices(:)
        integer :: intrinsic_id
        character(len=:), allocatable :: call_name
        integer :: call_arg_count
        integer :: call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)
        integer :: external_index

        if (.not. is_contained_function_reference(node, context) .and. &
            (node%is_array_access .or. is_allocatable_element_ref(node, context) &
             .or. is_declared_array_element_ref(node, context))) then
            call lower_array_element_address_for_kind(arena, node, context, &
                VALUE_F32, element_addr, error_msg, 'array expression')
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_load(context%session, element_addr, value, &
                                          error_msg)) then
                error_msg = 'f32_arr_read: '//error_msg
            end if
            return
        end if
        if (.not. allocated(node%name)) then
            error_msg = 'direct LIRIC session real(4) function call requires a name'
            return
        end if

        if (same_name(node%name, 'merge') .and. &
            .not. is_contained_function_reference(node, context) .and. &
            external_procedure_index(context, node%name) == 0) then
            call lower_merge_call(arena, node, VALUE_F32, context, value, &
                                  error_msg)
            return
        end if

        ! A contained real(8) function called in a real(4) expression still
        ! returns through the f64 ABI. Lower the call at its declared kind and
        ! narrow the result only after the call (#448). This path is also used
        ! while lowering mutually recursive same-unit functions, so the callee
        ! name must remain resolved against the current procedure context.
        if (is_contained_f64_function(context, node%name)) then
            call lower_f64_call(arena, node, context, wide_value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_to_f32(context%session, wide_value, value, &
                                            error_msg)) return
            return
        end if
        if (.not. is_contained_function_reference(node, context)) then
            if (complex_component_kind(arena, node, context) /= SCALAR_REAL_NONE) then
                call lower_complex_component_conversion(arena, node, context, &
                                                        VALUE_F32, value, error_msg)
                return
            end if
        end if
        if (is_proc_pointer_call(context, node%name)) then
            call lower_f32_proc_ptr_call(arena, node, context, value, error_msg)
            return
        end if
        ! Resolve generic -> specific (#249 B7c).
        call call_argument_kinds(arena, node, context, VALUE_F32, &
                                call_arg_count, call_arg_kinds)
        call call_argument_ranks(arena, node, context, call_arg_count, &
                                 call_arg_ranks)
        call reject_monomorphized_call(context, trim(node%name), node%line, &
                                       node%column, error_msg)
        if (len_trim(error_msg) > 0) return
        call_name = degeneric_call_name(context, node%name, &
            call_arg_count, call_arg_kinds, call_arg_ranks)

        if (is_contained_f32_function(context, call_name)) then
            call lower_contained_f32_call_named(arena, node, context, call_name, &
                                                value, error_msg)
            return
        end if

        if (same_name(call_name, 'ieee_value') .and. &
            .not. is_contained_f32_function(context, call_name)) then
            call lower_ieee_value_intrinsic(arena, node, context, VALUE_F32, &
                                            value, error_msg)
            return
        end if

        external_index = external_procedure_index(context, call_name)
        if (external_index > 0) then
            if (context%external_procedures(external_index)%by_reference .and. &
                .not. context%external_procedures(external_index)%is_bind_c) then
                call lower_module_proc_f32_call(arena, node, external_index, &
                    context, value, error_msg, call_name)
                return
            else if (.not. context%external_procedures(external_index)%by_reference) then
                if (allocated(node%arg_indices)) then
                    call prepare_bind_c_args(arena, node%arg_indices, external_index, &
                        context, args, copyback_indices, error_msg)
                else
                    call prepare_bind_c_args(arena, NO_ACTUAL_ARGS, external_index, &
                        context, args, copyback_indices, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                if (.not. emit_c_f32_call(context%session, &
                        trim(context%external_procedures(external_index)%c_name), &
                        args, value, error_msg)) return
                call copy_back_reference_args(context, args, copyback_indices, &
                                              error_msg)
                return
            end if
        end if

        if (same_name(call_name, 'transfer') .and. .not. &
            is_contained_f32_function(context, call_name)) then
            block
                logical :: handled
                call lower_transfer_intrinsic(arena, node, context, VALUE_F32, &
                                              value, handled, error_msg)
                if (handled) return
                if (len_trim(error_msg) > 0) return
            end block
        end if

        if (same_name(call_name, 'float') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_legacy_integer_conversion(arena, node, context, .false., &
                                                 value, error_msg)
            return
        end if
        if (same_name(call_name, 'dfloat') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            block
                type(lr_operand_desc_t) :: wide_value
                call lower_legacy_integer_conversion(arena, node, context, .true., &
                                                     wide_value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f64_to_f32(context%session, wide_value, &
                                                value, error_msg)) return
            end block
            return
        end if
        if (same_name(call_name, 'sngl') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_legacy_double_narrowing(arena, node, context, value, &
                                               error_msg)
            return
        end if

        if ((same_name(call_name, 'amin0') .or. same_name(call_name, 'amin1')) .and. &
            .not. is_contained_f32_function(context, call_name)) then
            call lower_f32_minmax_intrinsic(arena, node, LR_FCMP_OLE, context, &
                                             value, error_msg)
            return
        end if
        intrinsic_id = f64_intrinsic_id(call_name)
        if (intrinsic_id /= F64_INTRINSIC_NONE) then
            call lower_f32_intrinsic_call(arena, node, intrinsic_id, context, &
                                          value, error_msg)
            return
        end if

        if (is_real_inquiry_intrinsic(call_name)) then
            call lower_real_inquiry_intrinsic(arena, node, context, VALUE_F32, &
                                              value, error_msg)
            return
        end if

        if (is_real_array_reduction(arena, node, context, VALUE_F32)) then
            call lower_array_reduction_intrinsic(arena, node, context, value, &
                                                 error_msg, trim(call_name))
            return
        end if

        if (is_real_dot_product(arena, node, context, VALUE_F32)) then
            call lower_f32_dot_product_intrinsic(arena, node, context, value, &
                                                 error_msg)
            return
        end if

        call unsupported_feature_error('scalar real(4) function call', &
                                       node%line, node%column, &
                                       'direct LIRIC session only '// &
                                       'supports contained real(4) '// &
                                       'functions and supported intrinsics', &
                                       error_msg)
    end subroutine lower_f32_call

    subroutine lower_contained_f32_call_named(arena, node, context, call_name, &
                                              value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: call_name
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)

        if (allocated(node%arg_indices)) then
            call prepare_reference_args(arena, node%arg_indices, context, &
                                        VALUE_F32, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call prepare_reference_args(arena, NO_ACTUAL_ARGS, context, &
                                        VALUE_F32, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        if (.not. emit_liric_f32_call(context%session, &
                call_emit_name(arena, call_name, context), args, value, &
                                      error_msg)) return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_contained_f32_call_named

    recursive subroutine lower_f64_expression(arena, node_index, context, &
                                              value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        real(c_double) :: literal_value
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        type(lr_operand_desc_t) :: call_args(2)
        integer :: opcode
        integer :: symbol_index
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'real expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_F64, value, &
                                 error_msg)) return

        if (is_statement_function_call(arena, node_index, context)) then
            call lower_statement_function_call(arena, node_index, VALUE_F64, &
                                               context, value, error_msg)
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, &
                                  error_msg)
            if (len_trim(error_msg) > 0) return
            call parse_f64_literal(lit_value, context, literal_value, error_msg, &
                                   node_index)
            if (len_trim(error_msg) > 0) return
            value = liric_f64_immediate(context%session, literal_value)
            return
        end if

        if (is_binary_op(arena, node_index)) then
            block
                integer :: op_slot
                if (overloaded_operator_slot(arena, node_index, context, op_slot)) &
                    then
                    call lower_overloaded_operator(arena, node_index, op_slot, &
                                                   context, value, error_msg)
                    return
                end if
            end block
            ! An integer operation keeps integer semantics and converts its
            ! result (F2018 10.1.5.2.2), so 7/2 in a real context is 3.0.
            if (integer_operand_kind(arena, node_index, context) > 0) then
                call lower_f64_operand(arena, node_index, context, value, error_msg)
                return
            end if
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_f64_operand(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            if (is_unary_minus_op(arena, node_index)) &
                lhs = liric_f64_immediate(context%session, -0.0_c_double)
            call lower_f64_operand(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            if (trim(bin_op) == '**') then
                ! Real exponentiation lowers to a libm pow(f64, f64) call.
                call_args(1) = lhs
                call_args(2) = rhs
                if (.not. emit_liric_f64_call(context%session, 'pow', &
                                              call_args, value, error_msg)) &
                    return
                return
            end if
            call real_opcode(bin_op, bin_line, bin_col, opcode, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_binary(context%session, opcode, lhs, rhs, &
                                            value, error_msg)) return
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'real identifier was not declared: '//trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_F64) then
                error_msg = 'real expression used non-real identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_liric_f64_load( &
                    context%session, context%symbols(symbol_index)%address, &
                    value, error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index > 0 .and. &
                is_type_bound_method_call(arena, node, context)) then
                call lower_method_call_value(arena, node, context, VALUE_F64, &
                                             value, error_msg)
            else if (node%base_expr_index > 0) then
                call lower_derived_component_element_load(arena, node, context, &
                                                          value, error_msg)
            else
                call lower_f64_call(arena, node, context, value, error_msg)
            end if
        type is (component_access_node)
            block
                logical :: matched
                call lower_complex_component_access_load(arena, node, context, &
                    .false., value, matched, error_msg)
                if (matched .or. len_trim(error_msg) > 0) return
            end block
            if (integer_operand_kind(arena, node_index, context) > 0) then
                call lower_f64_operand(arena, node_index, context, value, &
                                       error_msg)
                return
            end if
            call lower_derived_component_load(arena, node, context, value, error_msg)
        class default
            call unsupported_expression_node(arena, node_index, 'real(8)', &
                                             error_msg)
        end select
    end subroutine lower_f64_expression

    recursive subroutine lower_f64_call(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: element_addr
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: intrinsic_id
        character(len=:), allocatable :: call_name
        integer :: call_arg_count
        integer :: call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)

        if (.not. is_contained_function_reference(node, context) .and. &
            (node%is_array_access .or. is_allocatable_element_ref(node, context) &
             .or. is_declared_array_element_ref(node, context))) then
            call lower_array_element_address_for_kind(arena, node, context, &
                VALUE_F64, element_addr, error_msg, 'array expression')
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_load(context%session, element_addr, value, &
                                          error_msg)) then
                error_msg = 'f64_arr_read: '//error_msg
            end if
            return
        end if
        if (.not. allocated(node%name)) then
            error_msg = 'direct LIRIC session real function call requires a name'
            return
        end if

        if (same_name(node%name, 'merge') .and. &
            .not. is_contained_function_reference(node, context) .and. &
            external_procedure_index(context, node%name) == 0) then
            call lower_merge_call(arena, node, VALUE_F64, context, value, &
                                  error_msg)
            return
        end if
        if (.not. is_contained_function_reference(node, context)) then
            if (complex_component_kind(arena, node, context) /= SCALAR_REAL_NONE) then
                call lower_complex_component_conversion(arena, node, context, &
                                                        VALUE_F64, value, error_msg)
                return
            end if
        end if
        ! Indirect call through a procedure dummy or a resolved scalar
        ! procedure pointer (#467).  The latter is validated inside the
        ! lowering helper before its f64 ABI is emitted.
        if (is_proc_pointer_call(context, node%name)) then
            call lower_f64_proc_ptr_call(arena, node, context, value, error_msg)
            return
        end if

        ! Resolve generic -> specific (#249 B7c).
        call call_argument_kinds(arena, node, context, VALUE_F64, &
                                call_arg_count, call_arg_kinds)
        call call_argument_ranks(arena, node, context, call_arg_count, &
                                 call_arg_ranks)
        call reject_monomorphized_call(context, trim(node%name), node%line, &
                                       node%column, error_msg)
        if (len_trim(error_msg) > 0) return
        call_name = degeneric_call_name(context, node%name, &
            call_arg_count, call_arg_kinds, call_arg_ranks)

        if (is_contained_f64_function(context, call_name)) then
            call lower_contained_f64_call_named(arena, node, context, call_name, &
                                                value, error_msg)
            return
        end if

        if (same_name(call_name, 'ieee_value') .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_ieee_value_intrinsic(arena, node, context, VALUE_F64, &
                                            value, error_msg)
            return
        end if

        if (external_procedure_index(context, call_name) > 0) then
            if (context%external_procedures( &
                    external_procedure_index(context, call_name))%by_reference .and. &
                .not. context%external_procedures( &
                    external_procedure_index(context, call_name))%is_bind_c) then
                call lower_module_proc_f64_call(arena, node, &
                    external_procedure_index(context, call_name), context, value, &
                    error_msg, call_name)
                return
            end if
            if (allocated(node%arg_indices)) then
                call prepare_bind_c_args(arena, node%arg_indices, &
                    external_procedure_index(context, call_name), context, args, &
                    copyback_indices, error_msg)
            else
                call prepare_bind_c_args(arena, NO_ACTUAL_ARGS, &
                    external_procedure_index(context, call_name), context, args, &
                    copyback_indices, error_msg)
            end if
            if (len_trim(error_msg) > 0) return
            if (.not. emit_c_f64_call(context%session, &
                    trim(context%external_procedures( &
                    external_procedure_index(context, call_name))%c_name), args, &
                    value, error_msg)) return
            call copy_back_reference_args(context, args, copyback_indices, error_msg)
            return
        end if

        if (same_name(call_name, 'dabs') .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_f64_abs_intrinsic(arena, node, context, value, error_msg)
            return
        end if

        if (same_name(call_name, 'transfer') .and. .not. &
            is_contained_f64_function(context, call_name)) then
            block
                logical :: handled
                call lower_transfer_intrinsic(arena, node, context, VALUE_F64, &
                                              value, handled, error_msg)
                if (handled) return
                if (len_trim(error_msg) > 0) return
            end block
        end if

        if (same_name(call_name, 'float') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            block
                type(lr_operand_desc_t) :: narrow_value
                call lower_legacy_integer_conversion(arena, node, context, .false., &
                                                     narrow_value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f32_to_f64(context%session, narrow_value, &
                                                value, error_msg)) return
            end block
            return
        end if
        if (same_name(call_name, 'dfloat') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_legacy_integer_conversion(arena, node, context, .true., &
                                                 value, error_msg)
            return
        end if
        if (same_name(call_name, 'sngl') .and. &
            .not. is_contained_f32_function(context, call_name) .and. &
            .not. is_contained_f64_function(context, call_name)) then
            block
                type(lr_operand_desc_t) :: narrow_value
                call lower_legacy_double_narrowing(arena, node, context, &
                                                   narrow_value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f32_to_f64(context%session, narrow_value, &
                                                value, error_msg)) return
            end block
            return
        end if

        if (same_name(call_name, 'dmin1') .and. &
            .not. is_contained_f64_function(context, call_name)) then
            call lower_f64_minmax_intrinsic(arena, node, LR_FCMP_OLE, context, &
                                             value, error_msg)
            return
        end if
        intrinsic_id = f64_intrinsic_id(call_name)
        if (intrinsic_id /= F64_INTRINSIC_NONE) then
            call lower_f64_intrinsic_call(arena, node, intrinsic_id, context, &
                                          value, error_msg)
            return
        end if

        if (is_real_inquiry_intrinsic(call_name)) then
            call lower_real_inquiry_intrinsic(arena, node, context, VALUE_F64, &
                                              value, error_msg)
            return
        end if
        ! dble(x) is identical to real(x, kind=8): promote/convert any type to f64.
        if (same_name(call_name, 'dble') .and. .not. &
            is_contained_f64_function(context, call_name)) then
            call lower_f64_real_intrinsic(arena, node, context, value, error_msg)
            return
        end if
        if (is_real_array_reduction(arena, node, context, VALUE_F64)) then
            call lower_array_reduction_intrinsic(arena, node, context, value, &
                                                 error_msg, trim(call_name))
            return
        end if

        if (is_real_dot_product(arena, node, context, VALUE_F64)) then
            call lower_f64_dot_product_intrinsic(arena, node, context, value, &
                                                 error_msg)
            return
        end if

        if (node%is_intrinsic) then
            call unsupported_intrinsic_error(node, error_msg)
        else
            call unsupported_feature_error('scalar real function call', &
                                           node%line, node%column, &
                                           'direct LIRIC session only '// &
                                           'supports contained real '// &
                                           'functions and supported '// &
                                           'intrinsics', error_msg)
        end if
    end subroutine lower_f64_call

    subroutine lower_contained_f64_call(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        call lower_contained_f64_call_named(arena, node, context, node%name, &
                                            value, error_msg)
    end subroutine lower_contained_f64_call

    subroutine lower_contained_f64_call_named(arena, node, context, call_name, &
                                              value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: call_name
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)

        if (allocated(node%arg_indices)) then
            call prepare_reference_args(arena, node%arg_indices, context, &
                                        VALUE_F64, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call prepare_reference_args(arena, NO_ACTUAL_ARGS, context, &
                                        VALUE_F64, call_name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        if (.not. emit_liric_f64_call(context%session, &
                call_emit_name(arena, call_name, context), args, value, &
                                      error_msg)) return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_contained_f64_call_named

    recursive logical function overloaded_operator_slot(arena, node_index, &
                                                        context, slot)
        ! When node_index is a binary op whose operator token is registered as a
        ! user-defined operator overload for the operand kinds, return .true. and
        ! the matching specific slot. Array operands fall through to the array
        ! path (the overload would need an elemental specific, out of scope).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: slot
        character(len=:), allocatable :: bin_op, bin_err
        integer :: bin_left, bin_right, bin_line, bin_col
        integer :: left_kind, right_kind

        slot = 0
        overloaded_operator_slot = .false.
        if (context%operator_count == 0) return
        if (.not. is_binary_op(arena, node_index)) return
        call defined_operation_operands(arena, node_index, bin_op, bin_left, &
                                        bin_right, bin_line, bin_col, bin_err)
        if (len_trim(bin_err) > 0) return
        if (.not. allocated(bin_op)) return
        if (bin_left == 0) then
            right_kind = operand_overload_kind(arena, bin_right, context)
            slot = find_unary_operator(context, bin_op, right_kind)
        else
            left_kind = operand_overload_kind(arena, bin_left, context)
            right_kind = operand_overload_kind(arena, bin_right, context)
            slot = find_operator(context, bin_op, left_kind, right_kind, .false., &
                operand_derived_type(arena, bin_left, context), &
                operand_derived_type(arena, bin_right, context))
        end if
        overloaded_operator_slot = slot > 0
    end function overloaded_operator_slot

    subroutine defined_operation_operands(arena, node_index, op, left_index, &
                                          right_index, line, column, error_msg)
        ! Operands of a possibly defined operation. FortFront stores prefix
        ! minus as zero minus its operand, but for a defined operation it is
        ! the unary operator applied to the operand alone (F2023 10.1.6.1),
        ! so the synthetic zero is dropped and left_index is 0.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=:), allocatable, intent(out) :: op
        integer, intent(out) :: left_index, right_index, line, column
        character(len=:), allocatable, intent(out) :: error_msg

        call get_binary_op_info(arena, node_index, op, left_index, right_index, &
                                line, column, error_msg)
        if (len_trim(error_msg) > 0) return
        select type (node => arena%entries(node_index)%node)
        type is (binary_op_node)
            if (node%is_unary_minus) left_index = 0
        end select
    end subroutine defined_operation_operands

    recursive integer function operand_overload_kind(arena, node_index, &
                                                     context) result(kind)
        ! Value kind of an operator operand for overload dispatch; a derived
        ! operand reports VALUE_DERIVED so it pairs with a derived dummy.
        ! Structure constructors, derived function results and defined
        ! operations with a derived result are derived operands too.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: slot

        kind = VALUE_DERIVED
        if (actual_is_derived(arena, node_index, context)) return
        if (operand_derived_type(arena, node_index, context) > 0) return
        if (is_derived_result_call(arena, node_index, context)) return
        if (overloaded_operator_slot(arena, node_index, context, slot)) then
            if (operator_return_kind(context, slot) == VALUE_DERIVED) return
        end if
        kind = expression_value_kind(arena, node_index, context, VALUE_I32)
    end function operand_overload_kind

    recursive integer function operand_derived_type(arena, node_index, &
                                                    context) result(type_index)
        ! Derived type of an operand when it is evident from the operand
        ! itself: a derived variable or a structure constructor. 0 otherwise.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: id_name, id_err
        integer :: symbol_index

        type_index = 0
        if (.not. node_exists(arena, node_index)) return
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, id_err)
            if (len_trim(id_err) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) return
            if (context%symbols(symbol_index)%is_derived) type_index = &
                context%symbols(symbol_index)%derived_type_index
            return
        end if
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%name) .or. node%base_expr_index /= 0) return
            if (find_symbol_compat(context, node%name) > 0) return
            if (contained_function_kind(context, node%name) /= 0) return
            type_index = find_derived_type(context, node%name)
        end select
    end function operand_derived_type

    subroutine lower_overloaded_operator(arena, node_index, slot, context, &
                                         value, error_msg)
        ! Lower a user-defined operator as a call to its specific. A unary
        ! operator has a zero left index in the AST and passes only its right
        ! operand; binary operands pass by reference like any 2-arg call.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index, slot
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: bin_op, specific
        integer :: bin_left, bin_right, bin_line, bin_col, ret_kind
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: unary_indices(1), binary_indices(2)

        call defined_operation_operands(arena, node_index, bin_op, bin_left, &
                                        bin_right, bin_line, bin_col, error_msg)
        if (len_trim(error_msg) > 0) return
        specific = operator_specific_name(context, slot)
        ret_kind = operator_return_kind(context, slot)
        if (bin_left == 0) then
            unary_indices(1) = bin_right
            call prepare_reference_args(arena, unary_indices, context, VALUE_I32, &
                                        specific, args, copyback_indices, &
                                        error_msg)
        else
            binary_indices(1) = bin_left
            binary_indices(2) = bin_right
            call prepare_reference_args(arena, binary_indices, context, &
                                        VALUE_I32, specific, args, &
                                        copyback_indices, error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        if (ret_kind == VALUE_F64) then
            if (.not. emit_liric_f64_call(context%session, &
                    call_emit_name(arena, specific, context), args, value, error_msg)) return
        else if (ret_kind == VALUE_F32) then
            if (.not. emit_liric_f32_call(context%session, &
                    call_emit_name(arena, specific, context), args, value, error_msg)) return
        else
            if (.not. emit_i32_call(context%session, &
                    call_emit_name(arena, specific, context), args, value, error_msg)) return
        end if
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_overloaded_operator

    recursive logical function operand_has_value_kind(arena, node_index, context, want_kind) &
            result(matches)
        ! True when node_index is a scalar identifier, an array-element
        ! access or a function call whose declared value kind is want_kind. Used to route a
        ! comparison or arithmetic operand of a non-default integer kind
        ! (integer(1)/(2)/(8)) through its matching width path even when the
        ! operand is a subscripted array reference rather than a bare name.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: want_kind
        character(len=:), allocatable :: id_name, err
        integer :: sym, external_index
        logical :: left_match, right_match

        matches = .false.
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, err)
            if (len_trim(err) > 0) return
            sym = resolve_symbol_at_node(context, node_index, id_name)
            matches = sym > 0 .and. &
                context%symbols(sym)%value_kind == want_kind
            return
        end if
        if (.not. node_exists(arena, node_index)) return
        if (is_literal(arena, node_index)) then
            ! A kind-suffixed integer literal such as 3_8 or 3_ik.
            associate (lit => arena%entries(node_index)%node)
                if (.not. lit%resolved_type_found) return
                if (lit%resolved_type_kind /= TINT) return
                select case (lit%resolved_kind_value)
                case (1)
                    matches = want_kind == VALUE_I8
                case (2)
                    matches = want_kind == VALUE_I16
                case (8)
                    matches = want_kind == VALUE_I64
                end select
            end associate
            return
        end if
        if (is_binary_op(arena, node_index)) then
            block
                integer :: left_index, right_index, line, column
                character(len=:), allocatable :: op, op_error
                call get_binary_op_info(arena, node_index, op, left_index, &
                    right_index, line, column, op_error)
                if (len_trim(op_error) > 0) return
                left_match = operand_has_value_kind(arena, left_index, context, &
                    want_kind)
                right_match = operand_has_value_kind(arena, right_index, context, &
                    want_kind)
                matches = left_match .or. right_match
            end block
            return
        end if
        select type (node => arena%entries(node_index)%node)
        type is (component_access_node)
            matches = &
                derived_component_access_kind(arena, node, context) == want_kind
        type is (call_or_subscript_node)
            if (node%base_expr_index > 0) return
            if (.not. allocated(node%name)) return
            if (is_contained_function_reference(node, context)) then
                matches = contained_function_kind(context, node%name) == want_kind
                if (.not. matches .and. (want_kind == VALUE_I8 .or. &
                                         want_kind == VALUE_I16)) &
                    matches = narrow_function_result_kind(context, node%name) &
                              == want_kind
                return
            end if
            if (want_kind == VALUE_I64 .and. &
                is_i64_intrinsic_call(arena, node_index, context)) then
                matches = .true.
                return
            end if
            if (is_c_sizeof_call(node, context)) then
                matches = want_kind == VALUE_I64
                return
            end if
            if (.not. (node%is_array_access .or. &
                       is_declared_array_element_ref(node, context))) then
                external_index = external_procedure_index(context, node%name)
                if (external_index <= 0) return
                matches = context%external_procedures(external_index)% &
                    return_value_kind == want_kind
                return
            end if
            matches = &
                array_access_value_kind(node, context) == want_kind
        end select
    end function operand_has_value_kind

    integer function narrow_function_result_kind(context, name) result(value_kind)
        ! An integer(1)/(2) function result is computed as i32, so
        ! contained_function_kind reports VALUE_I32. The declared kind
        ! still sets the width of the value.
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        type(function_def_node), pointer :: fn_node
        character(len=:), allocatable :: kind_error
        integer :: node_index, derived_index, i

        value_kind = 0
        node_index = visible_nested_procedure_node(context, name)
        if (node_index <= 0) node_index = visible_same_unit_procedure_node(context, name)
        if (node_index <= 0) then
            do i = 1, context%function_count
                if (same_name(context%function_names(i), name)) then
                    node_index = context%function_node_indices(i)
                    exit
                end if
            end do
        end if
        if (node_index <= 0) return
        fn_node => get_node_as_function_def(context%arena, node_index)
        if (.not. associated(fn_node)) return
        call function_value_kind(fn_node, context, value_kind, derived_index, &
                                 kind_error, node_index, keep_narrow_integer=.true.)
        if (len_trim(kind_error) > 0) value_kind = 0
    end function narrow_function_result_kind

    logical function is_i64_binary_op(arena, node_index, context)
        ! Returns true when node_index is a binary op with at least one i64 operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: bin_op, err

        is_i64_binary_op = .false.
        if (.not. is_binary_op(arena, node_index)) return
        call get_binary_op_info(arena, node_index, bin_op, bin_left, bin_right, &
                                bin_line, bin_col, err)
        if (len_trim(err) > 0) return
        is_i64_binary_op = &
            operand_has_value_kind(arena, bin_left, context, VALUE_I64) .or. &
            operand_has_value_kind(arena, bin_right, context, VALUE_I64)
    end function is_i64_binary_op

    logical function is_i64_intrinsic_call(arena, node_index, context)
        ! An integer intrinsic with an integer(8) result, such as iand(k, k)
        ! or max(k, 1), so print lowering selects the i64 expression path.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context

        is_i64_intrinsic_call = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (is_integer_huge_call(arena, node, context)) then
                is_i64_intrinsic_call = integer_operand_kind(arena, &
                    node%arg_indices(1), context) == VALUE_I64
                return
            end if
            if (.not. is_i64_capable_intrinsic(node, context)) return
            is_i64_intrinsic_call = &
                integer_operand_kind(arena, node_index, context) == VALUE_I64
        end select
    end function is_i64_intrinsic_call

    logical function is_c_sizeof_call(node, context)
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context

        is_c_sizeof_call = .false.
        if (.not. allocated(node%name)) return
        if (.not. same_name(node%name, 'c_sizeof')) return
        if (is_contained_function_reference(node, context)) return
        is_c_sizeof_call = external_procedure_index(context, node%name) <= 0
    end function is_c_sizeof_call

    logical function is_integer_huge_call(arena, node, context) result(is_huge)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context

        is_huge = .false.
        if (node%base_expr_index > 0 .or. .not. allocated(node%name)) return
        if (.not. same_name(node%name, 'huge')) return
        if (is_contained_function_reference(node, context)) return
        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) /= 1) return
        is_huge = integer_operand_kind(arena, node%arg_indices(1), context) > 0
    end function is_integer_huge_call

    logical function is_unary_minus_op(arena, node_index) result(is_minus)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        is_minus = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (binary_op_node)
            is_minus = node%is_unary_minus
        end select
    end function is_unary_minus_op

    ! Integer intrinsics whose integer(8) result lower_int_intrinsic_call
    ! computes at 64 bits.
    logical function is_i64_capable_intrinsic(node, context) result(capable)
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context

        capable = .false.
        if (node%base_expr_index > 0 .or. .not. allocated(node%name)) return
        if (is_contained_function_reference(node, context)) return
        if (external_procedure_index(context, node%name) > 0) return
        select case (i32_intrinsic_id(node%name))
        case (I32_INTRINSIC_ABS, I32_INTRINSIC_IABS, I32_INTRINSIC_MIN, &
                I32_INTRINSIC_MAX, I32_INTRINSIC_MOD, I32_INTRINSIC_MODULO, &
                I32_INTRINSIC_SIGN, I32_INTRINSIC_DIM, I32_INTRINSIC_IAND, &
                I32_INTRINSIC_IOR, I32_INTRINSIC_IEOR, I32_INTRINSIC_NOT, &
                I32_INTRINSIC_ISHFT, I32_INTRINSIC_ISHFTC, I32_INTRINSIC_IBITS, &
                I32_INTRINSIC_IBSET, I32_INTRINSIC_IBCLR, I32_INTRINSIC_BIT_SIZE, &
                I32_INTRINSIC_BIT_MODEL)
            capable = .true.
        end select
    end function is_i64_capable_intrinsic

    recursive subroutine lower_i64_expression(arena, node_index, context, &
                                               value, error_msg)
        ! Lower an expression expected to produce an integer(8)/i64 result.
        ! Literals are parsed as i32 then zero-extended; binary ops use
        ! emit_i64_binary. i32 identifiers are widened via emit_liric_i32_to_i64.
        use liric_session_bindings, only: LR_OP_ADD
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: literal_value
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        integer :: opcode
        integer :: symbol_index
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name
        integer :: uscore_pos
        integer :: ext_idx

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_I64, value, &
                                 error_msg)) return

        if (is_statement_function_call(arena, node_index, context)) then
            call lower_statement_function_call(arena, node_index, VALUE_I64, &
                                               context, value, error_msg)
            return
        end if

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, error_msg)
            if (len_trim(error_msg) > 0) return
            ! Strip Fortran kind suffix (e.g. 42_8, 100_int64) before parsing.
            uscore_pos = index(lit_value, '_')
            if (uscore_pos > 0) lit_value = lit_value(1:uscore_pos - 1)
            call parse_i32_literal(lit_value, literal_value, error_msg)
            if (len_trim(error_msg) > 0) return
            value = i64_immediate(context%session, literal_value)
            return
        end if

        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i64_expression(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i64_expression(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            if (trim(bin_op) == '**') then
                if (.not. emit_c_i64_call(context%session, '_ffc_ipow_i64', &
                                          [lhs, rhs], value, error_msg)) return
                return
            end if
            call integer_opcode(bin_op, opcode, error_msg)
            if (len_trim(error_msg) > 0) then
                call unsupported_feature_error('integer(8) operator', &
                                               bin_line, bin_col, &
                                               'direct LIRIC session supports '// &
                                               '+, -, *, / and ** for integer(8) '// &
                                               'expressions', error_msg)
                return
            end if
            if (.not. emit_i64_binary(context%session, opcode, lhs, rhs, value, &
                                      error_msg)) return
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'integer(8) identifier was not declared: '//trim(id_name)
                return
            end if
            ! Widen an i32 symbol to i64 (e.g. do-variable used in i64 context).
            if (context%symbols(symbol_index)%value_kind == VALUE_I32) then
                call lower_i32_expression(arena, node_index, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i64(context%session, lhs, value, &
                                                 error_msg)) return
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_I64) then
                error_msg = 'integer(8) expression used non-i64 identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_i64_load(context%session, &
                    context%symbols(symbol_index)%address, value, &
                    error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%name)) then
                error_msg = 'integer(8) call/subscript expression has no name'
                return
            end if
            if (node%base_expr_index <= 0 .and. &
                .not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context))) then
                call lower_i64_array_element(arena, node, context, value, error_msg)
                return
            end if
            if (node%base_expr_index <= 0 .and. allocated(node%name)) then
                if (.not. is_contained_function_reference(node, context) .and. &
                    same_name(node%name, 'size')) then
                    call lower_array_size_intrinsic_i64(arena, node, context, &
                                                        value, error_msg)
                    return
                end if
                if (is_c_sizeof_call(node, context)) then
                    call lower_c_sizeof_intrinsic(arena, node, context, value, &
                                                  error_msg)
                    return
                end if
                if (.not. is_contained_function_reference(node, context) .and. &
                    same_name(node%name, 'floor')) then
                    call lower_i64_from_f64_intrinsic(arena, node, 'floor', &
                                                      context, value, error_msg)
                    return
                end if
                if (is_integer_huge_call(arena, node, context)) then
                    block
                        integer(c_int64_t) :: constant_value
                        call eval_huge_constant(arena, node, context, &
                                                constant_value, error_msg)
                        if (len_trim(error_msg) > 0) return
                        value = i64_immediate(context%session, constant_value)
                    end block
                    return
                end if
                if (is_i64_capable_intrinsic(node, context)) then
                    call lower_int_intrinsic_call(arena, node, &
                        i32_intrinsic_id(node%name), VALUE_I64, context, value, &
                        error_msg)
                    return
                end if
                ext_idx = external_procedure_index(context, node%name)
                ! Fortran does not short-circuit .AND./.OR. expressions.  Do
                ! not index external_procedures(0) while probing a contained
                ! or module procedure that has no external ABI record.
                if (contained_function_kind(context, node%name) == VALUE_I64) then
                    call lower_i64_call(arena, node, context, value, error_msg)
                    return
                end if
                if (ext_idx > 0) then
                    if (context%external_procedures(ext_idx)%return_value_kind == &
                        VALUE_I64) then
                        call lower_i64_call(arena, node, context, value, error_msg)
                        return
                    end if
                end if
                if (same_name(node%name, 'transfer') .and. &
                    contained_function_kind(context, node%name) == 0) then
                    block
                        logical :: handled
                        call lower_transfer_intrinsic(arena, node, context, &
                            VALUE_I64, value, handled, error_msg)
                        if (handled) return
                        if (len_trim(error_msg) > 0) return
                    end block
                end if
                if ((same_name(node%name, 'maxval') .or. &
                     same_name(node%name, 'minval')) .and. ext_idx == 0 .and. &
                    .not. is_contained_function_reference(node, context) .and. &
                    allocated(node%arg_indices)) then
                    if (size(node%arg_indices) >= 1) then
                        block
                            ! A literal such as 4_8 makes the comparison
                            ! integer(8), so the reduction must deliver i64.
                            select case (expression_value_kind(arena, &
                                         node%arg_indices(1), context, 0))
                            case (VALUE_I64)
                                call lower_array_reduction_intrinsic(arena, &
                                    node, context, value, error_msg, &
                                    lowercase_text(node%name))
                                return
                            case (VALUE_I32)
                                call lower_i32_expression(arena, node_index, &
                                    context, lhs, error_msg)
                                if (len_trim(error_msg) > 0) return
                                if (.not. emit_liric_i32_to_i64(context%session, &
                                    lhs, value, error_msg)) return
                                return
                            end select
                        end block
                    end if
                end if
            end if
        type is (component_access_node)
            call lower_derived_component_load(arena, node, context, value, &
                                               error_msg)
            return
        end select

        call unsupported_expression_node(arena, node_index, 'integer(8)', &
                                         error_msg)
    end subroutine lower_i64_expression

    subroutine lower_i64_call(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: ext_idx

        ext_idx = external_procedure_index(context, node%name)
        if (ext_idx > 0) then
            if (context%external_procedures(ext_idx)%is_bind_c .or. &
                .not. context%external_procedures(ext_idx)%by_reference) then
                if (allocated(node%arg_indices)) then
                    call prepare_bind_c_args(arena, node%arg_indices, &
                        ext_idx, context, args, copyback_indices, error_msg)
                else
                    call prepare_bind_c_args(arena, NO_ACTUAL_ARGS, &
                        ext_idx, context, args, copyback_indices, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                if (.not. emit_c_i64_call(context%session, &
                        trim(context%external_procedures(ext_idx)%c_name), args, &
                        value, error_msg)) return
                call copy_back_reference_args(context, args, copyback_indices, &
                                              error_msg)
                return
            end if
        end if

        if (allocated(node%arg_indices)) then
            call prepare_reference_args(arena, node%arg_indices, context, &
                                        VALUE_I64, node%name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call prepare_reference_args(arena, NO_ACTUAL_ARGS, context, &
                                        VALUE_I64, node%name, args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        if (.not. emit_i64_call(context%session, &
                                call_emit_name(arena, node%name, context), &
                                args, value, error_msg)) return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_i64_call

    subroutine lower_i64_array_element(arena, node, context, value, error_msg)
        ! Read one element of an integer(8) array through an i64-width GEP.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: element_address
        integer :: symbol_index

        if (.not. allocated(node%name)) then
            error_msg = 'integer(8) array access requires an array name'
            return
        end if
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) then
            error_msg = 'integer(8) array identifier was not declared: '// &
                        trim(node%name)
            return
        end if
        if (context%symbols(symbol_index)%value_kind /= VALUE_I64) then
            error_msg = 'integer(8) expression used a non-i64 array element: '// &
                        trim(node%name)
            return
        end if
        call lower_i32_array_element_address(arena, node, context, &
                                             element_address, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_load(context%session, element_address, value, &
                                error_msg)) then
            error_msg = 'i64_arr_read_load: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine lower_i64_array_element

    logical function is_i8_binary_op(arena, node_index, context)
        ! Returns true when node_index is a binary op with at least one i8 operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: bin_op, err

        is_i8_binary_op = .false.
        if (.not. is_binary_op(arena, node_index)) return
        call get_binary_op_info(arena, node_index, bin_op, bin_left, bin_right, &
                                bin_line, bin_col, err)
        if (len_trim(err) > 0) return
        is_i8_binary_op = &
            operand_has_value_kind(arena, bin_left, context, VALUE_I8) .or. &
            operand_has_value_kind(arena, bin_right, context, VALUE_I8)
    end function is_i8_binary_op

    logical function is_i16_binary_op(arena, node_index, context)
        ! Returns true when node_index is a binary op with at least one i16 operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: bin_op, err

        is_i16_binary_op = .false.
        if (.not. is_binary_op(arena, node_index)) return
        call get_binary_op_info(arena, node_index, bin_op, bin_left, bin_right, &
                                bin_line, bin_col, err)
        if (len_trim(err) > 0) return
        is_i16_binary_op = &
            operand_has_value_kind(arena, bin_left, context, VALUE_I16) .or. &
            operand_has_value_kind(arena, bin_right, context, VALUE_I16)
    end function is_i16_binary_op

    recursive subroutine lower_i8_expression(arena, node_index, context, &
                                              value, error_msg)
        ! Lower an expression expected to produce an integer(1)/i8 result.
        use liric_session_bindings, only: LR_OP_ADD
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: literal_value
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        integer :: opcode
        integer :: symbol_index
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name
        integer :: uscore_pos

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_I8, value, &
                                 error_msg)) return

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, error_msg)
            if (len_trim(error_msg) > 0) return
            uscore_pos = index(lit_value, '_')
            if (uscore_pos > 0) lit_value = lit_value(1:uscore_pos - 1)
            call parse_i32_literal(lit_value, literal_value, error_msg)
            if (len_trim(error_msg) > 0) return
            value = i8_immediate(context%session, literal_value)
            return
        end if

        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i8_expression(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i8_expression(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call integer_opcode(bin_op, opcode, error_msg)
            if (len_trim(error_msg) > 0) then
                call unsupported_feature_error('integer(1) operator', &
                                               bin_line, bin_col, &
                                               'direct LIRIC session supports '// &
                                               '+, -, *, and / for integer(1) '// &
                                               'expressions', error_msg)
                return
            end if
            if (.not. emit_i8_binary(context%session, opcode, lhs, rhs, value, &
                                     error_msg)) return
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'integer(1) identifier was not declared: '//trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_I8) then
                error_msg = 'integer(1) expression used non-i8 identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_i8_load(context%session, &
                    context%symbols(symbol_index)%address, value, &
                    error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index <= 0 .and. &
                .not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context))) then
                call lower_i8_array_element(arena, node, context, value, error_msg)
                return
            end if
            if (operand_has_value_kind(arena, node_index, context, VALUE_I8)) then
                call lower_i32_expression(arena, node_index, context, lhs, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i8(context%session, lhs, value, &
                                               error_msg)) return
                return
            end if
        type is (component_access_node)
            call lower_derived_component_load(arena, node, context, value, &
                                               error_msg)
            return
        end select

        call unsupported_expression_node(arena, node_index, 'integer(1)', &
                                         error_msg)
    end subroutine lower_i8_expression

    subroutine lower_i8_array_element(arena, node, context, value, error_msg)
        ! Read one element of an integer(1) array through an i8-width GEP.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: element_address
        integer :: symbol_index

        if (.not. allocated(node%name)) then
            error_msg = 'integer(1) array access requires an array name'
            return
        end if
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) then
            error_msg = 'integer(1) array identifier was not declared: '// &
                        trim(node%name)
            return
        end if
        if (context%symbols(symbol_index)%value_kind /= VALUE_I8) then
            error_msg = 'integer(1) expression used a non-i8 array element: '// &
                        trim(node%name)
            return
        end if
        call lower_i32_array_element_address(arena, node, context, &
                                             element_address, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i8_load(context%session, element_address, value, &
                               error_msg)) then
            error_msg = 'i8_arr_read_load: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine lower_i8_array_element

    recursive subroutine lower_i16_expression(arena, node_index, context, &
                                               value, error_msg)
        ! Lower an expression expected to produce an integer(2)/i16 result.
        use liric_session_bindings, only: LR_OP_ADD
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: literal_value
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        integer :: opcode
        integer :: symbol_index
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: lit_value, lit_type
        character(len=:), allocatable :: id_name
        integer :: uscore_pos

        if (.not. node_exists(arena, node_index)) then
            error_msg = 'expression index does not reference an AST node'
            return
        end if
        if (bound_cached_element(context, node_index, VALUE_I16, value, &
                                 error_msg)) return

        if (is_literal(arena, node_index)) then
            call get_literal_info(arena, node_index, lit_value, lit_type, error_msg)
            if (len_trim(error_msg) > 0) return
            uscore_pos = index(lit_value, '_')
            if (uscore_pos > 0) lit_value = lit_value(1:uscore_pos - 1)
            call parse_i32_literal(lit_value, literal_value, error_msg)
            if (len_trim(error_msg) > 0) return
            value = i16_immediate(context%session, literal_value)
            return
        end if

        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i16_expression(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i16_expression(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call integer_opcode(bin_op, opcode, error_msg)
            if (len_trim(error_msg) > 0) then
                call unsupported_feature_error('integer(2) operator', &
                                               bin_line, bin_col, &
                                               'direct LIRIC session supports '// &
                                               '+, -, *, and / for integer(2) '// &
                                               'expressions', error_msg)
                return
            end if
            if (.not. emit_i16_binary(context%session, opcode, lhs, rhs, value, &
                                      error_msg)) return
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index <= 0) then
                error_msg = 'integer(2) identifier was not declared: '//trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_I16) then
                error_msg = 'integer(2) expression used non-i16 identifier: '// &
                            trim(id_name)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_i16_load(context%session, &
                    context%symbols(symbol_index)%address, value, &
                    error_msg)) return
            else
                value = context%symbols(symbol_index)%value
                call set_empty(error_msg)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%base_expr_index <= 0 .and. &
                .not. is_contained_function_reference(node, context) .and. &
                (node%is_array_access .or. &
                 is_declared_array_element_ref(node, context))) then
                call lower_i16_array_element(arena, node, context, value, error_msg)
                return
            end if
            if (operand_has_value_kind(arena, node_index, context, VALUE_I16)) then
                call lower_i32_expression(arena, node_index, context, lhs, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i16(context%session, lhs, value, &
                                               error_msg)) return
                return
            end if
        type is (component_access_node)
            call lower_derived_component_load(arena, node, context, value, &
                                               error_msg)
            return
        end select

        call unsupported_expression_node(arena, node_index, 'integer(2)', &
                                         error_msg)
    end subroutine lower_i16_expression

    subroutine lower_i16_array_element(arena, node, context, value, error_msg)
        ! Read one element of an integer(2) array through an i16-width GEP.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: element_address
        integer :: symbol_index

        if (.not. allocated(node%name)) then
            error_msg = 'integer(2) array access requires an array name'
            return
        end if
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) then
            error_msg = 'integer(2) array identifier was not declared: '// &
                        trim(node%name)
            return
        end if
        if (context%symbols(symbol_index)%value_kind /= VALUE_I16) then
            error_msg = 'integer(2) expression used a non-i16 array element: '// &
                        trim(node%name)
            return
        end if
        call lower_i32_array_element_address(arena, node, context, &
                                             element_address, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i16_load(context%session, element_address, value, &
                                error_msg)) then
            error_msg = 'i16_arr_read_load: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine lower_i16_array_element


    subroutine lower_type_inquiry(arena, node, call_name, context, value, &
                                  error_msg)
        ! SAME_TYPE_AS and EXTENDS_TYPE_OF compare dynamic types (F2018
        ! 16.9.165, 16.9.76). Every dynamic type an argument can have is a
        ! registered extension of its declared type, so the test is a fixed
        ! set of identity comparisons.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        character(len=*), intent(in) :: call_name
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        type(lr_operand_desc_t) :: dyn(2), id_a, id_m, cmp, bit, both, pair, acc
        integer :: syms(2), i, ta, tm
        logical :: extends, poly(2)

        call set_empty(error_msg)
        extends = same_name(call_name, 'extends_type_of')
        if (.not. allocated(node%arg_indices)) then
            error_msg = trim(call_name)//' requires two arguments'
            return
        end if
        if (size(node%arg_indices) /= 2) then
            error_msg = trim(call_name)//' requires two arguments'
            return
        end if
        do i = 1, 2
            syms(i) = 0
            if (is_identifier(arena, node%arg_indices(i))) then
                call identifier_name(arena, node%arg_indices(i), name, &
                                     error_msg)
                if (len_trim(error_msg) > 0) return
                syms(i) = find_symbol_compat(context, name)
            end if
            if (syms(i) <= 0) then
                call unsupported_feature_error(trim(call_name), node%line, &
                    node%column, 'arguments must be derived-type variables', &
                    error_msg)
                return
            end if
            if (context%symbols(syms(i))%derived_type_index <= 0) then
                call unsupported_feature_error(trim(call_name), node%line, &
                    node%column, 'arguments must be derived-type variables', &
                    error_msg)
                return
            end if
            poly(i) = context%symbols(syms(i))%is_polymorphic .and. &
                      context%symbols(syms(i))%has_dynamic_type_address
            call class_actual_dynamic_type(context, syms(i), dyn(i), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        if (.not. extends) then
            if (.not. emit_liric_i64_icmp(context%session, LR_CMP_EQ, dyn(1), &
                    dyn(2), cmp, error_msg)) return
            if (.not. emit_liric_i1_to_i32(context%session, cmp, value, &
                                           error_msg)) return
            return
        end if
        value = i32_immediate(context%session, 0_c_int64_t)
        do ta = 1, context%derived_type_count
            if (.not. candidate_type(1, ta)) cycle
            do tm = 1, context%derived_type_count
                if (.not. candidate_type(2, tm)) cycle
                if (.not. derived_type_extends(context, ta, tm)) cycle
                call type_identity(context, ta, id_a, error_msg)
                if (len_trim(error_msg) > 0) return
                call type_identity(context, tm, id_m, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i64_icmp(context%session, LR_CMP_EQ, &
                        dyn(1), id_a, cmp, error_msg)) return
                if (.not. emit_liric_i1_to_i32(context%session, cmp, both, &
                                               error_msg)) return
                if (.not. emit_liric_i64_icmp(context%session, LR_CMP_EQ, &
                        dyn(2), id_m, cmp, error_msg)) return
                if (.not. emit_liric_i1_to_i32(context%session, cmp, bit, &
                                               error_msg)) return
                if (.not. emit_i32_binary(context%session, LR_OP_AND, both, &
                        bit, pair, error_msg)) return
                if (.not. emit_i32_binary(context%session, LR_OP_OR, value, &
                        pair, acc, error_msg)) return
                value = acc
            end do
        end do

    contains

        logical function candidate_type(arg, t)
            integer, intent(in) :: arg, t
            integer :: declared

            declared = context%symbols(syms(arg))%derived_type_index
            if (poly(arg)) then
                candidate_type = derived_type_extends(context, t, declared)
            else
                candidate_type = t == declared
            end if
        end function candidate_type
    end subroutine lower_type_inquiry

    logical function is_lexical_compare_name(name)
        character(len=*), intent(in) :: name

        is_lexical_compare_name = same_name(name, 'lge') .or. &
            same_name(name, 'lgt') .or. same_name(name, 'lle') .or. &
            same_name(name, 'llt')
    end function is_lexical_compare_name

    subroutine lower_lexical_compare(arena, node, call_name, context, value, &
                                     error_msg)
        ! LGE, LGT, LLE and LLT compare in the ASCII collating sequence
        ! (F2018 16.9.112-115), which is the collating sequence of the
        ! default character kind here, so they are the relational operators.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        character(len=*), intent(in) :: call_name
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: a_data, a_len, b_data, b_len, cmp
        integer(c_int) :: pred

        if (.not. allocated(node%arg_indices)) then
            error_msg = trim(call_name)//' requires two character arguments'
            return
        end if
        if (size(node%arg_indices) /= 2) then
            error_msg = trim(call_name)//' requires two character arguments'
            return
        end if
        call char_expr_operands(arena, node%arg_indices(1), context, a_data, &
                                a_len, error_msg)
        if (len_trim(error_msg) > 0) return
        call char_expr_operands(arena, node%arg_indices(2), context, b_data, &
                                b_len, error_msg)
        if (len_trim(error_msg) > 0) return
        call char_compare(context, a_data, a_len, b_data, b_len, cmp, error_msg)
        if (len_trim(error_msg) > 0) return
        if (same_name(call_name, 'lge')) then
            pred = LR_CMP_SGE
        else if (same_name(call_name, 'lgt')) then
            pred = LR_CMP_SGT
        else if (same_name(call_name, 'lle')) then
            pred = LR_CMP_SLE
        else
            pred = LR_CMP_SLT
        end if
        if (.not. emit_liric_i32_icmp(context%session, pred, cmp, &
                i32_immediate(context%session, 0_c_int64_t), value, &
                error_msg)) return
    end subroutine lower_lexical_compare

end submodule expr_lowering
