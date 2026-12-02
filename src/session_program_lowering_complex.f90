submodule (session_program_lowering_impl) session_program_lowering_complex
    implicit none
contains
    ! Complex assignment and load helpers.
    ! Storage: re in symbol%address (f32 or f64 alloca), im in element_address.
    ! symbol%value holds the last-loaded re SSA value (used as fallback).

    module subroutine lower_c4_assignment(arena, rhs_index, sym_idx, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: rhs_index, sym_idx
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_val, im_val

        call set_empty(error_msg)
        if (.not. node_exists(arena, rhs_index)) then
            error_msg = 'complex(4) assignment: rhs index does not exist'
            return
        end if

        call eval_c4_rhs(arena, rhs_index, context, re_val, im_val, error_msg)
        if (len_trim(error_msg) > 0) return

        if (.not. emit_liric_f32_store(context%session, re_val, &
                context%symbols(sym_idx)%address, error_msg)) return
        if (.not. emit_liric_f32_store(context%session, im_val, &
                context%symbols(sym_idx)%element_address, error_msg)) return
        context%symbols(sym_idx)%value = re_val
        call set_empty(error_msg)
    end subroutine lower_c4_assignment

    module subroutine lower_c8_assignment(arena, rhs_index, sym_idx, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: rhs_index, sym_idx
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_val, im_val

        call set_empty(error_msg)
        if (.not. node_exists(arena, rhs_index)) then
            error_msg = 'complex(8) assignment: rhs index does not exist'
            return
        end if

        call eval_c8_rhs(arena, rhs_index, context, re_val, im_val, error_msg)
        if (len_trim(error_msg) > 0) return

        if (.not. emit_liric_f64_store(context%session, re_val, &
                context%symbols(sym_idx)%address, error_msg)) return
        if (.not. emit_liric_f64_store(context%session, im_val, &
                context%symbols(sym_idx)%element_address, error_msg)) return
        context%symbols(sym_idx)%value = re_val
        call set_empty(error_msg)
    end subroutine lower_c8_assignment

    ! True when node_index evaluates to a genuinely complex value:
    ! a cmplx() call, a (re,im) literal, an identifier already declared with
    ! that complex kind, or a plus/minus/multiply/divide combination where either
    ! side is. Any
    ! other expression (real identifier, real/int literal, real function call,
    ! ** etc.) is real and must be promoted with a zero imaginary part instead
    ! of being decomposed as complex.
    recursive module function is_complex_valued(arena, node_index, context) &
        result(is_c)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        logical :: is_c
        character(len=:), allocatable :: op, name, err
        integer :: li, ri, ln, cl, sym

        is_c = .false.
        if (cmplx_call_args(arena, node_index, li, ri)) then
            is_c = .true.
            return
        end if
        if (conjg_call_arg(arena, node_index, li)) then
            is_c = is_complex_valued(arena, li, context)
            return
        end if
        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, op, li, ri, ln, cl, err)
            if (len_trim(err) > 0) return
            is_c = is_complex_valued(arena, li, context) .or. &
                   is_complex_valued(arena, ri, context)
            return
        end if
        select type (node => arena%entries(node_index)%node)
        type is (complex_literal_node)
            is_c = .true.
        type is (call_or_subscript_node)
            if (complex_math_op(arena, node, context) > 0) then
                is_c = .true.
                return
            end if
            ! A complex array element reference (a(i)): recognized by the
            ! declared array symbol's element kind, same as the identifier case.
            if (.not. allocated(node%name)) return
            sym = find_symbol_compat(context, node%name)
            if (sym <= 0) return
            if (.not. context%symbols(sym)%is_array .and. &
                .not. context%symbols(sym)%is_allocatable) return
            ! A complex expression may be consumed at either component width.
            ! Keep the source complex here and let eval_c4_rhs/eval_c8_rhs
            ! perform the explicit narrowing or widening.  Requiring an exact
            ! kind made mixed-kind expressions such as
            ! `complex, parameter :: x = 123; x - (123, 0)` fall through to
            ! the real operand path.
            is_c = context%symbols(sym)%value_kind == VALUE_C4 .or. &
                   context%symbols(sym)%value_kind == VALUE_C8
        class default
            if (.not. is_identifier(arena, node_index)) return
            call get_identifier_name(arena, node_index, name, err)
            if (len_trim(err) > 0) return
            sym = find_symbol_compat(context, name)
            if (sym <= 0) return
            is_c = context%symbols(sym)%value_kind == VALUE_C4 .or. &
                   context%symbols(sym)%value_kind == VALUE_C8
        end select
    end function is_complex_valued

    ! VALUE_C4 or VALUE_C8 for a complex expression, 0 otherwise, following
    ! the kind rules of 10.1.9.3 and 16.9.  Declared symbols and literal
    ! components carry the lowering's own kinds; the frontend's resolved type
    ! decides only for references the lowering does not model.
    recursive module function complex_value_kind(arena, node_index, context) &
            result(vk)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: vk
        type(resolved_type_query_t) :: query
        character(len=:), allocatable :: op, name, err
        integer :: li, ri, ln, cl, sym

        vk = 0
        if (.not. node_exists(arena, node_index)) return
        if (.not. is_complex_valued(arena, node_index, context)) return
        vk = VALUE_C4
        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, op, li, ri, ln, cl, err)
            if (len_trim(err) > 0) return
            if (operand_is_c8(li) .or. operand_is_c8(ri)) vk = VALUE_C8
            return
        end if
        if (conjg_call_arg(arena, node_index, li)) then
            vk = complex_value_kind(arena, li, context)
            return
        end if
        if (cmplx_call_args(arena, node_index, li, ri)) then
            vk = cmplx_result_kind(arena, node_index, context)
            return
        end if
        name = ''
        select type (node => arena%entries(node_index)%node)
        type is (complex_literal_node)
            if (scalar_real_expr_kind(arena, node%real_index, context) == &
                VALUE_F64 .or. scalar_real_expr_kind(arena, node%imag_index, &
                                                     context) == VALUE_F64) &
                vk = VALUE_C8
            return
        type is (call_or_subscript_node)
            if (complex_math_op(arena, node, context) > 0) then
                vk = complex_value_kind(arena, node%arg_indices(1), context)
                return
            end if
            if (allocated(node%name)) name = node%name
        class default
            if (is_identifier(arena, node_index)) &
                call get_identifier_name(arena, node_index, name, err)
        end select
        if (len(name) > 0) then
            sym = find_symbol_compat(context, name)
            if (sym > 0) then
                if (context%symbols(sym)%value_kind == VALUE_C8) vk = VALUE_C8
                return
            end if
        end if
        query = query_resolved_type(arena, node_index)
        if (query%found .and. query%type_kind == TCOMPLEX .and. &
            query%kind_value == 8) vk = VALUE_C8
    contains
        recursive logical function operand_is_c8(operand)
            integer, intent(in) :: operand

            operand_is_c8 = complex_value_kind(arena, operand, context) == &
                            VALUE_C8
            if (.not. operand_is_c8) operand_is_c8 = &
                scalar_real_expr_kind(arena, operand, context) == VALUE_F64
        end function operand_is_c8
    end function complex_value_kind

    ! CMPLX without KIND is default complex even for real(8) arguments
    ! (16.9.55); DCMPLX is double complex.
    integer function cmplx_result_kind(arena, node_index, context) result(vk)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: kw_name, kind_name, err
        integer(c_int64_t) :: kind_number
        integer :: i, npos, kind_index

        vk = VALUE_C4
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (same_name(node%name, 'dcmplx')) then
                vk = VALUE_C8
                return
            end if
            kind_index = 0
            npos = 0
            do i = 1, size(node%arg_indices)
                if (keyword_arg_name(arena, node%arg_indices(i), kw_name)) then
                    if (kw_name /= 'kind') cycle
                    select type (kw => arena%entries(node%arg_indices(i))%node)
                    type is (assignment_node)
                        kind_index = kw%value_index
                    end select
                    cycle
                end if
                npos = npos + 1
                if (npos == 3) kind_index = node%arg_indices(i)
            end do
            if (kind_index <= 0) return
            if (is_identifier(arena, kind_index)) then
                call get_identifier_name(arena, kind_index, kind_name, err)
                if (complex_kind_is_c8(kind_name, context, kind_index)) &
                    vk = VALUE_C8
                return
            end if
            call parse_i32_constant(arena, kind_index, kind_number, 'kind', err)
            if (len_trim(err) == 0 .and. kind_number == 8_c_int64_t) vk = VALUE_C8
        end select
    end function cmplx_result_kind

    ! Runtime operation code of an elemental complex math intrinsic applied
    ! to one complex argument, or 0.  The codes match _ffc_cmath4/_ffc_cmath8.
    integer function complex_math_op(arena, node, context) result(op)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        character(len=*), parameter :: names(15) = [character(len=5) :: &
            'sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', &
            'tanh', 'asin', 'acos', 'atan', 'asinh', 'acosh', 'atanh']
        integer :: i

        op = 0
        if (.not. allocated(node%name)) return
        if (node%is_array_access) return
        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) /= 1) return
        if (find_symbol_compat(context, node%name) > 0) return
        if (is_contained_function_reference(node, context)) return
        if (external_procedure_index(context, node%name) > 0) return
        do i = 1, size(names)
            if (same_name(node%name, names(i))) then
                if (.not. is_complex_valued(arena, node%arg_indices(1), &
                                            context)) return
                ! An array argument makes the reference elemental.
                if (.not. is_scalar_operand(arena, node%arg_indices(1), &
                                            context)) return
                op = i
                return
            end if
        end do
    end function complex_math_op

    logical function is_scalar_operand(arena, node_index, context)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        type(resolved_type_query_t) :: query
        character(len=:), allocatable :: name, err
        integer :: sym

        is_scalar_operand = .false.
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, name, err)
            sym = find_symbol_compat(context, name)
            if (sym > 0) then
                if (context%symbols(sym)%is_array) return
            end if
        end if
        query = query_resolved_type(arena, node_index)
        if (query%found .and. query%rank > 0) return
        is_scalar_operand = .true.
    end function is_scalar_operand

    ! A scalar reference to a complex-valued intrinsic that eval_c4_rhs and
    ! eval_c8_rhs evaluate directly.
    module function is_scalar_complex_intrinsic(arena, node, node_index, &
                                                context) result(is_c)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        logical :: is_c
        integer :: arg, im_arg

        is_c = complex_math_op(arena, node, context) > 0
        if (is_c) return
        if (conjg_call_arg(arena, node_index, arg)) then
            is_c = is_complex_valued(arena, arg, context) .and. &
                   is_scalar_operand(arena, arg, context)
        else if (cmplx_call_args(arena, node_index, arg, im_arg)) then
            is_c = is_scalar_operand(arena, arg, context)
        end if
    end function is_scalar_complex_intrinsic

    ! The runtime returns one component per call so that the C99 complex
    ! functions gfortran also calls produce bit-identical results without a
    ! complex return ABI in LIRIC.
    subroutine lower_complex_math_c4(arena, node, context, re_val, im_val, &
                                     error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(4)

        call eval_c4_rhs(arena, node%arg_indices(1), context, args(3), args(4), &
                         error_msg)
        if (len_trim(error_msg) > 0) return
        args(1) = i32_immediate(context%session, &
                                int(complex_math_op(arena, node, context), c_int64_t))
        args(2) = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_f32_call(context%session, '_ffc_cmath4', args, &
                                      re_val, error_msg)) return
        args(2) = i32_immediate(context%session, 1_c_int64_t)
        if (.not. emit_liric_f32_call(context%session, '_ffc_cmath4', args, &
                                      im_val, error_msg)) return
    end subroutine lower_complex_math_c4

    subroutine lower_complex_math_c8(arena, node, context, re_val, im_val, &
                                     error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(4)

        call eval_c8_rhs(arena, node%arg_indices(1), context, args(3), args(4), &
                         error_msg)
        if (len_trim(error_msg) > 0) return
        args(1) = i32_immediate(context%session, &
                                int(complex_math_op(arena, node, context), c_int64_t))
        args(2) = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_f64_call(context%session, '_ffc_cmath8', args, &
                                      re_val, error_msg)) return
        args(2) = i32_immediate(context%session, 1_c_int64_t)
        if (.not. emit_liric_f64_call(context%session, '_ffc_cmath8', args, &
                                      im_val, error_msg)) return
    end subroutine lower_complex_math_c8

    ! Evaluate an operand of a complex(4) binary combination: route through
    ! eval_c4_rhs when it is genuinely complex, otherwise widen the real value
    ! with a zero imaginary part.
    recursive subroutine eval_c4_operand(arena, node_index, context, re_val, &
                                         im_val, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (is_complex_valued(arena, node_index, context)) then
            call eval_c4_rhs(arena, node_index, context, re_val, im_val, error_msg)
            return
        end if
        call lower_real_component_f32(arena, node_index, context, re_val, error_msg)
        if (len_trim(error_msg) > 0) return
        im_val = liric_f32_immediate(context%session, 0.0_c_float)
    end subroutine eval_c4_operand

    recursive subroutine eval_c8_operand(arena, node_index, context, re_val, &
                                         im_val, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (is_complex_valued(arena, node_index, context)) then
            call eval_c8_rhs(arena, node_index, context, re_val, im_val, error_msg)
            return
        end if
        call lower_real_component_f64(arena, node_index, context, re_val, error_msg)
        if (len_trim(error_msg) > 0) return
        im_val = liric_f64_immediate(context%session, 0.0_c_double)
    end subroutine eval_c8_operand

    ! Lower a scalar numeric expression to an f32 component value, promoting an
    ! integer (i32) subexpression and demoting an f64 one so cmplx()/complex
    ! literal/real-to-complex forms accept integer or wider-precision operands.
    ! Unknown kinds fall through to the plain f32 path, which either handles the
    ! node or emits the existing unsupported-form error (no new hard failure).
    subroutine lower_real_component_f32(arena, node_index, context, value, &
                                        error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: tmp
        integer :: comp_kind

        call set_empty(error_msg)
        comp_kind = expression_value_kind(arena, node_index, context, VALUE_F32)
        select case (comp_kind)
        case (VALUE_I32)
            call lower_i32_expression(arena, node_index, context, tmp, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_f32(context%session, tmp, value, &
                                            error_msg)) return
        case (VALUE_F64)
            call lower_f64_expression(arena, node_index, context, tmp, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_to_f32(context%session, tmp, value, &
                                            error_msg)) return
        case default
            call lower_f32_expression(arena, node_index, context, value, &
                                      error_msg)
        end select
    end subroutine lower_real_component_f32

    subroutine lower_real_component_f64(arena, node_index, context, value, &
                                        error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: tmp
        integer :: comp_kind

        call set_empty(error_msg)
        comp_kind = expression_value_kind(arena, node_index, context, VALUE_F64)
        select case (comp_kind)
        case (VALUE_I32)
            call lower_i32_expression(arena, node_index, context, tmp, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_f64(context%session, tmp, value, &
                                            error_msg)) return
        case (VALUE_F32)
            call lower_f32_expression(arena, node_index, context, tmp, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_to_f64(context%session, tmp, value, &
                                            error_msg)) return
        case default
            call lower_f64_expression(arena, node_index, context, value, &
                                      error_msg)
        end select
    end subroutine lower_real_component_f64

    ! Evaluate a complex(4) rhs into its real/imag SSA components. Handles the
    ! (re, im) literal, a complex(4) identifier load, cmplx(re, im), and binary
    ! plus/minus/multiply/divide where either operand may be real (promoted with
    ! complex(4). f32 components come from lower_f32_expression so real scalar
    ! literals widen correctly.
    recursive module subroutine eval_c4_rhs(arena, rhs_index, context, re_val, im_val, &
                                     error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: rhs_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lre, lim, rre, rim
        character(len=:), allocatable :: op, name
        integer :: li, ri, opc, ln, cl, sym, ci, ext_idx

        call set_empty(error_msg)
        if (cmplx_call_args(arena, rhs_index, li, ri)) then
            ! cmplx(z [, kind]) with a single complex argument is a kind
            ! conversion, which eval_c4_rhs performs on its operand.
            if (ri <= 0 .and. is_complex_valued(arena, li, context)) then
                call eval_c4_rhs(arena, li, context, re_val, im_val, error_msg)
                return
            end if
            call lower_real_component_f32(arena, li, context, re_val, error_msg)
            if (len_trim(error_msg) > 0) return
            if (ri > 0) then
                call lower_real_component_f32(arena, ri, context, im_val, &
                                              error_msg)
            else
                im_val = liric_f32_immediate(context%session, 0.0_c_float)
            end if
            return
        end if
        if (conjg_call_arg(arena, rhs_index, ci)) then
            call eval_c4_rhs(arena, ci, context, re_val, lim, error_msg)
            if (len_trim(error_msg) > 0) return
            lre = liric_f32_immediate(context%session, 0.0_c_float)
            if (.not. emit_liric_f32_binary(context%session, 19, lre, lim, &
                                            im_val, error_msg)) return
            return
        end if
        if (is_binary_op(arena, rhs_index)) then
            call complex_binary_op(arena, rhs_index, op, li, ri, opc, ln, cl, &
                                   'complex(4)', error_msg)
            if (len_trim(error_msg) > 0) return
            call eval_c4_operand(arena, li, context, lre, lim, error_msg)
            if (len_trim(error_msg) > 0) return
            call eval_c4_operand(arena, ri, context, rre, rim, error_msg)
            if (len_trim(error_msg) > 0) return
            call complex_combine_c4(context, op, opc, lre, lim, rre, rim, &
                                    re_val, im_val, error_msg)
            return
        end if
        select type (rhs => arena%entries(rhs_index)%node)
        type is (complex_literal_node)
            call lower_real_component_f32(arena, rhs%real_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_real_component_f32(arena, rhs%imag_index, context, im_val, &
                                          error_msg)
        type is (call_or_subscript_node)
            if (complex_math_op(arena, rhs, context) > 0) then
                call lower_complex_math_c4(arena, rhs, context, re_val, im_val, &
                                            error_msg)
                return
            end if
            sym = 0
            if (allocated(rhs%name)) sym = find_symbol_compat(context, rhs%name)
            ext_idx = 0
            if (allocated(rhs%name)) ext_idx = external_procedure_index(context, &
                                                                         rhs%name)
            if (ext_idx > 0) then
                if (context%external_procedures(ext_idx)%return_value_kind == &
                        VALUE_C4) then
                    call lower_external_complex_call(arena, rhs, ext_idx, context, &
                        .false., re_val, im_val, error_msg)
                    return
                else if (context%external_procedures(ext_idx)%return_value_kind == &
                        VALUE_C8) then
                    call lower_external_complex_call(arena, rhs, ext_idx, context, &
                        .true., lre, lim, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_f64_to_f32(context%session, lre, re_val, &
                                                    error_msg)) return
                    if (.not. emit_liric_f64_to_f32(context%session, lim, im_val, &
                                                    error_msg)) return
                    return
                end if
            end if
            if (sym > 0) then
                if ((context%symbols(sym)%is_array .or. &
                     context%symbols(sym)%is_allocatable) .and. &
                    context%symbols(sym)%value_kind == VALUE_C4) then
                    call load_complex_array_element(arena, rhs, context, &
                        VALUE_C4, re_val, im_val, error_msg)
                    return
                end if
            end if
            call lower_real_component_f32(arena, rhs_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            im_val = liric_f32_immediate(context%session, 0.0_c_float)
        class default
            sym = 0
            if (is_identifier(arena, rhs_index)) then
                call get_identifier_name(arena, rhs_index, name, error_msg)
                if (len_trim(error_msg) > 0) return
                sym = find_symbol_compat(context, name)
            end if
            if (sym > 0 .and. context%symbols(sym)%value_kind == VALUE_C4) then
                call load_complex_identifier(arena, rhs_index, context, VALUE_C4, &
                                             .true., re_val, im_val, error_msg)
                return
            end if
            ! complex(4) = complex(8): load the wider source and demote both
            ! components to f32.
            if (sym > 0 .and. context%symbols(sym)%value_kind == VALUE_C8) then
                call load_complex_identifier(arena, rhs_index, context, VALUE_C8, &
                                             .false., lre, lim, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f64_to_f32(context%session, lre, re_val, &
                                                error_msg)) return
                if (.not. emit_liric_f64_to_f32(context%session, lim, im_val, &
                                                error_msg)) return
                return
            end if
            call lower_real_component_f32(arena, rhs_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            im_val = liric_f32_immediate(context%session, 0.0_c_float)
        end select
    end subroutine eval_c4_rhs

    recursive module subroutine eval_c8_rhs(arena, rhs_index, context, re_val, im_val, &
                                     error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: rhs_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lre, lim, rre, rim
        character(len=:), allocatable :: op, name
        integer :: li, ri, opc, ln, cl, sym, ci, ext_idx

        call set_empty(error_msg)
        if (cmplx_call_args(arena, rhs_index, li, ri)) then
            ! cmplx(z [, kind]) / dcmplx(z) with a single complex argument is
            ! a kind conversion, which eval_c8_rhs performs on its operand.
            if (ri <= 0 .and. is_complex_valued(arena, li, context)) then
                call eval_c8_rhs(arena, li, context, re_val, im_val, error_msg)
                return
            end if
            call lower_real_component_f64(arena, li, context, re_val, error_msg)
            if (len_trim(error_msg) > 0) return
            if (ri > 0) then
                call lower_real_component_f64(arena, ri, context, im_val, &
                                              error_msg)
            else
                im_val = liric_f64_immediate(context%session, 0.0_c_double)
            end if
            return
        end if
        if (conjg_call_arg(arena, rhs_index, ci)) then
            call eval_c8_rhs(arena, ci, context, re_val, lim, error_msg)
            if (len_trim(error_msg) > 0) return
            lre = liric_f64_immediate(context%session, 0.0_c_double)
            if (.not. emit_liric_f64_binary(context%session, 19, lre, lim, &
                                            im_val, error_msg)) return
            return
        end if
        if (is_binary_op(arena, rhs_index)) then
            call complex_binary_op(arena, rhs_index, op, li, ri, opc, ln, cl, &
                                   'complex(8)', error_msg)
            if (len_trim(error_msg) > 0) return
            call eval_c8_operand(arena, li, context, lre, lim, error_msg)
            if (len_trim(error_msg) > 0) return
            call eval_c8_operand(arena, ri, context, rre, rim, error_msg)
            if (len_trim(error_msg) > 0) return
            call complex_combine_c8(context, op, opc, lre, lim, rre, rim, &
                                    re_val, im_val, error_msg)
            return
        end if
        select type (rhs => arena%entries(rhs_index)%node)
        type is (complex_literal_node)
            call lower_real_component_f64(arena, rhs%real_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_real_component_f64(arena, rhs%imag_index, context, im_val, &
                                          error_msg)
        type is (call_or_subscript_node)
            if (complex_math_op(arena, rhs, context) > 0) then
                call lower_complex_math_c8(arena, rhs, context, re_val, im_val, &
                                            error_msg)
                return
            end if
            sym = 0
            if (allocated(rhs%name)) sym = find_symbol_compat(context, rhs%name)
            ext_idx = 0
            if (allocated(rhs%name)) ext_idx = external_procedure_index(context, &
                                                                         rhs%name)
            if (ext_idx > 0) then
                if (context%external_procedures(ext_idx)%return_value_kind == &
                        VALUE_C8) then
                    call lower_external_complex_call(arena, rhs, ext_idx, context, &
                        .true., re_val, im_val, error_msg)
                    return
                else if (context%external_procedures(ext_idx)%return_value_kind == &
                        VALUE_C4) then
                    call lower_external_complex_call(arena, rhs, ext_idx, context, &
                        .false., lre, lim, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_f32_to_f64(context%session, lre, re_val, &
                                                    error_msg)) return
                    if (.not. emit_liric_f32_to_f64(context%session, lim, im_val, &
                                                    error_msg)) return
                    return
                end if
            end if
            if (sym > 0) then
                if ((context%symbols(sym)%is_array .or. &
                     context%symbols(sym)%is_allocatable) .and. &
                    context%symbols(sym)%value_kind == VALUE_C8) then
                    call load_complex_array_element(arena, rhs, context, &
                        VALUE_C8, re_val, im_val, error_msg)
                    return
                end if
            end if
            call lower_real_component_f64(arena, rhs_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            im_val = liric_f64_immediate(context%session, 0.0_c_double)
        class default
            sym = 0
            if (is_identifier(arena, rhs_index)) then
                call get_identifier_name(arena, rhs_index, name, error_msg)
                if (len_trim(error_msg) > 0) return
                sym = find_symbol_compat(context, name)
            end if
            if (sym > 0 .and. context%symbols(sym)%value_kind == VALUE_C8) then
                call load_complex_identifier(arena, rhs_index, context, VALUE_C8, &
                                             .false., re_val, im_val, error_msg)
                return
            end if
            ! complex(8) = complex(4): load the narrower source and promote both
            ! components to f64.
            if (sym > 0 .and. context%symbols(sym)%value_kind == VALUE_C4) then
                call load_complex_identifier(arena, rhs_index, context, VALUE_C4, &
                                             .true., lre, lim, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f32_to_f64(context%session, lre, re_val, &
                                                error_msg)) return
                if (.not. emit_liric_f32_to_f64(context%session, lim, im_val, &
                                                error_msg)) return
                return
            end if
            call lower_real_component_f64(arena, rhs_index, context, re_val, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            im_val = liric_f64_immediate(context%session, 0.0_c_double)
        end select
    end subroutine eval_c8_rhs

    ! Validate a complex binary node as plus/minus/multiply/divide and return
    ! the operands plus the float opcode. +/- combine componentwise; * and /
    ! formula (see complex_combine_c4/c8). ** and other operators stay rejected
    ! so unsupported forms remain xfail. kind_tag names the kind in the error.
    module subroutine complex_binary_op(arena, node_index, op, left, right, opc, &
                                 line, col, kind_tag, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=:), allocatable, intent(out) :: op
        integer, intent(out) :: left, right, opc, line, col
        character(len=*), intent(in) :: kind_tag
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: clean

        call get_binary_op_info(arena, node_index, op, left, right, line, col, &
                                error_msg)
        if (len_trim(error_msg) > 0) return
        clean = trim(adjustl(op))
        if (clean /= '+' .and. clean /= '-' .and. clean /= '*' .and. &
            clean /= '/') then
            error_msg = kind_tag//' assignment: unsupported operator '//trim(op)
            return
        end if
        call real_opcode(op, line, col, opc, error_msg)
    end subroutine complex_binary_op

    ! Combine two complex(4) operands by op into result components.
    ! +/- are componentwise; * and / use the Cartesian formulas:
    !   (a+bi)*(c+di) = (ac-bd) + (ad+bc)i
    !   (a+bi)/(c+di) = ((ac+bd) + (bc-ad)i) / (c*c+d*d)
    module subroutine complex_combine_c4(context, op, opc, ar, ai, br, bi, &
                                  re_val, im_val, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: op
        integer, intent(in) :: opc
        type(lr_operand_desc_t), intent(in) :: ar, ai, br, bi
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: p1, p2, p3, p4, denom, num_re, num_im
        character(len=:), allocatable :: clean

        clean = trim(adjustl(op))
        if (clean == '+' .or. clean == '-') then
            if (.not. emit_liric_f32_binary(context%session, opc, ar, br, &
                                            re_val, error_msg)) return
            if (.not. emit_liric_f32_binary(context%session, opc, ai, bi, &
                                            im_val, error_msg)) return
            return
        end if
        ! products shared by mul and div: ac, bd, ad, bc
        if (.not. emit_liric_f32_binary(context%session, 20, ar, br, p1, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 20, ai, bi, p2, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 20, ar, bi, p3, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 20, ai, br, p4, &
                                        error_msg)) return
        if (clean == '*') then
            if (.not. emit_liric_f32_binary(context%session, 19, p1, p2, &
                                            re_val, error_msg)) return
            if (.not. emit_liric_f32_binary(context%session, 18, p3, p4, &
                                            im_val, error_msg)) return
            return
        end if
        ! division: num_re = ac+bd, num_im = bc-ad, denom = c*c+d*d
        if (.not. emit_liric_f32_binary(context%session, 18, p1, p2, num_re, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 19, p4, p3, num_im, &
                                        error_msg)) return
        call complex_denom_c4(context, br, bi, denom, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_f32_binary(context%session, 21, num_re, denom, &
                                        re_val, error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 21, num_im, denom, &
                                        im_val, error_msg)) return
    end subroutine complex_combine_c4

    subroutine complex_denom_c4(context, cr, ci, denom, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: cr, ci
        type(lr_operand_desc_t), intent(out) :: denom
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: cc, dd

        if (.not. emit_liric_f32_binary(context%session, 20, cr, cr, cc, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 20, ci, ci, dd, &
                                        error_msg)) return
        if (.not. emit_liric_f32_binary(context%session, 18, cc, dd, denom, &
                                        error_msg)) return
    end subroutine complex_denom_c4

    module subroutine complex_combine_c8(context, op, opc, ar, ai, br, bi, &
                                  re_val, im_val, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: op
        integer, intent(in) :: opc
        type(lr_operand_desc_t), intent(in) :: ar, ai, br, bi
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: p1, p2, p3, p4, denom, num_re, num_im
        character(len=:), allocatable :: clean

        clean = trim(adjustl(op))
        if (clean == '+' .or. clean == '-') then
            if (.not. emit_liric_f64_binary(context%session, opc, ar, br, &
                                            re_val, error_msg)) return
            if (.not. emit_liric_f64_binary(context%session, opc, ai, bi, &
                                            im_val, error_msg)) return
            return
        end if
        if (.not. emit_liric_f64_binary(context%session, 20, ar, br, p1, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 20, ai, bi, p2, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 20, ar, bi, p3, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 20, ai, br, p4, &
                                        error_msg)) return
        if (clean == '*') then
            if (.not. emit_liric_f64_binary(context%session, 19, p1, p2, &
                                            re_val, error_msg)) return
            if (.not. emit_liric_f64_binary(context%session, 18, p3, p4, &
                                            im_val, error_msg)) return
            return
        end if
        if (.not. emit_liric_f64_binary(context%session, 18, p1, p2, num_re, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 19, p4, p3, num_im, &
                                        error_msg)) return
        call complex_denom_c8(context, br, bi, denom, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_f64_binary(context%session, 21, num_re, denom, &
                                        re_val, error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 21, num_im, denom, &
                                        im_val, error_msg)) return
    end subroutine complex_combine_c8

    subroutine complex_denom_c8(context, cr, ci, denom, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: cr, ci
        type(lr_operand_desc_t), intent(out) :: denom
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: cc, dd

        if (.not. emit_liric_f64_binary(context%session, 20, cr, cr, cc, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 20, ci, ci, dd, &
                                        error_msg)) return
        if (.not. emit_liric_f64_binary(context%session, 18, cc, dd, denom, &
                                        error_msg)) return
    end subroutine complex_denom_c8

    ! Load the re/im components of a complex identifier rhs of want_kind.
    ! is_f32 selects f32 vs f64 component loads.
    subroutine load_complex_identifier(arena, rhs_index, context, want_kind, &
                                       is_f32, re_val, im_val, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: rhs_index, want_kind
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: is_f32
        type(lr_operand_desc_t), intent(out) :: re_val, im_val
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: src_name, tag
        integer :: src_idx

        call set_empty(error_msg)
        tag = 'complex(4)'
        if (.not. is_f32) tag = 'complex(8)'
        if (.not. is_identifier(arena, rhs_index)) then
            error_msg = tag//' assignment: unsupported rhs form'
            return
        end if
        call get_identifier_name(arena, rhs_index, src_name, error_msg)
        if (len_trim(error_msg) > 0) return
        src_idx = find_symbol_compat(context, src_name)
        if (src_idx <= 0) then
            error_msg = tag//' rhs not declared: '//trim(src_name)
            return
        end if
        if (context%symbols(src_idx)%value_kind /= want_kind) then
            error_msg = tag//' rhs is not '//tag//': '//trim(src_name)
            return
        end if
        if (is_f32) then
            if (.not. emit_liric_f32_load(context%session, &
                    context%symbols(src_idx)%address, re_val, error_msg)) return
            if (.not. emit_liric_f32_load(context%session, &
                    context%symbols(src_idx)%element_address, im_val, error_msg)) &
                return
        else
            if (.not. emit_liric_f64_load(context%session, &
                    context%symbols(src_idx)%address, re_val, error_msg)) return
            if (.not. emit_liric_f64_load(context%session, &
                    context%symbols(src_idx)%element_address, im_val, error_msg)) &
                return
        end if
    end subroutine load_complex_identifier

    ! Recognize a cmplx()/dcmplx() intrinsic call. re_arg is the real-part
    ! argument index; im_arg is the imaginary-part argument index, or 0 when the
    ! call gives a single value argument (imaginary part is zero). The kind
    ! selector is accepted and ignored (the result kind follows the assignment
    ! target): a keyword kind= argument, which fortfront keeps as a keyword
    ! assignment node, or a third positional argument. Any other keyword argument
    ! makes the recognizer decline.
    function cmplx_call_args(arena, node_index, re_arg, im_arg) &
        result(is_call)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        integer, intent(out) :: re_arg, im_arg
        character(len=:), allocatable :: name, kw_name
        integer :: i, npos
        logical :: is_call

        is_call = .false.
        re_arg = 0
        im_arg = 0
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%is_array_access) return
            if (.not. allocated(node%name)) return
            name = lowercase_text(trim(node%name))
            if (name /= 'cmplx' .and. name /= 'dcmplx') return
            if (.not. allocated(node%arg_indices)) return
            npos = 0
            do i = 1, size(node%arg_indices)
                if (keyword_arg_name(arena, node%arg_indices(i), kw_name)) then
                    if (kw_name /= 'kind') return
                    cycle
                end if
                npos = npos + 1
                if (npos == 1) then
                    re_arg = node%arg_indices(i)
                else if (npos == 2) then
                    im_arg = node%arg_indices(i)
                else if (npos > 3) then
                    re_arg = 0
                    im_arg = 0
                    return
                end if
            end do
            if (npos < 1) return
            is_call = .true.
        end select
    end function cmplx_call_args

    ! True when arg_index is a keyword actual argument (name=value), which
    ! fortfront keeps as a keyword assignment node; kw_name is the lowercased
    ! keyword name.
    function keyword_arg_name(arena, arg_index, kw_name) result(is_kw)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        character(len=:), allocatable, intent(out) :: kw_name
        character(len=:), allocatable :: id_err
        logical :: is_kw

        is_kw = .false.
        call set_empty(kw_name)
        if (.not. node_exists(arena, arg_index)) return
        select type (node => arena%entries(arg_index)%node)
        type is (assignment_node)
            if (.not. node%is_keyword_argument) return
            if (.not. is_identifier(arena, node%target_index)) return
            call get_identifier_name(arena, node%target_index, kw_name, id_err)
            if (len_trim(id_err) > 0) then
                call set_empty(kw_name)
                return
            end if
            kw_name = lowercase_text(trim(kw_name))
            is_kw = .true.
        end select
    end function keyword_arg_name

    ! Recognize a conjg()/dconjg() intrinsic call with a single argument; arg
    ! is that argument's node index.
    function conjg_call_arg(arena, node_index, arg) result(is_call)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        integer, intent(out) :: arg
        character(len=:), allocatable :: name
        logical :: is_call

        is_call = .false.
        arg = 0
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (node%is_array_access) return
            if (.not. allocated(node%name)) return
            name = lowercase_text(trim(node%name))
            if (name /= 'conjg' .and. name /= 'dconjg') return
            if (.not. allocated(node%arg_indices)) return
            if (size(node%arg_indices) /= 1) return
            arg = node%arg_indices(1)
            is_call = .true.
        end select
    end function conjg_call_arg

    ! Return the component kind of real(z)/aimag(z), or SCALAR_REAL_NONE when
    ! the argument is not a supported complex scalar or array element. The
    ! result is independent of REAL's optional KIND selector: a selector may
    ! require a conversion after the complex component is extracted.
    module function complex_component_kind(arena, node, context) result(kind)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: name, arg_name, err
        integer :: sym
        integer :: kind

        kind = SCALAR_REAL_NONE
        if (.not. allocated(node%name)) return
        if (node%is_array_access) return
        name = lowercase_text(trim(node%name))
        if (name /= 'real' .and. name /= 'aimag') return
        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) < 1) return
        ! real(z, kind) carries a trailing kind selector; aimag takes only z.
        if (name == 'aimag' .and. size(node%arg_indices) /= 1) return
        if (name == 'real' .and. size(node%arg_indices) > 2) return
        if (is_identifier(arena, node%arg_indices(1))) then
            call get_identifier_name(arena, node%arg_indices(1), arg_name, err)
            if (len_trim(err) > 0) return
            sym = find_symbol_compat(context, arg_name)
            if (sym <= 0) return
            if (context%symbols(sym)%is_array) return
            if (context%symbols(sym)%value_kind == VALUE_C4 .or. &
                context%symbols(sym)%value_kind == VALUE_C8) then
                kind = context%symbols(sym)%value_kind
            end if
            return
        end if
        if (is_complex_array_element_arg(arena, node%arg_indices(1), &
                                        context, VALUE_C4)) then
            kind = VALUE_C4
        else if (is_complex_array_element_arg(arena, node%arg_indices(1), &
                                             context, VALUE_C8)) then
            kind = VALUE_C8
        else if (complex_value_kind(arena, node%arg_indices(1), context) > 0) then
            kind = complex_value_kind(arena, node%arg_indices(1), context)
        end if
    end function complex_component_kind

    ! True when node is real(z)/aimag(z) on a complex symbol of want_kind
    ! (VALUE_C4 or VALUE_C8). Used by the scalar-kind engine and retained as a
    ! narrow predicate for callers that only need a yes/no answer.
    module function is_complex_component_extract(arena, node, context, &
                                                  want_kind) result(matches)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: want_kind
        type(lowering_context_t), intent(in) :: context
        logical :: matches

        matches = complex_component_kind(arena, node, context) == want_kind
    end function is_complex_component_extract

    ! True when node_index is a complex(want_kind) array element access x(i).
    function is_complex_array_element_arg(arena, node_index, context, &
                                                  want_kind) result(matches)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: want_kind
        integer :: sym
        logical :: matches

        matches = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (arg => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (arg%base_expr_index > 0) return
            if (.not. allocated(arg%name)) return
            if (.not. allocated(arg%arg_indices)) return
            sym = find_symbol_compat(context, arg%name)
            if (sym <= 0) return
            if (.not. context%symbols(sym)%is_array .and. &
                .not. context%symbols(sym)%is_allocatable) return
            matches = context%symbols(sym)%value_kind == want_kind
        end select
    end function is_complex_array_element_arg

    ! Lower real(z)/aimag(z) by loading the matching component slot of the
    ! complex symbol. is_f32 selects f32 vs f64 component loads.
    subroutine lower_complex_component_extract(arena, node, context, &
                                               is_f32, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: is_f32
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: arg_name
        type(lr_operand_desc_t) :: slot, re_val, im_val
        integer :: sym
        logical :: want_imag

        call set_empty(error_msg)
        want_imag = lowercase_text(trim(node%name)) == 'aimag'
        if (.not. is_identifier(arena, node%arg_indices(1))) then
            if (is_complex_array_element_arg(arena, node%arg_indices(1), &
                    context, merge(VALUE_C4, VALUE_C8, is_f32))) then
                call lower_complex_array_element_extract(arena, &
                    node%arg_indices(1), context, is_f32, want_imag, value, &
                    error_msg)
                return
            end if
            if (is_f32) then
                call eval_c4_rhs(arena, node%arg_indices(1), context, re_val, &
                                 im_val, error_msg)
            else
                call eval_c8_rhs(arena, node%arg_indices(1), context, re_val, &
                                 im_val, error_msg)
            end if
            value = merge(im_val, re_val, want_imag)
            return
        end if
        call get_identifier_name(arena, node%arg_indices(1), arg_name, error_msg)
        if (len_trim(error_msg) > 0) return
        sym = find_symbol_compat(context, arg_name)
        if (want_imag) then
            slot = context%symbols(sym)%element_address
        else
            slot = context%symbols(sym)%address
        end if
        if (is_f32) then
            if (.not. emit_liric_f32_load(context%session, slot, value, &
                                          error_msg)) return
        else
            if (.not. emit_liric_f64_load(context%session, slot, value, &
                                          error_msg)) return
        end if
    end subroutine lower_complex_component_extract

    ! Extract a REAL/AIMAG complex component and convert it to the declared
    ! scalar result kind. REAL(z, KIND=k) selects the result kind, not the
    ! width of z's stored component, so this path must handle both widening and
    ! narrowing instead of routing solely by the source complex kind.
    module subroutine lower_complex_component_conversion(arena, node, context, &
                                                  want_kind, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: want_kind
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: raw
        integer :: source_kind

        source_kind = complex_component_kind(arena, node, context)
        if (source_kind == SCALAR_REAL_NONE) then
            error_msg = 'complex component conversion requires a complex value'
            return
        end if
        call lower_complex_component_extract(arena, node, context, &
                                             source_kind == VALUE_C4, raw, &
                                             error_msg)
        if (len_trim(error_msg) > 0) return

        if (source_kind == VALUE_C4 .and. want_kind == VALUE_F32) then
            value = raw
        else if (source_kind == VALUE_C4 .and. want_kind == VALUE_F64) then
            if (.not. emit_liric_f32_to_f64(context%session, raw, value, &
                                            error_msg)) return
        else if (source_kind == VALUE_C8 .and. want_kind == VALUE_F64) then
            value = raw
        else if (source_kind == VALUE_C8 .and. want_kind == VALUE_F32) then
            if (.not. emit_liric_f64_to_f32(context%session, raw, value, &
                                            error_msg)) return
        else
            error_msg = 'unsupported complex component result kind'
        end if
    end subroutine lower_complex_component_conversion

    ! Lower real(x(i))/aimag(x(i)) for a complex array element by loading the
    ! wanted component of the element's re/im GEP addresses.
    subroutine lower_complex_array_element_extract(arena, elem_index, context, &
                                                   is_f32, want_imag, value, &
                                                   error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: elem_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: is_f32, want_imag
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_addr, im_addr, slot
        integer :: vk

        call set_empty(error_msg)
        vk = merge(VALUE_C4, VALUE_C8, is_f32)
        select type (elem => arena%entries(elem_index)%node)
        type is (call_or_subscript_node)
            call complex_array_element_addresses(arena, elem, context, vk, &
                    re_addr, im_addr, error_msg, 'complex array component')
        class default
            error_msg = 'complex component extract requires an array element'
        end select
        if (len_trim(error_msg) > 0) return
        if (want_imag) then
            slot = im_addr
        else
            slot = re_addr
        end if
        if (is_f32) then
            if (.not. emit_liric_f32_load(context%session, slot, value, &
                                          error_msg)) return
        else
            if (.not. emit_liric_f64_load(context%session, slot, value, &
                                          error_msg)) return
        end if
    end subroutine lower_complex_array_element_extract

    ! Resolve a complex(4)/complex(8) scalar or fixed-size array-element %re/%im
    ! component access to the single f32/f64 slot address it names. matched is
    ! .false. with an empty error_msg when the node is not a complex re/im
    ! component, so the caller falls through to the derived-type component path.
    subroutine resolve_complex_component_slot(arena, comp_node, context, &
                                              is_f32, addr, matched, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: comp_node
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: is_f32
        type(lr_operand_desc_t), intent(out) :: addr
        logical, intent(out) :: matched
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: cname, base_name
        logical :: want_imag
        integer :: sym, vk, base_index
        type(lr_operand_desc_t) :: re_addr, im_addr

        matched = .false.
        is_f32 = .true.
        call set_empty(error_msg)
        if (.not. allocated(comp_node%component_name)) return
        cname = lowercase_text(trim(comp_node%component_name))
        if (cname /= 're' .and. cname /= 'im') return
        want_imag = cname == 'im'
        base_index = comp_node%base_expr_index
        if (base_index <= 0) return
        if (.not. node_exists(arena, base_index)) return

        if (is_identifier(arena, base_index)) then
            call get_identifier_name(arena, base_index, base_name, error_msg)
            if (len_trim(error_msg) > 0) then
                call set_empty(error_msg)
                return
            end if
            sym = find_symbol_compat(context, base_name)
            if (sym <= 0) return
            vk = context%symbols(sym)%value_kind
            if (vk /= VALUE_C4 .and. vk /= VALUE_C8) return
            if (context%symbols(sym)%is_array) return
            is_f32 = vk == VALUE_C4
            ! Scalar complex slots: real part at address, imaginary at
            ! element_address (mirrors lower_complex_component_extract).
            if (want_imag) then
                addr = context%symbols(sym)%element_address
            else
                addr = context%symbols(sym)%address
            end if
            matched = .true.
            return
        end if

        select type (base => arena%entries(base_index)%node)
        type is (call_or_subscript_node)
            if (base%base_expr_index > 0) return
            if (.not. allocated(base%name)) return
            sym = find_symbol_compat(context, base%name)
            if (sym <= 0) return
            vk = context%symbols(sym)%value_kind
            if (vk /= VALUE_C4 .and. vk /= VALUE_C8) return
            if (.not. context%symbols(sym)%is_array) return
            if (.not. allocated(base%arg_indices)) return
            is_f32 = vk == VALUE_C4
            call complex_array_element_addresses(arena, base, context, vk, &
                    re_addr, im_addr, error_msg, 'complex array component')
            if (len_trim(error_msg) > 0) return
            if (want_imag) then
                addr = im_addr
            else
                addr = re_addr
            end if
            matched = .true.
        end select
    end subroutine resolve_complex_component_slot

    ! Load a complex(4)/complex(8) %re/%im component into want_f32-typed value.
    ! matched=.false. means the caller must fall through to the derived path.
    module subroutine lower_complex_component_access_load(arena, comp_node, context, &
                                                   want_f32, value, matched, &
                                                   error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: comp_node
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: want_f32
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: matched
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, raw
        logical :: is_f32

        call resolve_complex_component_slot(arena, comp_node, context, is_f32, &
                                            addr, matched, error_msg)
        if (.not. matched .or. len_trim(error_msg) > 0) return
        if (is_f32) then
            if (.not. emit_liric_f32_load(context%session, addr, raw, &
                                          error_msg)) return
        else
            if (.not. emit_liric_f64_load(context%session, addr, raw, &
                                          error_msg)) return
        end if
        if (want_f32 .eqv. is_f32) then
            value = raw
        else if (want_f32) then
            if (.not. emit_liric_f64_to_f32(context%session, raw, value, &
                                            error_msg)) return
        else
            if (.not. emit_liric_f32_to_f64(context%session, raw, value, &
                                            error_msg)) return
        end if
    end subroutine lower_complex_component_access_load

    ! Store an assignment RHS into a complex(4)/complex(8) %re/%im component,
    ! leaving the other component untouched. handled=.false. with an empty
    ! error_msg means the target is not a complex re/im component.
    module subroutine try_lower_complex_component_write(arena, node, target, context, &
                                                 handled, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, rhs
        logical :: is_f32

        call resolve_complex_component_slot(arena, target, context, is_f32, &
                                            addr, handled, error_msg)
        if (.not. handled .or. len_trim(error_msg) > 0) return
        if (is_f32) then
            call lower_real_component_f32(arena, node%value_index, context, rhs, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_store(context%session, rhs, addr, &
                                           error_msg)) return
        else
            call lower_real_component_f64(arena, node%value_index, context, rhs, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f64_store(context%session, rhs, addr, &
                                           error_msg)) return
        end if
    end subroutine try_lower_complex_component_write

    module subroutine lower_print_complex4(sym_idx, context, error_msg)
        integer, intent(in) :: sym_idx
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_val, im_val

        if (.not. emit_liric_f32_load(context%session, &
                context%symbols(sym_idx)%address, re_val, error_msg)) return
        if (.not. emit_liric_f32_load(context%session, &
                context%symbols(sym_idx)%element_address, im_val, error_msg)) return
        if (.not. emit_complex4_print_call(context%session, re_val, im_val, &
                                           error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_print_complex4

    module function is_contained_complex_function(context, name) result(is_c)
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        integer :: kind
        logical :: is_c

        kind = contained_function_kind(context, name)
        is_c = kind == VALUE_C4 .or. kind == VALUE_C8
    end function is_contained_complex_function

    module subroutine lower_print_complex_result_call(arena, node_index, context, &
                                               error_msg)
        ! print *, cfunc(): emit the sret call into a scratch complex buffer,
        ! then load and print re/im. The callee writes re@+0, im@+4 (c4)/+8 (c8).
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: buf, re_addr, im_addr, re_val, im_val
        type(lr_operand_desc_t), allocatable :: user_args(:), all_args(:)
        integer, allocatable :: copyback_indices(:)
        character(len=:), allocatable :: func_name
        integer :: kind, i
        integer(c_int64_t) :: nbytes, im_offset

        call set_empty(error_msg)
        select type (call_node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            func_name = trim(call_node%name)
            kind = contained_function_kind(context, func_name)
            if (kind == VALUE_C8) then
                nbytes = 16_c_int64_t
                im_offset = 8_c_int64_t
            else
                nbytes = 8_c_int64_t
                im_offset = 4_c_int64_t
            end if
            if (.not. emit_alloca_bytes(context%session, &
                    i64_immediate(context%session, nbytes), buf, error_msg)) return
            if (allocated(call_node%arg_indices)) then
                call prepare_reference_args(arena, call_node%arg_indices, context, &
                                            VALUE_I32, func_name, user_args, &
                                            copyback_indices, error_msg)
                if (len_trim(error_msg) > 0) return
            else
                allocate (user_args(0)); allocate (copyback_indices(0))
            end if
            allocate (all_args(size(user_args) + 1))
            all_args(1) = buf
            do i = 1, size(user_args)
                all_args(i + 1) = user_args(i)
            end do
            if (.not. emit_void_call(context%session, func_name, all_args, &
                                     error_msg)) return
            call copy_back_reference_args(context, user_args, copyback_indices, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ptr_offset(context%session, buf, 0_c_int64_t, &
                                      re_addr, error_msg)) return
            if (.not. emit_ptr_offset(context%session, buf, im_offset, &
                                      im_addr, error_msg)) return
            if (kind == VALUE_C8) then
                if (.not. emit_liric_f64_load(context%session, re_addr, re_val, &
                                              error_msg)) return
                if (.not. emit_liric_f64_load(context%session, im_addr, im_val, &
                                              error_msg)) return
                if (.not. emit_complex8_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
            else
                if (.not. emit_liric_f32_load(context%session, re_addr, re_val, &
                                              error_msg)) return
                if (.not. emit_liric_f32_load(context%session, im_addr, im_val, &
                                              error_msg)) return
                if (.not. emit_complex4_print_call(context%session, re_val, &
                                                   im_val, error_msg)) return
            end if
        class default
            error_msg = 'expected function call for complex result print'
        end select
    end subroutine lower_print_complex_result_call

    module subroutine lower_print_array_result_call(arena, node_index, context, error_msg)
        ! print *, vec_fn(): allocate a scratch array buffer, run the sret call
        ! into it, then print each element in storage order with list-directed
        ! spacing (array function results in a print list).
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: buf, value
        type(lr_operand_desc_t), allocatable :: user_args(:), all_args(:)
        integer, allocatable :: copyback_indices(:)
        character(len=:), allocatable :: func_name
        integer :: element_kind, array_size, sym, i
        integer(c_int64_t) :: k

        call set_empty(error_msg)
        select type (call_node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            func_name = trim(call_node%name)
            call contained_array_result_info(arena, context, func_name, &
                                             element_kind, array_size, error_msg)
            if (len_trim(error_msg) > 0) return
            if (array_size <= 0) then
                error_msg = 'array result print requires a positive size'
                return
            end if

            select case (element_kind)
            case (VALUE_F32)
                if (.not. emit_f32_array_alloca(context%session, array_size, &
                                                buf, error_msg)) return
            case (VALUE_F64)
                if (.not. emit_f64_array_alloca(context%session, array_size, &
                                                buf, error_msg)) return
            case default
                if (.not. emit_i32_array_alloca(context%session, array_size, &
                                                buf, error_msg)) return
            end select

            if (allocated(call_node%arg_indices)) then
                call prepare_reference_args(arena, call_node%arg_indices, context, &
                                            VALUE_I32, func_name, user_args, &
                                            copyback_indices, error_msg)
                if (len_trim(error_msg) > 0) return
            else
                allocate (user_args(0)); allocate (copyback_indices(0))
            end if
            allocate (all_args(size(user_args) + 1))
            all_args(1) = buf
            do i = 1, size(user_args)
                all_args(i + 1) = user_args(i)
            end do
            if (.not. emit_void_call(context%session, &
                    call_emit_name(arena, func_name, context), all_args, error_msg)) return
            call copy_back_reference_args(context, user_args, copyback_indices, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return

            ! Bind a scratch symbol onto the buffer so element loads reuse the
            ! standard typed array-element addressing.
            call grow_symbols(context)
            sym = context%symbol_count + 1
            context%symbols(sym)%name = '__array_result_tmp'
            context%symbols(sym)%value_kind = element_kind
            context%symbols(sym)%is_array = .true.
            context%symbols(sym)%array_rank = 1
            context%symbols(sym)%array_size = array_size
            context%symbols(sym)%array_lower_bound = 1
            context%symbols(sym)%array_dim_sizes(1) = array_size
            context%symbols(sym)%array_dim_lowers(1) = 1
            context%symbols(sym)%element_address = buf
            context%symbol_count = sym

            ! The print-item loop already emitted the leading separator for this
            ! item; supply only the inter-element separators here.
            do k = 0_c_int64_t, int(array_size, c_int64_t) - 1_c_int64_t
                if (k > 0_c_int64_t) then
                    if (.not. emit_liric_print_space(context%session, error_msg)) &
                        return
                end if
                call load_array_linear_element(context, sym, k, value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (element_kind == VALUE_F32) then
                    if (.not. emit_liric_print_f32_value(context%session, value, &
                                                         error_msg)) return
                else if (element_kind == VALUE_F64) then
                    if (.not. emit_liric_print_f64_value(context%session, value, &
                                                         error_msg)) return
                else
                    if (.not. emit_liric_print_i32_value(context%session, &
                            context%i32_print_format_id, value, error_msg)) return
                end if
            end do
        class default
            error_msg = 'expected function call for array result print'
        end select
    end subroutine lower_print_array_result_call

    module subroutine lower_print_complex8(sym_idx, context, error_msg)
        integer, intent(in) :: sym_idx
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: re_val, im_val

        if (.not. emit_liric_f64_load(context%session, &
                context%symbols(sym_idx)%address, re_val, error_msg)) return
        if (.not. emit_liric_f64_load(context%session, &
                context%symbols(sym_idx)%element_address, im_val, error_msg)) return
        if (.not. emit_complex8_print_call(context%session, re_val, im_val, &
                                           error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_print_complex8

end submodule session_program_lowering_complex
