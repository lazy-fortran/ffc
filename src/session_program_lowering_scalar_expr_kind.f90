submodule (session_program_lowering_impl) session_program_lowering_scalar_expr_kind
    use session_program_lowering_scalar_kind, only: real_value_kind_of, &
        wider_real_kind, real_kind_from_kind_number
contains

    module procedure scalar_real_expr_kind
        !! The real kind of a scalar expression, or SCALAR_REAL_NONE when the
        !! expression is not a real scalar.
        integer :: symbol_index
        character(len=:), allocatable :: bin_op, bin_err
        integer :: bin_left, bin_right, bin_line, bin_col
        character(len=:), allocatable :: id_name, id_err

        vk = SCALAR_REAL_NONE
        if (.not. node_exists(arena, node_index)) return
        symbol_index = bound_cached_kind(context, node_index)
        if (symbol_index /= 0) then
            if (symbol_index == VALUE_F32 .or. symbol_index == VALUE_F64) &
                vk = symbol_index
            return
        end if

        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                                    bin_right, bin_line, bin_col, bin_err)
            vk = wider_real_kind( &
                 scalar_real_expr_kind(arena, bin_left, context), &
                 scalar_real_expr_kind(arena, bin_right, context))
            return
        end if

        if (is_literal(arena, node_index)) then
            ! A bare real literal ("2.5", "3.0e0") is default real (f32); a
            ! literal carrying a d exponent or an _8 / _real64 / named-kind
            ! suffix is f64 and must not be rounded through the f32 path.
            if (is_real_literal(arena, node_index)) then
                block
                    character(len=:), allocatable :: lit_value, lit_type, lit_err
                    call get_literal_info(arena, node_index, lit_value, &
                                          lit_type, lit_err)
                    if (literal_is_f64(lit_value, context, node_index)) then
                        vk = VALUE_F64
                    else
                        vk = VALUE_F32
                    end if
                end block
            end if
            return
        end if

        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, id_err)
            symbol_index = resolve_symbol_at_node(context, node_index, id_name)
            if (symbol_index > 0) then
                vk = real_value_kind_of(context%symbols(symbol_index)%value_kind)
            end if
            return
        end if

        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            vk = scalar_real_call_kind(arena, node, context)
        type is (component_access_node)
            ! %RE/%IM have the real kind of their complex base.  Derived
            ! components already expose their declared value kind here.
            if (allocated(node%component_name)) then
                if (same_name(node%component_name, 're') .or. &
                    same_name(node%component_name, 'im')) then
                    if (is_identifier(arena, node%base_expr_index)) then
                        call get_identifier_name(arena, node%base_expr_index, &
                                                 id_name, id_err)
                        if (len_trim(id_err) == 0) then
                            symbol_index = resolve_symbol_at_node(context, &
                                node%base_expr_index, id_name)
                            if (symbol_index > 0) then
                                select case (context%symbols(symbol_index)%value_kind)
                                case (VALUE_C4)
                                    vk = VALUE_F32
                                    return
                                case (VALUE_C8)
                                    vk = VALUE_F64
                                    return
                                end select
                            end if
                        end if
                    end if
                end if
            end if
            vk = real_value_kind_of(derived_component_access_kind(arena, &
                                                                   node, context))
        end select
    end procedure scalar_real_expr_kind

    module procedure scalar_real_call_kind
        !! The real kind of a call, subscript, or component reference.
        integer :: symbol_index
        integer :: call_arg_count
        integer :: call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)
        integer :: external_index
        character(len=:), allocatable :: callee_name

        vk = SCALAR_REAL_NONE

        if (node%base_expr_index > 0) then
            ! obj%comp(i): element of an array component.
            vk = real_value_kind_of( &
                 component_element_access_kind(arena, node, context))
            return
        end if

        ! A resolved procedure shadows an intrinsic of the same spelling.
        ! Its result kind comes from the signature, not the actual arguments.
        if (is_contained_function_reference(node, context)) then
            call call_argument_kinds(arena, node, context, VALUE_I32, &
                                     call_arg_count, call_arg_kinds)
            call call_argument_ranks(arena, node, context, call_arg_count, &
                                     call_arg_ranks)
            callee_name = degeneric_call_name(context, node%name, &
                call_arg_count, call_arg_kinds, call_arg_ranks)
            vk = real_value_kind_of(contained_function_kind(context, callee_name))
            return
        end if

        ! real(z)/aimag(z) yields the component kind of the complex operand.
        if (is_complex_component_extract(arena, node, context, VALUE_C8)) then
            vk = VALUE_F64
            return
        end if
        if (is_complex_component_extract(arena, node, context, VALUE_C4)) then
            vk = VALUE_F32
            return
        end if

        if (.not. allocated(node%name)) return
        if (same_name(node%name, 'merge')) then
            vk = real_value_kind_of(merge_value_kind(arena, node, context))
            return
        end if

        if (same_name(node%name, 'transfer') .and. allocated(node%arg_indices)) then
            if (size(node%arg_indices) == 2) then
                vk = real_value_kind_of( &
                     transfer_operand_kind(arena, node%arg_indices(2), context))
            end if
            return
        end if

        if (.not. is_contained_function_reference(node, context) .and. &
            (node%is_array_access .or. &
             is_declared_array_element_ref(node, context))) then
            symbol_index = find_symbol_compat(context, node%name)
            if (symbol_index > 0) then
                vk = real_value_kind_of(context%symbols(symbol_index)%value_kind)
            end if
            return
        end if

        if (is_real_inquiry_intrinsic(node%name)) then
            ! tiny/huge/epsilon return a constant of the argument's kind.
            vk = real_kind_from_kind_number( &
                 inquiry_arg_real_kind(arena, node, context))
            return
        end if

        ! Legacy conversion spellings have fixed result kinds: FLOAT and SNGL
        ! return default real and DFLOAT returns double precision. Keep them out of
        ! the generic REAL(KIND=) inference so the call is lowered by the
        ! matching width-specific path.
        if ((same_name(node%name, 'float') .or. &
             same_name(node%name, 'sngl')) .and. &
            .not. is_contained_f32_function(context, node%name) .and. &
            .not. is_contained_f64_function(context, node%name)) then
            vk = VALUE_F32
            return
        end if
        if (same_name(node%name, 'dfloat') .and. &
            .not. is_contained_f32_function(context, node%name) .and. &
            .not. is_contained_f64_function(context, node%name)) then
            vk = VALUE_F64
            return
        end if

        ! Legacy double-precision intrinsics are not part of the generic f64
        ! intrinsic table, but their result kind is fixed by the spelling.
        if (same_name(node%name, 'dabs') .or. &
            same_name(node%name, 'dmin1')) then
            vk = VALUE_F64
            return
        end if

        if (f64_intrinsic_id(node%name) /= F64_INTRINSIC_NONE) then
            vk = scalar_real_intrinsic_kind(arena, node, context)
            return
        end if

        ! dble() always returns real(8), regardless of argument kind.
        if (same_name(node%name, 'dble')) then
            vk = VALUE_F64
            return
        end if

        if (is_contained_f64_function(context, node%name)) then
            vk = VALUE_F64
            return
        end if
        if (is_contained_f32_function(context, node%name)) then
            vk = VALUE_F32
            return
        end if

        ! A typed scalar procedure pointer keeps the result kind of its
        ! same-unit target.  The f64 path is guarded again at lowering time so
        ! unresolved or flow-sensitive pointers cannot acquire an ABI by
        ! accident.
        if (is_proc_pointer_call(context, node%name)) then
            select case (proc_pointer_result_kind(arena, context, node%name))
            case (VALUE_F32, VALUE_PROC_PTR)
                vk = VALUE_F32
            case (VALUE_F64)
                vk = VALUE_F64
            end select
            return
        end if

        external_index = external_procedure_index(context, node%name)
        if (external_index > 0) then
            vk = real_value_kind_of(context%external_procedures( &
                external_index)%return_value_kind)
            if (vk /= SCALAR_REAL_NONE) return
        end if

        call call_argument_kinds(arena, node, context, VALUE_I32, &
                                 call_arg_count, call_arg_kinds)
        call call_argument_ranks(arena, node, context, call_arg_count, &
                                 call_arg_ranks)
        vk = real_value_kind_of(generic_call_return_kind(context, node%name, &
                 call_arg_count, call_arg_kinds, call_arg_ranks))
        if (vk /= SCALAR_REAL_NONE) return

        if (is_real_array_reduction(arena, node, context, VALUE_F64)) then
            vk = VALUE_F64
        else if (is_real_array_reduction(arena, node, context, VALUE_F32)) then
            vk = VALUE_F32
        else if (is_real_dot_product(arena, node, context, VALUE_F64)) then
            vk = VALUE_F64
        else if (is_real_dot_product(arena, node, context, VALUE_F32)) then
            vk = VALUE_F32
        end if
    end procedure scalar_real_call_kind

    module procedure scalar_real_intrinsic_kind
        !! Result kind of a real-valued elemental or conversion intrinsic.
        !! REAL(A[,KIND]) and AINT/ANINT(A[,KIND]) take their kind from the
        !! selector; every other intrinsic in the table is kind-preserving and
        !! takes the widest kind among its arguments.
        integer :: i, argument_index, kind_index

        vk = SCALAR_REAL_NONE

        if (f64_intrinsic_id(node%name) == F64_INTRINSIC_REAL) then
            if (real_intrinsic_is_f64(arena, node, context)) then
                vk = VALUE_F64
            else
                vk = VALUE_F32
            end if
            return
        end if

        if (real_conversion_intrinsic(node%name) .and. allocated(node%arg_indices)) then
            if (size(node%arg_indices) >= 2) then
                call intrinsic_real_conversion_args(arena, node, argument_index, &
                                                    kind_index)
                if (real_conversion_kind_is_f64(arena, kind_index)) then
                    vk = VALUE_F64
                else
                    vk = VALUE_F32
                end if
                return
            end if
        end if

        if (.not. allocated(node%arg_indices)) return
        if (size(node%arg_indices) < 1) return

        ! abs() of a complex yields a real magnitude of the component kind.
        if (same_name(node%name, 'abs')) then
            if (complex_value_kind(arena, node%arg_indices(1), context) == VALUE_C8) then
                vk = VALUE_F64
                return
            end if
            if (complex_value_kind(arena, node%arg_indices(1), context) == VALUE_C4) then
                vk = VALUE_F32
                return
            end if
        end if

        do i = 1, size(node%arg_indices)
            vk = wider_real_kind(vk, &
                 scalar_real_expr_kind(arena, node%arg_indices(i), context))
        end do
    end procedure scalar_real_intrinsic_kind

end submodule session_program_lowering_scalar_expr_kind
