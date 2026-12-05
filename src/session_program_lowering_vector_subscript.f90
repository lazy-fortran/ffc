submodule (session_program_lowering_impl) vector_subscript
    !! `vector_subscript` procedures, moved out of `session_program_lowering_vector_subscript.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

    integer, parameter :: SUBSCRIPT_SCALAR = 1, SUBSCRIPT_TRIPLET = 2, &
                          SUBSCRIPT_VECTOR = 3

    !> a(s1, ..., sn) where each subscript is a scalar, a triplet or a vector.
    !> Byte offsets follow the named array's view: base, lower bounds and
    !> strides of every source dimension (F2023 9.5.3.3).
    type :: general_section_t
        integer :: source_rank = 0, result_rank = 0, value_kind = 0
        integer :: kind(7) = 0, result_dim(7) = 0, vector(7) = 0
        type(lr_operand_desc_t) :: base
        type(lr_operand_desc_t) :: lowers(7), strides(7)
        type(lr_operand_desc_t) :: first(7), step(7)
        type(lr_operand_desc_t) :: extents(7)
    end type general_section_t

contains

    module procedure is_general_section
    !! A reference with a vector subscript and at least one more vector
    !! or triplet. One vector among scalars is handled by rebinding the
    !! vector inside the elemental loop instead.
    character(len=:), allocatable :: name
    integer, allocatable :: subscripts(:)
    integer :: sym, d, n_vector, n_section

    is_general_section = .false.
    call section_parts(arena, node_index, name, subscripts)
    if (len(name) == 0) return
    sym = find_symbol_compat(context, name)
    if (sym <= 0) return
    associate (s => context%symbols(sym))
        if (.not. s%is_array .or. s%is_derived .or. &
            s%value_kind == VALUE_CHARACTER) return
        if (size(subscripts) /= s%array_rank) return
    end associate
    n_vector = 0
    n_section = 0
    do d = 1, size(subscripts)
        select case (subscript_kind(arena, subscripts(d), context))
        case (SUBSCRIPT_VECTOR)
            n_vector = n_vector + 1
            n_section = n_section + 1
        case (SUBSCRIPT_TRIPLET)
            n_section = n_section + 1
        end select
    end do
    is_general_section = n_vector >= 1 .and. n_section >= 2
    end procedure is_general_section

    subroutine section_parts(arena, node_index, name, subscripts)
        !! Array name and subscripts of a(s1, ...), whether it was parsed as a
        !! subscripted reference or as an array section.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=:), allocatable, intent(out) :: name
        integer, allocatable, intent(out) :: subscripts(:)
        character(len=:), allocatable :: err

        name = ''
        allocate (subscripts(0))
        if (.not. node_exists(arena, node_index)) return
        select type (n => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. n%is_array_access .or. n%base_expr_index > 0) return
            if (.not. allocated(n%name) .or. .not. allocated(n%arg_indices)) return
            name = n%name
            subscripts = n%arg_indices
        type is (array_slice_node)
            if (n%is_character_substring) return
            if (.not. is_identifier(arena, n%array_index)) return
            call get_identifier_name(arena, n%array_index, name, err)
            if (len_trim(err) > 0) then
                name = ''
                return
            end if
            subscripts = n%bounds_indices(1:n%num_dimensions)
        end select
    end subroutine section_parts

    integer function subscript_kind(arena, index, context) result(kind)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: index
        type(lowering_context_t), intent(in) :: context

        kind = SUBSCRIPT_SCALAR
        if (.not. node_exists(arena, index)) return
        select type (n => arena%entries(index)%node)
        type is (range_expression_node)
            kind = SUBSCRIPT_TRIPLET
            return
        end select
        if (.not. is_scalar_broadcast_rhs(arena, index, context)) &
            kind = SUBSCRIPT_VECTOR
    end function subscript_kind

    subroutine prepare_general_section(arena, node_index, context, section, &
                                       error_msg)
        !! Evaluate every subscript once: scalars and triplet bounds to i64,
        !! vectors into integer arrays, and the result extent of each kept
        !! dimension, max(0, (hi - lo + st) / st) for a triplet.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(general_section_t), intent(out) :: section
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_extents(7), lo, hi, st, span, count
        type(lr_operand_desc_t) :: zero, one, negative, clamped
        integer :: sym, d, r, rank, extents(ARRAY_EXPR_MAX_RANK)
        integer, allocatable :: subscripts(:)
        character(len=:), allocatable :: name
        logical :: handled

        call set_empty(error_msg)
        call section_parts(arena, node_index, name, subscripts)
        sym = find_symbol_compat(context, name)
        section%source_rank = context%symbols(sym)%array_rank
        section%value_kind = context%symbols(sym)%value_kind
        call named_target_view(arena, name, node_index, section%source_rank, context, &
            section%base, section%lowers, source_extents, section%strides, &
            error_msg)
        if (len_trim(error_msg) > 0) return
        zero = i64_immediate(context%session, 0_c_int64_t)
        one = i64_immediate(context%session, 1_c_int64_t)
        r = 0
        do d = 1, section%source_rank
            section%kind(d) = subscript_kind(arena, subscripts(d), context)
            select case (section%kind(d))
            case (SUBSCRIPT_SCALAR)
                call lower_index_i64(arena, subscripts(d), context, &
                                     section%first(d), error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            case (SUBSCRIPT_TRIPLET)
                select type (b => arena%entries(subscripts(d))%node)
                type is (range_expression_node)
                    lo = section%lowers(d)
                    if (b%start_index > 0) call lower_index_i64(arena, &
                        b%start_index, context, lo, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (b%end_index > 0) then
                        call lower_index_i64(arena, b%end_index, context, hi, &
                                             error_msg)
                    else
                        if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                                lo, source_extents(d), span, error_msg)) return
                        if (.not. emit_i64_binary(context%session, LR_OP_SUB, &
                                span, one, hi, error_msg)) return
                    end if
                    if (len_trim(error_msg) > 0) return
                    st = one
                    if (b%stride_index > 0) call lower_index_i64(arena, &
                        b%stride_index, context, st, error_msg)
                    if (len_trim(error_msg) > 0) return
                end select
                section%first(d) = lo
                section%step(d) = st
                if (.not. emit_i64_binary(context%session, LR_OP_SUB, hi, lo, &
                        span, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, span, st, &
                        count, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_SDIV, count, st, &
                        span, error_msg)) return
                if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, span, &
                        zero, negative, error_msg)) return
                call select_value(context, negative, zero, span, clamped, error_msg)
                if (len_trim(error_msg) > 0) return
                r = r + 1
                if (.not. emit_liric_i64_to_i32(context%session, clamped, &
                        section%extents(r), error_msg)) return
            case (SUBSCRIPT_VECTOR)
                call array_expression_static_shape(arena, subscripts(d), &
                                                   context, rank, extents)
                if (rank > 0) then
                    call materialize_array_expression(arena, subscripts(d), &
                        context, section%vector(d), error_msg)
                else
                    call materialize_runtime_elemental(arena, &
                        subscripts(d), context, section%vector(d), &
                        handled, error_msg)
                    if (len_trim(error_msg) == 0 .and. .not. handled) &
                        call unsupported_feature_error('vector subscript', &
                            get_node_line(arena, node_index), get_node_column(arena, node_index), 'direct LIRIC session '// &
                            'cannot evaluate this vector subscript', error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                if (context%symbols(section%vector(d))%value_kind /= VALUE_I32) then
                    error_msg = 'vector subscript must be a default integer array'
                    return
                end if
                r = r + 1
                call array_element_count_i32(context, section%vector(d), &
                                             section%extents(r), error_msg)
                if (len_trim(error_msg) > 0) return
            end select
            section%result_dim(d) = r
        end do
        section%result_rank = r
    end subroutine prepare_general_section

    subroutine lower_index_i64(arena, expr_index, context, bound, error_msg)
        !! A subscript or triplet bound as a sign-extended i64.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: bound
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: narrow

        call lower_i32_expression(arena, expr_index, context, narrow, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, narrow, bound, &
                error_msg, sign_extend=.true.)) return
    end subroutine lower_index_i64

    subroutine general_section_address(section, linear, context, address, &
                                       error_msg)
        !! Address of result element `linear` (zero-based, column-major).
        type(general_section_t), intent(in) :: section
        type(lr_operand_desc_t), intent(in) :: linear
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: address
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: k(7), rest, next, index, wide, term, offset, &
                                   sum
        integer :: d, r

        rest = linear
        do r = 1, section%result_rank
            if (r == section%result_rank) then
                k(r) = rest
                exit
            end if
            if (.not. emit_i32_binary(context%session, LR_OP_SREM, rest, &
                    section%extents(r), k(r), error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_SDIV, rest, &
                    section%extents(r), next, error_msg)) return
            rest = next
        end do
        offset = i64_immediate(context%session, 0_c_int64_t)
        do d = 1, section%source_rank
            r = section%result_dim(d)
            select case (section%kind(d))
            case (SUBSCRIPT_SCALAR)
                index = section%first(d)
            case (SUBSCRIPT_TRIPLET)
                if (.not. emit_liric_i32_to_i64(context%session, k(r), wide, &
                        error_msg, sign_extend=.true.)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, wide, &
                        section%step(d), term, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                        section%first(d), term, index, error_msg)) return
            case (SUBSCRIPT_VECTOR)
                call load_array_element_at_operand(context, section%vector(d), &
                                                   k(r), wide, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i64(context%session, wide, index, &
                        error_msg, sign_extend=.true.)) return
            end select
            if (.not. emit_i64_binary(context%session, LR_OP_SUB, index, &
                    section%lowers(d), wide, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, wide, &
                    section%strides(d), term, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_ADD, offset, term, &
                    sum, error_msg)) return
            offset = sum
        end do
        if (.not. emit_ptr_offset_dyn(context%session, section%base, offset, &
                address, error_msg)) return
        call set_empty(error_msg)
    end subroutine general_section_address

    subroutine general_section_total(section, context, total, error_msg)
        type(general_section_t), intent(in) :: section
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: total
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: partial
        integer :: r

        call set_empty(error_msg)
        total = section%extents(1)
        do r = 2, section%result_rank
            partial = total
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, partial, &
                    section%extents(r), total, error_msg)) return
        end do
    end subroutine general_section_total

    module procedure check_vector_assignment
    !! Constraints on a(s1, ...) = rhs with vector subscripts that are
    !! known at compile time: integer vectors (F2023 R923), constant
    !! subscripts within the declared bounds, and a right side of the
    !! same shape (10.2.1.2).
    character(len=:), allocatable :: name, err
    integer, allocatable :: subscripts(:)
    integer :: sym, d, e, kind, rank, rhs_rank, section_rank
    integer :: extents(ARRAY_EXPR_MAX_RANK), rhs_extents(ARRAY_EXPR_MAX_RANK)
    integer :: section_extents(ARRAY_EXPR_MAX_RANK)
    integer(c_int64_t) :: value, lower, upper, stride
    logical :: static_section

    call set_empty(error_msg)
    call section_parts(arena, node%target_index, name, subscripts)
    if (len(name) == 0) return
    sym = find_symbol_compat(context, name)
    if (sym <= 0) return
    static_section = .true.
    section_rank = 0
    do d = 1, size(subscripts)
        select case (subscript_kind(arena, subscripts(d), context))
        case (SUBSCRIPT_VECTOR)
            kind = array_expression_element_kind(arena, subscripts(d), context)
            if (all(kind /= [VALUE_I32, VALUE_I64, VALUE_I16, VALUE_I8])) then
                error_msg = 'vector subscript must be an integer array: '// &
                            trim(name)
                return
            end if
            call array_expression_static_shape(arena, subscripts(d), context, &
                                               rank, extents)
            if (rank == 1) then
                section_rank = section_rank + 1
                section_extents(section_rank) = extents(1)
            else
                static_section = .false.
            end if
            if (context%symbols(sym)%has_runtime_dim_size(d) .or. &
                context%symbols(sym)%is_allocatable .or. &
                context%symbols(sym)%is_pointer .or. &
                context%symbols(sym)%has_runtime_descriptor) cycle
            lower = context%symbols(sym)%array_dim_lowers(d)
            upper = lower + context%symbols(sym)%array_dim_sizes(d) - 1
            select type (v => arena%entries(subscripts(d))%node)
            type is (array_literal_node)
                if (.not. allocated(v%element_indices)) cycle
                do e = 1, size(v%element_indices)
                    call eval_i32_constant(arena, v%element_indices(e), &
                                           context, value, err)
                    if (len_trim(err) > 0) cycle
                    if (value < lower .or. value > upper) then
                        error_msg = 'vector subscript index is out of bounds'
                        return
                    end if
                end do
            end select
        case (SUBSCRIPT_TRIPLET)
            section_rank = section_rank + 1
            section_extents(section_rank) = constant_triplet_extent( &
                subscripts(d), d)
            if (section_extents(section_rank) < 0) static_section = .false.
        end select
    end do
    if (.not. static_section .or. section_rank < 1) return
    if (is_scalar_broadcast_rhs(arena, node%value_index, context)) return
    call array_expression_static_shape(arena, node%value_index, context, &
                                       rhs_rank, rhs_extents)
    if (rhs_rank < 1) return
    if (rhs_rank == section_rank) then
        if (all(rhs_extents(1:rhs_rank) == section_extents(1:section_rank))) &
            return
    end if
    error_msg = 'vector subscript assignment is nonconformable: '//trim(name)

contains

    integer function constant_triplet_extent(index, dim) result(extent)
        ! Extent of lo:hi:st with constant bounds, -1 otherwise.
        integer, intent(in) :: index, dim

        extent = -1
        if (context%symbols(sym)%has_runtime_dim_size(dim) .or. &
            context%symbols(sym)%is_allocatable .or. &
            context%symbols(sym)%is_pointer .or. &
            context%symbols(sym)%has_runtime_descriptor) return
        lower = context%symbols(sym)%array_dim_lowers(dim)
        upper = lower + context%symbols(sym)%array_dim_sizes(dim) - 1
        stride = 1
        select type (b => arena%entries(index)%node)
        type is (range_expression_node)
            if (b%start_index > 0) then
                call eval_i32_constant(arena, b%start_index, context, lower, err)
                if (len_trim(err) > 0) return
            end if
            if (b%end_index > 0) then
                call eval_i32_constant(arena, b%end_index, context, upper, err)
                if (len_trim(err) > 0) return
            end if
            if (b%stride_index > 0) then
                call eval_i32_constant(arena, b%stride_index, context, stride, &
                                       err)
                if (len_trim(err) > 0 .or. stride == 0) return
            end if
        end select
        extent = int(max(0_c_int64_t, (upper - lower + stride)/stride))
    end function constant_triplet_extent
    end procedure check_vector_assignment

    module procedure materialize_general_section
    !! Gather the section into a temporary of its run-time shape.
    type(general_section_t) :: section
    type(lr_operand_desc_t) :: total, address, value
    type(index_loop_t) :: loop

    call set_empty(error_msg)
    symbol_index = cached_array_expression_symbol(context, node_index)
    if (symbol_index > 0) return
    call prepare_general_section(arena, node_index, context, section, error_msg)
    if (len_trim(error_msg) > 0) return
    call create_runtime_array_temp(context, section%value_kind, &
        section%result_rank, section%extents(1:section%result_rank), &
        symbol_index, error_msg)
    if (len_trim(error_msg) > 0) return
    call general_section_total(section, context, total, error_msg)
    if (len_trim(error_msg) > 0) return
    call begin_index_loop(context, total, loop, error_msg)
    if (len_trim(error_msg) > 0) return
    call general_section_address(section, loop%index, context, address, &
                                 error_msg)
    if (len_trim(error_msg) > 0) return
    call emit_array_value_load(context, section%value_kind, address, value, &
                               error_msg)
    if (len_trim(error_msg) > 0) return
    call store_array_element_at_operand(context, symbol_index, loop%index, &
                                        value, error_msg)
    if (len_trim(error_msg) > 0) return
    call end_index_loop(context, loop, error_msg)
    if (len_trim(error_msg) > 0) return
    call cache_array_expression_symbol(context, node_index, symbol_index)
    end procedure materialize_general_section

    module procedure lower_general_section_assignment
    !! Scatter: the right side is evaluated in full first, then stored
    !! element by element through the section's addresses.
    type(general_section_t) :: section
    type(lr_operand_desc_t) :: total, address, value, converted
    type(index_loop_t) :: loop
    integer :: rhs_sym
    logical :: scalar

    call check_vector_assignment(arena, node, context, error_msg)
    if (len_trim(error_msg) > 0) return
    rhs_sym = 0
    scalar = is_scalar_broadcast_rhs(arena, node%value_index, context)
    if (.not. scalar) then
        call materialize_array_value(arena, node%value_index, context, &
                                     rhs_sym, error_msg)
        if (len_trim(error_msg) > 0) return
    end if
    call prepare_general_section(arena, node%target_index, context, section, &
                                 error_msg)
    if (len_trim(error_msg) > 0) return
    if (scalar) then
        call lower_expression_by_kind(arena, node%value_index, context, &
                                      section%value_kind, value, error_msg)
        if (len_trim(error_msg) > 0) return
    end if
    call general_section_total(section, context, total, error_msg)
    if (len_trim(error_msg) > 0) return
    call begin_index_loop(context, total, loop, error_msg)
    if (len_trim(error_msg) > 0) return
    if (.not. scalar) then
        call load_array_element_at_operand(context, rhs_sym, loop%index, &
                                           converted, error_msg)
        if (len_trim(error_msg) > 0) return
        value = converted
        if (context%symbols(rhs_sym)%value_kind /= section%value_kind) then
            call convert_element_kind(context, converted, &
                context%symbols(rhs_sym)%value_kind, section%value_kind, &
                value, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
    end if
    call general_section_address(section, loop%index, context, address, &
                                 error_msg)
    if (len_trim(error_msg) > 0) return
    call emit_array_value_store(context, section%value_kind, value, address, &
                                error_msg)
    if (len_trim(error_msg) > 0) return
    call end_index_loop(context, loop, error_msg)
    end procedure lower_general_section_assignment


    subroutine describe_vector_subscript(arena, target, context, base_index, &
                                         vector_index, literal_index, extent, &
                                         handled, error_msg, index_offset)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: target
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: base_index
        integer, intent(out) :: vector_index
        integer, intent(out) :: literal_index
        integer, intent(out) :: extent
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t), intent(out), optional :: index_offset
        character(len=:), allocatable :: id_name
        integer(c_int64_t) :: cval
        integer :: subscript_index
        integer :: sym

        handled = .false.
        base_index = 0
        vector_index = 0
        literal_index = 0
        extent = 0
        if (present(index_offset)) index_offset = 0_c_int64_t
        call set_empty(error_msg)

        if (.not. allocated(target%name)) return
        if (.not. allocated(target%arg_indices)) return
        if (size(target%arg_indices) /= 1) return
        base_index = find_symbol_compat(context, target%name)
        if (base_index <= 0) then
            base_index = 0
            return
        end if
        if (.not. context%symbols(base_index)%is_array) then
            base_index = 0
            return
        end if
        if (context%symbols(base_index)%is_allocatable) then
            base_index = 0
            return
        end if
        if (context%symbols(base_index)%array_rank /= 1) then
            base_index = 0
            return
        end if

        subscript_index = target%arg_indices(1)
        if (.not. node_exists(arena, subscript_index)) then
            base_index = 0
            return
        end if

        if (is_identifier(arena, subscript_index)) then
            call get_identifier_name(arena, subscript_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = find_symbol_compat(context, id_name)
            if (sym <= 0) then
                base_index = 0
                return
            end if
            if (.not. context%symbols(sym)%is_array) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%is_allocatable) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%array_rank /= 1) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_I32) then
                error_msg = 'vector subscript requires an integer index vector: '// &
                            trim(id_name)
                return
            end if
            vector_index = sym
            extent = context%symbols(sym)%array_size
            handled = .true.
            return
        end if

        select type (subscript => arena%entries(subscript_index)%node)
        type is (array_slice_node)
            ! A(X(:)) = ... scatters through the same index vector as A(X).
            ! Accept only the bare full-range colon on a static rank-1 i32
            ! identifier; any bounds or stride stays declined.
            if (subscript%num_dimensions /= 1) then
                base_index = 0
                return
            end if
            if (subscript%bounds_indices(1) <= 0) then
                base_index = 0
                return
            end if
            select type (bnd => arena%entries(subscript%bounds_indices(1))%node)
            type is (range_expression_node)
                ! Bare colon: implicit (0) start, end, and stride.
                if (bnd%start_index /= 0 .or. &
                    bnd%end_index /= 0 .or. bnd%stride_index /= 0) then
                    base_index = 0
                    return
                end if
            class default
                base_index = 0
                return
            end select
            if (.not. is_identifier(arena, subscript%array_index)) then
                base_index = 0
                return
            end if
            call get_identifier_name(arena, subscript%array_index, id_name, &
                                     error_msg)
            if (len_trim(error_msg) > 0) then
                call set_empty(error_msg)
                base_index = 0
                return
            end if
            sym = find_symbol_compat(context, id_name)
            if (sym <= 0) then
                base_index = 0
                return
            end if
            if (.not. context%symbols(sym)%is_array) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%is_allocatable) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%array_rank /= 1) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_I32) then
                error_msg = 'vector subscript requires an integer index vector: '// &
                            trim(id_name)
                return
            end if
            vector_index = sym
            extent = context%symbols(sym)%array_size
            handled = .true.
            return
        type is (binary_op_node)
            ! A(X + k) = ...: a vector index shifted by a foldable constant.
            if (.not. same_name(subscript%operator, '+') .and. &
                .not. same_name(subscript%operator, '-')) then
                base_index = 0
                return
            end if
            if (.not. is_identifier(arena, subscript%left_index)) then
                base_index = 0
                return
            end if
            call get_identifier_name(arena, subscript%left_index, id_name, &
                                     error_msg)
            if (len_trim(error_msg) > 0) then
                call set_empty(error_msg)
                base_index = 0
                return
            end if
            sym = find_symbol_compat(context, id_name)
            if (sym <= 0) then
                base_index = 0
                return
            end if
            if (.not. context%symbols(sym)%is_array) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%is_allocatable) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%array_rank /= 1) then
                base_index = 0
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_I32) then
                base_index = 0
                return
            end if
            call eval_i32_constant(arena, subscript%right_index, context, &
                                   cval, error_msg)
            if (len_trim(error_msg) > 0) then
                call set_empty(error_msg)
                base_index = 0
                return
            end if
            if (same_name(subscript%operator, '-')) cval = -cval
            vector_index = sym
            extent = context%symbols(sym)%array_size
            if (present(index_offset)) index_offset = cval
            handled = .true.
            return
        type is (array_literal_node)
            if (.not. allocated(subscript%element_indices)) then
                base_index = 0
                return
            end if
            literal_index = subscript_index
            extent = size(subscript%element_indices)
            handled = extent > 0
            if (.not. handled) base_index = 0
        end select
    end subroutine describe_vector_subscript

    subroutine lower_vector_subscript_assignment(arena, node, target, context, &
                                                 handled, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(call_or_subscript_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: values(:)
        type(lr_operand_desc_t), allocatable :: indices(:)
        integer :: base_index, vector_index, literal_index, extent
        integer :: vk, k
        integer(c_int64_t) :: idx_offset

        call lower_vector_target_assignment(arena, node, target, context, &
                                            handled, error_msg)
        if (handled .or. len_trim(error_msg) > 0) return
        call describe_vector_subscript(arena, target, context, base_index, &
                                       vector_index, literal_index, extent, &
                                       handled, error_msg, idx_offset)
        if (len_trim(error_msg) > 0) return
        if (.not. handled) return

        vk = context%symbols(base_index)%value_kind
        select case (vk)
        case (VALUE_I32, VALUE_F32, VALUE_F64)
            ! supported scatter element kinds
        case default
            error_msg = 'vector subscript assignment supports integer, '// &
                        'real(4), and real(8) arrays'
            return
        end select

        allocate (values(extent))
        allocate (indices(extent))

        ! Phase 1: materialise the right-hand side, then the subscripts.
        call materialise_vector_subscript_rhs(arena, node%value_index, context, &
                                              vk, extent, values, error_msg)
        if (len_trim(error_msg) > 0) return
        call materialise_vector_subscript_indices(arena, context, base_index, &
                                                  vector_index, literal_index, &
                                                  extent, indices, error_msg, &
                                                  idx_offset)
        if (len_trim(error_msg) > 0) return

        ! Phase 2: scatter in array element order.
        do k = 1, extent
            call store_array_element_at_operand(context, base_index, indices(k), &
                                                values(k), error_msg)
            if (len_trim(error_msg) > 0) then
                error_msg = 'vector_subscript_store: '//error_msg
                return
            end if
        end do
        call set_empty(error_msg)
    end subroutine lower_vector_subscript_assignment

    subroutine materialise_vector_subscript_indices(arena, context, base_index, &
                                                    vector_index, literal_index, &
                                                    extent, indices, error_msg, &
                                                    index_offset)
        ! Produce the zero-based linear offsets of the scatter targets. A named
        ! index vector is read element by element at run time; a constructor
        ! subscript folds to constants, which lets bounds be checked here.
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: base_index
        integer, intent(in) :: vector_index
        integer, intent(in) :: literal_index
        integer, intent(in) :: extent
        type(lr_operand_desc_t), intent(inout) :: indices(:)
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t), intent(in), optional :: index_offset
        type(lr_operand_desc_t) :: raw, shifted
        integer(c_int64_t) :: lower_bound, index_value, off
        integer :: k

        lower_bound = int(context%symbols(base_index)%array_lower_bound, c_int64_t)
        off = 0_c_int64_t
        if (present(index_offset)) off = index_offset
        if (vector_index > 0) then
            do k = 1, extent
                call load_array_linear_element(context, vector_index, &
                                               int(k - 1, c_int64_t), raw, &
                                               error_msg)
                if (len_trim(error_msg) > 0) return
                if (off /= 0_c_int64_t) then
                    if (.not. emit_i32_binary(context%session, LR_OP_ADD, &
                            raw, i32_immediate(context%session, off), shifted, &
                            error_msg)) then
                        error_msg = 'vector_subscript_index: '//error_msg
                        return
                    end if
                    raw = shifted
                end if
                if (.not. emit_i32_binary(context%session, LR_OP_SUB, raw, &
                        i32_immediate(context%session, lower_bound), indices(k), &
                        error_msg)) then
                    error_msg = 'vector_subscript_index: '//error_msg
                    return
                end if
            end do
            call set_empty(error_msg)
            return
        end if

        select type (subscript => arena%entries(literal_index)%node)
        type is (array_literal_node)
            do k = 1, extent
                call eval_i32_constant(arena, subscript%element_indices(k), &
                                       context, index_value, error_msg)
                if (len_trim(error_msg) > 0) then
                    error_msg = 'vector subscript requires an integer index vector'
                    return
                end if
                if (index_value < lower_bound) then
                    error_msg = 'vector subscript index is out of bounds'
                    return
                end if
                if (index_value > lower_bound + &
                    int(context%symbols(base_index)%array_size, c_int64_t) - &
                    1_c_int64_t) then
                    error_msg = 'vector subscript index is out of bounds'
                    return
                end if
                indices(k) = i32_immediate(context%session, index_value - lower_bound)
            end do
        class default
            error_msg = 'vector subscript requires an integer index vector'
            return
        end select
        call set_empty(error_msg)
    end subroutine materialise_vector_subscript_indices

    subroutine materialise_vector_subscript_rhs(arena, value_index, context, vk, &
                                                extent, values, error_msg)
        ! Evaluate the right-hand side into `extent` operands before any store.
        ! Array constructors, whole rank-1 arrays, gathers a(w), and scalar
        ! broadcasts are covered; anything else is rejected rather than silently
        ! mis-scattered.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        integer, intent(in) :: extent
        type(lr_operand_desc_t), intent(inout) :: values(:)
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: gather_indices(:)
        type(lr_operand_desc_t) :: scalar_value
        integer :: source_index, source_vector, source_literal, source_extent
        integer :: k, sym
        logical :: is_vector_gather

        call set_empty(error_msg)
        if (.not. node_exists(arena, value_index)) then
            error_msg = 'vector subscript assignment has no right-hand side'
            return
        end if

        select type (rhs => arena%entries(value_index)%node)
        type is (array_literal_node)
            if (.not. allocated(rhs%element_indices)) then
                error_msg = 'array constructor has no elements'
                return
            end if
            if (size(rhs%element_indices) /= extent) then
                error_msg = 'vector subscript assignment is nonconformable: '// &
                            'index vector and right-hand side differ in size'
                return
            end if
            do k = 1, extent
                call lower_vector_subscript_scalar(arena, rhs%element_indices(k), &
                                                   context, vk, values(k), &
                                                   error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            return
        type is (identifier_node)
            sym = find_symbol_compat(context, rhs%name)
            if (sym > 0) then
                if (context%symbols(sym)%is_array) then
                    if (context%symbols(sym)%is_allocatable) then
                        error_msg = 'vector subscript assignment requires a '// &
                                    'fixed-size right-hand side'
                        return
                    end if
                    if (context%symbols(sym)%array_rank /= 1) then
                        error_msg = 'vector subscript assignment requires a '// &
                                    'rank-1 right-hand side'
                        return
                    end if
                    if (context%symbols(sym)%array_size /= extent) then
                        error_msg = 'vector subscript assignment is '// &
                                    'nonconformable: index vector and '// &
                                    'right-hand side differ in size'
                        return
                    end if
                    do k = 1, extent
                        call load_array_linear_element(context, sym, &
                                                       int(k - 1, c_int64_t), &
                                                       values(k), error_msg)
                        if (len_trim(error_msg) > 0) return
                    end do
                    return
                end if
            end if
        type is (call_or_subscript_node)
            call describe_vector_subscript(arena, rhs, context, source_index, &
                                           source_vector, source_literal, &
                                           source_extent, is_vector_gather, &
                                           error_msg)
            if (len_trim(error_msg) > 0) return
            if (is_vector_gather) then
                if (source_extent /= extent) then
                    error_msg = 'vector subscript assignment is nonconformable: '// &
                                'index vector and right-hand side differ in size'
                    return
                end if
                allocate (gather_indices(extent))
                call materialise_vector_subscript_indices(arena, context, &
                                                          source_index, &
                                                          source_vector, &
                                                          source_literal, extent, &
                                                          gather_indices, error_msg)
                if (len_trim(error_msg) > 0) return
                do k = 1, extent
                    call load_array_element_at_operand(context, source_index, &
                                                       gather_indices(k), &
                                                       values(k), error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
                return
            end if
        end select

        if (.not. is_scalar_broadcast_rhs(arena, value_index, context)) then
            call materialise_vector_subscript_expression(arena, value_index, &
                context, vk, extent, values, error_msg)
            return
        end if

        ! Scalar broadcast.
        call lower_vector_subscript_scalar(arena, value_index, context, vk, &
                                           scalar_value, error_msg)
        if (len_trim(error_msg) > 0) return
        do k = 1, extent
            values(k) = scalar_value
        end do
    end subroutine materialise_vector_subscript_rhs

    subroutine materialise_vector_subscript_expression(arena, value_index, &
                                                       context, vk, extent, &
                                                       values, error_msg)
        ! Any other array expression is assigned to a temporary of the
        ! target's element type through the ordinary array assignment, so
        ! `a(v) = a(v) + 1` reads every element before the scatter.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        integer, intent(in) :: extent
        type(lr_operand_desc_t), intent(inout) :: values(:)
        character(len=:), allocatable, intent(out) :: error_msg
        type(assignment_node) :: assignment
        integer :: temp, k

        call create_array_expression_temp(context, vk, extent, 0, temp, error_msg)
        if (len_trim(error_msg) > 0) return
        assignment%target_index = 0
        assignment%value_index = value_index
        assignment%line = get_node_line(arena, value_index)
        assignment%column = get_node_column(arena, value_index)
        call lower_array_whole_assignment(arena, assignment, temp, context, &
                                          error_msg)
        if (len_trim(error_msg) > 0) return
        do k = 1, extent
            call load_array_linear_element(context, temp, int(k - 1, c_int64_t), &
                                           values(k), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine materialise_vector_subscript_expression

    subroutine lower_vector_subscript_scalar(arena, expr_index, context, vk, &
                                             value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        if (vk == VALUE_F32) then
            call lower_f32_operand(arena, expr_index, context, value, error_msg)
        else if (vk == VALUE_F64) then
            call lower_f64_operand(arena, expr_index, context, value, error_msg)
        else
            call lower_i32_expression(arena, expr_index, context, value, error_msg)
        end if
    end subroutine lower_vector_subscript_scalar


end submodule vector_subscript
