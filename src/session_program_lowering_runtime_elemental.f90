submodule (session_program_lowering_impl) runtime_elemental
    !! Whole-array assignment `a = expr` over elementwise expressions of
    !! arrays, whether their extents are constant or known only at run time
    !! (allocatables, automatic arrays, descriptor-bound dummies). One LIRIC
    !! loop walks the linear
    !! element index. Inside the body every whole-array operand is rebound to
    !! its current element as a by-value scalar, so the ordinary scalar
    !! expression lowering supplies type promotion, intrinsics and operators
    !! with exactly the elemental semantics of F2018 10.1.4 and 10.2.1.3.
    implicit none

    integer, parameter :: MAX_ELEMENTAL_OPERANDS = 16

contains

    module subroutine try_lower_runtime_elemental_assignment(arena, node, &
            target_sym, context, handled, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg

        call try_lower_elemental_loop(arena, node%value_index, target_sym, &
                                      context, handled, error_msg)
    end subroutine try_lower_runtime_elemental_assignment

    module subroutine lower_pointer_array_whole_assignment(arena, node, &
            target_sym, context, error_msg)
        !! p = expr writes the elements of p's target; the shape is that of
        !! the target, and nothing is (re)allocated.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(assignment_node) :: temp_assignment
        integer :: sym, vk, rank
        integer :: dims(ARRAY_MAX_RANK), extents(ARRAY_EXPR_MAX_RANK)
        logical :: handled

        call set_empty(error_msg)
        if (is_scalar_broadcast_rhs(arena, node%value_index, context)) then
            call lower_expression_by_kind(arena, node%value_index, context, &
                context%symbols(target_sym)%value_kind, value, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_fill_loop(context, target_sym, value, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
        else
            select type (rhs => arena%entries(node%value_index)%node)
            type is (array_literal_node)
                call materialize_array_expression(arena, node%value_index, &
                                                  context, sym, error_msg)
                if (len_trim(error_msg) > 0) return
            end select
            call try_lower_elemental_loop(arena, node%value_index, target_sym, &
                                          context, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
        end if
        ! RESHAPE without ORDER and PAD keeps the source's element order, so
        ! a conforming target receives the source elements in sequence.
        sym = plain_reshape_source(arena, node%value_index, context)
        if (sym > 0) then
            call copy_array_elements(context, sym, target_sym, error_msg)
            return
        end if
        ! An array-valued intrinsic or another expression of static shape is
        ! evaluated into a temporary by the ordinary paths, then copied.
        call array_intrinsic_result_shape(arena, node%value_index, context, vk, &
                                          rank, dims)
        if (rank > 0) then
            call create_array_expression_temp(context, vk, product(dims(1:rank)), &
                                              0, sym, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(sym)%array_rank = rank
            context%symbols(sym)%array_dim_sizes(1:rank) = dims(1:rank)
            context%symbols(sym)%array_dim_lowers(1:rank) = 1
            temp_assignment%target_index = 0
            temp_assignment%value_index = node%value_index
            temp_assignment%line = node%line
            temp_assignment%column = node%column
            call lower_array_whole_assignment(arena, temp_assignment, sym, &
                                              context, error_msg)
            if (len_trim(error_msg) > 0) return
            call copy_array_elements(context, sym, target_sym, error_msg)
            return
        end if
        call array_expression_static_shape(arena, node%value_index, context, rank, &
                                           extents)
        if (rank > 0) then
            call materialize_array_expression(arena, node%value_index, context, &
                                              sym, error_msg)
            if (len_trim(error_msg) > 0) return
            call copy_array_elements(context, sym, target_sym, error_msg)
            return
        end if
        call unsupported_feature_error('pointer array assignment', node%line, &
            node%column, 'direct LIRIC session assigns to a pointer array only '// &
            'a scalar or an array expression of static shape', error_msg)
    end subroutine lower_pointer_array_whole_assignment

    integer function plain_reshape_source(arena, expr_index, context) result(sym)
        !! The named source array of reshape(source, shape), or 0.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: keyword
        integer :: i, value_index, source_index

        sym = 0
        select type (call_node => arena%entries(expr_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(call_node%name)) return
            if (.not. same_name(call_node%name, 'reshape')) return
            if (.not. allocated(call_node%arg_indices)) return
            if (size(call_node%arg_indices) /= 2) return
            source_index = 0
            do i = 1, 2
                call reshape_keyword_arg(arena, call_node%arg_indices(i), keyword, &
                                         value_index)
                if (keyword == 'order' .or. keyword == 'pad') return
                if (keyword == 'source' .or. (keyword == '' .and. i == 1)) &
                    source_index = value_index
            end do
            if (source_index <= 0) return
            if (.not. is_identifier(arena, source_index)) return
            select type (id => arena%entries(source_index)%node)
            type is (identifier_node)
                sym = find_symbol_compat(context, id%name)
            end select
            if (sym <= 0) return
            if (.not. elemental_storage_ok(context, sym)) sym = 0
        end select
    end function plain_reshape_source

    subroutine copy_array_elements(context, source, target, error_msg)
        !! target = source element by element, converting the element kind.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: source, target
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: count, element, converted
        type(index_loop_t) :: loop

        call array_element_count_i32(context, target, count, error_msg)
        if (len_trim(error_msg) > 0) return
        call begin_index_loop(context, count, loop, error_msg)
        if (len_trim(error_msg) > 0) return
        call load_array_element_at_operand(context, source, loop%index, element, &
                                           error_msg)
        if (len_trim(error_msg) > 0) return
        converted = element
        if (context%symbols(source)%value_kind /= &
            context%symbols(target)%value_kind) then
            call convert_element_kind(context, element, &
                context%symbols(source)%value_kind, &
                context%symbols(target)%value_kind, converted, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        call store_array_element_at_operand(context, target, loop%index, &
                                            converted, error_msg)
        if (len_trim(error_msg) > 0) return
        call end_index_loop(context, loop, error_msg)
    end subroutine copy_array_elements

    module subroutine materialize_runtime_elemental(arena, expr_index, context, &
                                                    symbol_index, handled, &
                                                    error_msg)
        !! An elementwise expression over arrays of run-time shape, evaluated
        !! into a heap temporary of the shape of its first array operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: operands(MAX_ELEMENTAL_OPERANDS)
        integer :: n_operands, rank, d, element_kind
        type(lr_operand_desc_t) :: extents(ARRAY_EXPR_MAX_RANK), total, partial

        symbol_index = 0
        call runtime_elemental_operands(arena, expr_index, context, operands, &
                                        n_operands, handled, error_msg)
        if (.not. handled .or. len_trim(error_msg) > 0) return
        element_kind = array_expression_element_kind(arena, expr_index, context)
        rank = context%symbols(operands(1))%array_rank
        do d = 1, rank
            call symbol_extent_i32(context, operands(1), d, extents(d), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call create_runtime_array_temp(context, element_kind, rank, &
                                       extents(1:rank), symbol_index, error_msg)
        if (len_trim(error_msg) > 0) return
        total = extents(1)
        do d = 2, rank
            partial = total
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, partial, &
                    extents(d), total, error_msg)) return
        end do
        call emit_elemental_loop(arena, expr_index, symbol_index, &
            operands(1:n_operands), total, context, error_msg)
        if (len_trim(error_msg) > 0) return
        call cache_array_expression_symbol(context, expr_index, symbol_index)
    end subroutine materialize_runtime_elemental

    module subroutine runtime_elemental_size(arena, expr_index, dim, context, &
                                             value, handled, error_msg)
        !! SIZE of an elementwise expression of run-time shape: the size of
        !! its first array operand along DIM, or its element count for DIM 0.
        !! The expression itself is not evaluated.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index, dim
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: operands(MAX_ELEMENTAL_OPERANDS), n_operands

        call runtime_elemental_operands(arena, expr_index, context, operands, &
                                        n_operands, handled, error_msg)
        if (.not. handled .or. len_trim(error_msg) > 0) return
        if (dim <= 0) then
            call array_element_count_i32(context, operands(1), value, error_msg)
        else if (dim > context%symbols(operands(1))%array_rank) then
            error_msg = 'size dim out of range for an array expression'
        else
            call symbol_extent_i32(context, operands(1), dim, value, error_msg)
        end if
    end subroutine runtime_elemental_size

    subroutine runtime_elemental_operands(arena, expr_index, context, operands, &
                                          n_operands, handled, error_msg)
        !! Array operands of an elementwise expression the element loop can
        !! evaluate; all share the rank of the first.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: operands(MAX_ELEMENTAL_OPERANDS), n_operands
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: element_bases(MAX_ELEMENTAL_OPERANDS)
        integer :: n_bases, rank, k
        logical :: ok

        handled = .false.
        n_operands = 0
        call set_empty(error_msg)
        if (.not. node_exists(arena, expr_index)) return
        select case (array_expression_element_kind(arena, expr_index, context))
        case (VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
        case default
            return
        end select
        call materialize_elemental_operands(arena, expr_index, .true., context, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        n_bases = 0
        ok = .true.
        call collect_elemental_operands(arena, expr_index, context, &
            operands, n_operands, element_bases, n_bases, ok)
        if (.not. ok .or. n_operands == 0) return
        rank = context%symbols(operands(1))%array_rank
        do k = 1, n_operands
            if (.not. elemental_storage_ok(context, operands(k))) return
            if (context%symbols(operands(k))%array_rank /= rank) return
        end do
        do k = 1, n_bases
            if (any(operands(1:n_operands) == element_bases(k))) return
        end do
        handled = .true.
    end subroutine runtime_elemental_operands

    module subroutine try_lower_elemental_loop(arena, expr_index, target_sym, &
            context, handled, error_msg)
        !! target = expr as one loop over the elements, when expr is an
        !! elementwise expression of whole arrays and scalars.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: operands(MAX_ELEMENTAL_OPERANDS)
        integer :: element_bases(MAX_ELEMENTAL_OPERANDS)
        integer :: n_operands, n_bases, rank, k, d
        logical :: ok, any_runtime, target_is_operand
        type(lr_operand_desc_t) :: extents(ARRAY_EXPR_MAX_RANK), total, partial

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, expr_index)) return
        if (.not. elemental_storage_ok(context, target_sym)) return
        rank = context%symbols(target_sym)%array_rank
        if (context%symbols(target_sym)%is_allocatable .and. rank > 4) return
        ! A bare variable keeps the copy paths, which carry its bounds over.
        if (context%symbols(target_sym)%is_allocatable .and. &
            is_identifier(arena, expr_index)) return

        call materialize_elemental_operands(arena, expr_index, .true., context, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        n_operands = 0
        n_bases = 0
        ok = .true.
        call collect_elemental_operands(arena, expr_index, context, &
            operands, n_operands, element_bases, n_bases, ok)
        if (.not. ok .or. n_operands == 0) return
        any_runtime = is_runtime_shaped(context, target_sym)
        target_is_operand = .false.
        do k = 1, n_operands
            if (.not. elemental_storage_ok(context, operands(k))) return
            if (context%symbols(operands(k))%array_rank /= rank) return
            if (is_runtime_shaped(context, operands(k))) any_runtime = .true.
            if (operands(k) == target_sym) target_is_operand = .true.
        end do
        if (.not. any_runtime) then
            ! Constant shapes take the loop too, so the generated code does
            ! not grow with the element count. Nonconforming constant shapes
            ! are left to the diagnosing path.
            do k = 1, n_operands
                if (any(context%symbols(operands(k))%array_dim_sizes(1:rank) /= &
                        context%symbols(target_sym)%array_dim_sizes(1:rank))) return
                if (context%symbols(operands(k))%array_size /= &
                    context%symbols(target_sym)%array_size) return
            end do
        end if
        ! An element reference into the destination would observe partially
        ! assigned values, and one into a rebound operand would see the
        ! scalar element view instead of the array.
        do k = 1, n_bases
            if (element_bases(k) == target_sym) return
            if (any(operands(1:n_operands) == element_bases(k))) return
        end do

        handled = .true.
        do d = 1, rank
            call symbol_extent_i32(context, operands(1), d, extents(d), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        ! A pointer is never reallocated by assignment; it writes its target.
        if (context%symbols(target_sym)%is_allocatable .and. &
            .not. context%symbols(target_sym)%is_pointer .and. &
            .not. target_is_operand) then
            call reallocate_to_extents(context, target_sym, rank, extents, &
                                       error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        total = extents(1)
        do d = 2, rank
            partial = total
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, partial, &
                    extents(d), total, error_msg)) return
        end do
        call emit_elemental_loop(arena, expr_index, target_sym, &
            operands(1:n_operands), total, context, error_msg)
    end subroutine try_lower_elemental_loop

    recursive subroutine materialize_elemental_operands(arena, node_index, &
                                                        is_root, context, error_msg)
        !! Constructors and sections inside an elementwise expression are not
        !! a function of the current element alone; evaluate each with a
        !! static shape once into a temporary before the loop. The root is
        !! left alone, so a bare constructor still takes its own path.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        logical, intent(in) :: is_root
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: rank, extents(ARRAY_EXPR_MAX_RANK), kind, sym, i, kw_value
        character(len=:), allocatable :: kw_name

        call set_empty(error_msg)
        if (.not. node_exists(arena, node_index)) return
        select type (n => arena%entries(node_index)%node)
        type is (binary_op_node)
            call materialize_elemental_operands(arena, n%left_index, .false., &
                                                context, error_msg)
            if (len_trim(error_msg) > 0) return
            call materialize_elemental_operands(arena, n%right_index, .false., &
                                                context, error_msg)
        type is (call_or_subscript_node)
            if (.not. allocated(n%name)) return
            if (.not. allocated(n%arg_indices)) return
            if (.not. is_root) then
                if (pointer_view(node_index)) return
            end if
            if (n%is_array_access) return
            if (.not. is_elemental_intrinsic_name(n%name)) return
            do i = 1, size(n%arg_indices)
                call reshape_keyword_arg(arena, n%arg_indices(i), kw_name, kw_value)
                if (kw_name == 'kind') cycle
                call materialize_elemental_operands(arena, kw_value, .false., &
                                                    context, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        type is (array_literal_node)
            if (is_root) return
            call materialize_static_operand(node_index)
        type is (array_slice_node)
            if (is_root .or. n%is_character_substring) return
            if (.not. pointer_view(node_index)) &
                call materialize_static_operand(node_index)
        end select

    contains

        logical function pointer_view(index)
            ! A pointer section has run-time extents; its view is the operand.
            integer, intent(in) :: index
            integer :: view

            call pointer_section_view(arena, index, context, view, &
                                      pointer_view, error_msg)
            if (len_trim(error_msg) > 0) pointer_view = .true.
        end function pointer_view

        subroutine materialize_static_operand(index)
            integer, intent(in) :: index

            if (cached_array_expression_symbol(context, index) > 0) return
            call array_expression_static_shape(arena, index, context, rank, &
                                               extents)
            kind = array_expression_element_kind(arena, index, context)
            if (rank < 1) return
            select case (kind)
            case (VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
                call materialize_array_expression(arena, index, context, sym, &
                                                  error_msg)
            end select
        end subroutine materialize_static_operand
    end subroutine materialize_elemental_operands

    module function bound_cached_kind(context, node_index) result(kind)
        !! Element kind of a cached operand while an elemental loop has it
        !! rebound to its current element, 0 otherwise.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: node_index
        integer :: kind
        integer :: sym

        kind = 0
        sym = cached_array_expression_symbol(context, node_index)
        if (sym <= 0) return
        if (context%symbols(sym)%is_array) return
        kind = context%symbols(sym)%value_kind
    end function bound_cached_kind

    module function bound_cached_element(context, node_index, kind, value, &
                                         error_msg) result(found)
        !! Inside an elemental loop a cached operand is rebound to its current
        !! element; scalar lowering then reads that element.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: node_index
        integer, intent(in) :: kind
        type(lr_operand_desc_t), intent(inout) :: value
        character(len=:), allocatable, intent(inout) :: error_msg
        logical :: found
        integer :: sym

        found = .false.
        sym = cached_array_expression_symbol(context, node_index)
        if (sym <= 0) return
        if (context%symbols(sym)%is_array) return
        found = .true.
        if (context%symbols(sym)%value_kind == kind) then
            value = context%symbols(sym)%value
            call set_empty(error_msg)
            return
        end if
        call convert_element_kind(context, context%symbols(sym)%value, &
            context%symbols(sym)%value_kind, kind, value, error_msg)
    end function bound_cached_element

    logical function elemental_storage_ok(context, sym) result(ok)
        !! Element storage this path can address by a zero-based linear index.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: sym
        integer :: vk

        ok = .false.
        if (sym <= 0) return
        associate (s => context%symbols(sym))
            if (.not. is_elementwise_array_operand(context, sym)) return
            if (s%array_rank < 1) return
            if (s%is_assumed_rank .or. s%is_derived) return
            ! A pointer array is addressable here only through its descriptor.
            if (s%is_pointer .and. .not. s%is_allocatable) return
            if (s%has_runtime_element_slots) return
            if (s%array_rank > ARRAY_EXPR_MAX_RANK) return
            vk = s%value_kind
            select case (vk)
            case (VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
                ok = .true.
            end select
            if (vk == VALUE_LOGICAL .and. s%logical_kind_bytes /= 0 .and. &
                s%logical_kind_bytes /= 4) ok = .false.
            if (.not. s%is_allocatable .and. .not. is_runtime_shaped(context, sym) &
                .and. s%array_size <= 0) ok = .false.
        end associate
    end function elemental_storage_ok

    logical function is_runtime_shaped(context, sym) result(runtime)
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: sym

        associate (s => context%symbols(sym))
            runtime = s%is_runtime_array .or. s%has_runtime_descriptor .or. &
                      any(s%has_runtime_dim_size) .or. &
                      (s%is_allocatable .and. s%allocatable_static_size <= 0)
        end associate
    end function is_runtime_shaped

    recursive subroutine collect_elemental_operands(arena, node_index, context, &
            operands, n_operands, element_bases, n_bases, ok)
        !! Record every whole-array variable of an elemental expression. Any
        !! construct whose value is not a function of the current element
        !! alone (sections, constructors, transformational or user calls)
        !! leaves the statement to the other assignment paths.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(inout) :: operands(:), n_operands
        integer, intent(inout) :: element_bases(:), n_bases
        logical, intent(inout) :: ok
        integer :: sym, i, kw_value
        character(len=:), allocatable :: kw_name

        if (.not. ok) return
        if (node_index <= 0) return
        if (.not. node_exists(arena, node_index)) then
            ok = .false.
            return
        end if
        ! A constructor or section evaluated before the loop is an operand
        ! like a named array.
        sym = cached_array_expression_symbol(context, node_index)
        if (sym > 0) then
            if (any(operands(1:n_operands) == sym)) return
            if (n_operands >= size(operands)) then
                ok = .false.
                return
            end if
            n_operands = n_operands + 1
            operands(n_operands) = sym
            return
        end if
        select type (n => arena%entries(node_index)%node)
        type is (literal_node)
            return
        type is (identifier_node)
            sym = resolve_symbol_at_node(context, node_index, n%name)
            if (sym <= 0) then
                ok = .false.
                return
            end if
            if (.not. is_elementwise_array_operand(context, sym)) then
                if (context%symbols(sym)%is_derived .or. &
                    context%symbols(sym)%value_kind == VALUE_CHARACTER) &
                    ok = .false.
                return
            end if
            if (any(operands(1:n_operands) == sym)) return
            if (n_operands >= size(operands)) then
                ok = .false.
                return
            end if
            n_operands = n_operands + 1
            operands(n_operands) = sym
        type is (binary_op_node)
            call collect_elemental_operands(arena, n%left_index, context, &
                operands, n_operands, element_bases, n_bases, ok)
            call collect_elemental_operands(arena, n%right_index, context, &
                operands, n_operands, element_bases, n_bases, ok)
        type is (call_or_subscript_node)
            if (n%base_expr_index > 0 .or. .not. allocated(n%name)) then
                ok = .false.
                return
            end if
            sym = find_symbol_compat(context, n%name)
            if (sym > 0) then
                if (is_elementwise_array_operand(context, sym)) then
                    call collect_element_reference(arena, n, sym, context, &
                        element_bases, n_bases, ok)
                    return
                end if
            end if
            if (n%is_array_access .or. .not. is_elemental_intrinsic_name(n%name)) then
                ok = .false.
                return
            end if
            if (is_contained_logical_function(context, n%name) .or. &
                external_procedure_index(context, n%name) > 0) then
                ok = .false.
                return
            end if
            if (.not. allocated(n%arg_indices)) return
            do i = 1, size(n%arg_indices)
                call reshape_keyword_arg(arena, n%arg_indices(i), kw_name, &
                                         kw_value)
                ! KIND= must stay a constant scalar.
                if (kw_name == 'kind') cycle
                call collect_elemental_operands(arena, kw_value, context, &
                    operands, n_operands, element_bases, n_bases, ok)
            end do
        class default
            ok = .false.
        end select
    end subroutine collect_elemental_operands

    subroutine collect_element_reference(arena, n, sym, context, element_bases, &
                                         n_bases, ok)
        !! a(i, j) with scalar subscripts is one value for every element.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: n
        integer, intent(in) :: sym
        type(lowering_context_t), intent(in) :: context
        integer, intent(inout) :: element_bases(:), n_bases
        logical, intent(inout) :: ok
        integer :: scalar_operands(MAX_ELEMENTAL_OPERANDS), n_scalar, i

        if (.not. allocated(n%arg_indices)) then
            ok = .false.
            return
        end if
        if (size(n%arg_indices) /= context%symbols(sym)%array_rank) then
            ok = .false.
            return
        end if
        n_scalar = 0
        do i = 1, size(n%arg_indices)
            call collect_elemental_operands(arena, n%arg_indices(i), context, &
                scalar_operands, n_scalar, element_bases, n_bases, ok)
            if (.not. ok) return
            if (n_scalar > 0) then
                ok = .false.
                return
            end if
        end do
        if (n_bases >= size(element_bases)) then
            ok = .false.
            return
        end if
        n_bases = n_bases + 1
        element_bases(n_bases) = sym
    end subroutine collect_element_reference

    module function is_elemental_intrinsic_name(name) result(elemental)
        character(len=*), intent(in) :: name
        logical :: elemental

        select case (lowercase_text(trim(name)))
        case ('abs', 'iabs', 'dabs', 'sqrt', 'dsqrt', 'exp', 'dexp', 'log', &
                'dlog', 'alog', 'log10', 'dlog10', 'alog10', 'sin', 'dsin', 'cos', &
                'dcos', 'tan', 'dtan', 'asin', 'dasin', 'acos', 'dacos', 'atan', &
                'datan', 'atan2', 'datan2', 'sinh', 'dsinh', 'cosh', 'dcosh', &
                'tanh', 'dtanh', 'real', 'float', 'sngl', 'dble', 'int', 'ifix', &
                'idint', 'nint', 'idnint', 'anint', 'dnint', 'aint', 'dint', &
                'floor', 'ceiling', 'mod', 'amod', 'dmod', 'modulo', 'min', 'max', &
                'min0', 'max0', 'amin1', 'amax1', 'dmin1', 'dmax1', 'sign', &
                'isign', 'dsign', 'dim', 'idim', 'ddim', 'merge', 'iand', 'ior', &
                'ieor', 'not', 'ishft', 'ibset', 'ibclr', 'btest', 'ibits', &
                'ishftc', 'shiftl', 'shiftr', 'shifta', 'maskl', 'maskr', &
                'popcnt', 'poppar', 'leadz', 'trailz', 'scale', 'fraction', &
                'exponent', 'set_exponent', 'spacing', 'rrspacing', 'nearest', &
                'erf', 'erfc', 'gamma', 'log_gamma', 'hypot', 'bge', 'bgt', &
                'ble', 'blt')
            elemental = .true.
        case default
            elemental = .false.
        end select
    end function is_elemental_intrinsic_name

    subroutine symbol_extent_i32(context, sym, dim, extent, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym, dim
        type(lr_operand_desc_t), intent(out) :: extent
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: n

        call set_empty(error_msg)
        associate (s => context%symbols(sym))
            if (s%is_allocatable) then
                call allocatable_descriptor_extent_i32(context, sym, dim, extent, &
                                                       error_msg)
                return
            end if
            if (s%has_runtime_descriptor .or. s%has_runtime_dim_size(dim)) then
                call read_runtime_dim_extent(context, sym, dim, extent, error_msg)
                return
            end if
            n = s%array_dim_sizes(dim)
            if (s%array_rank == 1) n = s%array_size
        end associate
        extent = i32_immediate(context%session, int(n, c_int64_t))
    end subroutine symbol_extent_i32

    subroutine reallocate_to_extents(context, sym, rank, extents, error_msg)
        !! F2018 10.2.1.3: an unallocated destination, or one whose shape
        !! differs, is (re)allocated to the shape of the expression. A
        !! conforming one keeps its storage, so pointers to it stay valid.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym, rank
        type(lr_operand_desc_t), intent(in) :: extents(:)
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, current, differs
        integer(c_int32_t) :: realloc_block, next_block, done_block
        integer :: d

        descriptor = context%symbols(sym)%allocatable_descriptor_address
        realloc_block = create_liric_block(context%session)
        done_block = create_liric_block(context%session)
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, data_ptr, &
                null_ptr_operand(context), differs, error_msg)) return
        do d = 1, rank
            next_block = create_liric_block(context%session)
            if (.not. emit_liric_condbr(context%session, differs, realloc_block, &
                    next_block, error_msg)) return
            call enter_block(context, next_block, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, sym, d, current, &
                                                   error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, current, &
                    extents(d), differs, error_msg)) return
        end do
        if (.not. emit_liric_condbr(context%session, differs, realloc_block, &
                done_block, error_msg)) return

        call enter_block(context, realloc_block, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        call lower_allocate_i32_extents(extents(1:rank), sym, context, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_br(context%session, done_block, error_msg)) return
        call enter_block(context, done_block, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(sym)%allocatable_static_size = 0
    end subroutine reallocate_to_extents

    subroutine emit_elemental_loop(arena, expr_index, target_sym, operands, total, &
                                   context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index, target_sym
        integer, intent(in) :: operands(:)
        type(lr_operand_desc_t), intent(in) :: total
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: elements(size(operands)), value
        type(symbol_t) :: saved(size(operands))
        type(index_loop_t) :: loop
        integer :: k

        call begin_index_loop(context, total, loop, error_msg)
        if (len_trim(error_msg) > 0) return
        do k = 1, size(operands)
            call load_array_element_at_operand(context, operands(k), loop%index, &
                                               elements(k), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        do k = 1, size(operands)
            saved(k) = context%symbols(operands(k))
            call bind_element_value(context%symbols(operands(k)), saved(k), &
                                    elements(k))
        end do
        call lower_element_value(arena, expr_index, &
            saved_kind(context, target_sym, operands, saved), context, value, &
            error_msg)
        do k = size(operands), 1, -1
            context%symbols(operands(k)) = saved(k)
        end do
        if (len_trim(error_msg) > 0) return
        call store_array_element_at_operand(context, target_sym, loop%index, value, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        call end_index_loop(context, loop, error_msg)
    end subroutine emit_elemental_loop

    module subroutine begin_index_loop(context, count, loop, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: count
        type(index_loop_t), intent(out) :: loop
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: backedge_index, condition
        integer(c_int32_t) :: entry_block, body_block

        entry_block = context%current_block_id
        loop%header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        loop%latch_block = create_liric_block(context%session)
        loop%exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, loop%header_block, error_msg)) &
            return
        call enter_block(context, loop%header_block, error_msg)
        if (len_trim(error_msg) > 0) return
        ! The backedge value is defined in the latch, after this phi; its
        ! register is reserved now. LIRIC never hands out register 0 here.
        loop%index_vreg = reserve_i32_vreg(context%session)
        if (loop%index_vreg == 0_c_int32_t) &
            loop%index_vreg = reserve_i32_vreg(context%session)
        if (loop%index_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a positive backedge vreg'
            return
        end if
        backedge_index = i32_vreg(context%session, loop%index_vreg)
        if (.not. emit_liric_i32_phi(context%session, &
                i32_immediate(context%session, 0_c_int64_t), entry_block, &
                backedge_index, loop%latch_block, loop%index, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, loop%index, &
                count, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                loop%exit_block, error_msg)) return
        call enter_block(context, body_block, error_msg)
    end subroutine begin_index_loop

    module subroutine end_index_loop(context, loop, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(index_loop_t), intent(in) :: loop
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: next_index

        if (.not. emit_liric_br(context%session, loop%latch_block, error_msg)) &
            return
        call enter_block(context, loop%latch_block, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, loop%index, &
                i32_immediate(context%session, 1_c_int64_t), loop%index_vreg, &
                next_index, error_msg)) return
        if (.not. emit_liric_br(context%session, loop%header_block, error_msg)) &
            return
        call enter_block(context, loop%exit_block, error_msg)
    end subroutine end_index_loop

    module subroutine array_element_count_i32(context, sym, count, error_msg)
        !! Element count of an array, from its descriptor when the shape is
        !! fixed at run time and as a constant otherwise.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        type(lr_operand_desc_t), intent(out) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: extent, partial
        integer :: d

        call symbol_extent_i32(context, sym, 1, count, error_msg)
        if (len_trim(error_msg) > 0) return
        do d = 2, context%symbols(sym)%array_rank
            call symbol_extent_i32(context, sym, d, extent, error_msg)
            if (len_trim(error_msg) > 0) return
            partial = count
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, partial, &
                    extent, count, error_msg)) return
        end do
    end subroutine array_element_count_i32

    module subroutine emit_fill_loop(context, target_sym, value, handled, &
                                     error_msg)
        !! Store one scalar value into every element of target_sym.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: target_sym
        type(lr_operand_desc_t), intent(in) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: count
        type(index_loop_t) :: loop

        handled = .false.
        call set_empty(error_msg)
        if (.not. elemental_storage_ok(context, target_sym)) return
        handled = .true.
        call array_element_count_i32(context, target_sym, count, error_msg)
        if (len_trim(error_msg) > 0) return
        call begin_index_loop(context, count, loop, error_msg)
        if (len_trim(error_msg) > 0) return
        call store_array_element_at_operand(context, target_sym, loop%index, &
                                            value, error_msg)
        if (len_trim(error_msg) > 0) return
        call end_index_loop(context, loop, error_msg)
    end subroutine emit_fill_loop

    integer function saved_kind(context, target_sym, operands, saved) result(vk)
        !! The target may itself be a rebound operand, so read its kind from
        !! the saved declaration.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: target_sym
        integer, intent(in) :: operands(:)
        type(symbol_t), intent(in) :: saved(:)
        integer :: k

        vk = context%symbols(target_sym)%value_kind
        do k = 1, size(operands)
            if (operands(k) == target_sym) vk = saved(k)%value_kind
        end do
    end function saved_kind

    subroutine bind_element_value(sym, declared, element)
        type(symbol_t), intent(inout) :: sym
        type(symbol_t), intent(in) :: declared
        type(lr_operand_desc_t), intent(in) :: element

        sym = symbol_t()
        sym%name = declared%name
        sym%value_kind = declared%value_kind
        sym%logical_kind_bytes = declared%logical_kind_bytes
        sym%value = element
        sym%is_parameter = .true.
        sym%is_statement_function_argument = .true.
    end subroutine bind_element_value

    subroutine lower_element_value(arena, expr_index, vk, context, value, error_msg)
        !! Intrinsic assignment conversion (F2018 10.2.1.3, table 10.8): an
        !! integer destination truncates a real value toward zero.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index, vk
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: real_value, wide_value, own_value
        integer :: real_kind, own_kind

        own_kind = expression_value_kind(arena, expr_index, context, 0)
        if (is_numeric_kind(own_kind) .and. is_numeric_kind(vk) .and. &
            own_kind /= vk .and. is_identifier(arena, expr_index)) then
            call lower_expression_by_kind(arena, expr_index, context, own_kind, &
                                          own_value, error_msg)
            if (len_trim(error_msg) > 0) return
            call convert_element_kind(context, own_value, own_kind, vk, value, &
                                      error_msg)
            return
        end if
        real_kind = SCALAR_REAL_NONE
        if (vk == VALUE_I32 .or. vk == VALUE_I64) &
            real_kind = scalar_real_expr_kind(arena, expr_index, context)
        if (real_kind == SCALAR_REAL_NONE) then
            call lower_expression_by_kind(arena, expr_index, context, vk, value, &
                                          error_msg)
            return
        end if
        if (real_kind == VALUE_F64) then
            call lower_f64_expression(arena, expr_index, context, wide_value, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call lower_f32_expression(arena, expr_index, context, real_value, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_f32_to_f64(context%session, real_value, &
                    wide_value, error_msg)) return
        end if
        if (vk == VALUE_I64) then
            if (.not. emit_liric_f64_to_i64(context%session, wide_value, value, &
                    error_msg)) return
        else
            if (.not. emit_liric_f64_to_i32(context%session, wide_value, value, &
                    error_msg)) return
        end if
        call set_empty(error_msg)
    end subroutine lower_element_value

    logical function is_numeric_kind(kind) result(numeric)
        integer, intent(in) :: kind

        numeric = kind == VALUE_I32 .or. kind == VALUE_F32 .or. kind == VALUE_F64
    end function is_numeric_kind

    subroutine enter_block(context, block_id, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer(c_int32_t), intent(in) :: block_id
        character(len=:), allocatable, intent(out) :: error_msg

        if (.not. set_liric_block(context%session, block_id, error_msg)) return
        context%current_block_id = block_id
        context%current_block_terminated = .false.
        call set_empty(error_msg)
    end subroutine enter_block

end submodule runtime_elemental
