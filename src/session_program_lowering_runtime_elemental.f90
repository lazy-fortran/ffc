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
        type(lr_operand_desc_t) :: value, scalar
        type(assignment_node) :: temp_assignment
        integer :: sym, vk, rank
        integer :: dims(ARRAY_MAX_RANK), extents(ARRAY_EXPR_MAX_RANK)
        logical :: handled
        character(len=:), allocatable :: base_name

        call set_empty(error_msg)
        if (is_scalar_broadcast_rhs(arena, node%value_index, context)) then
            vk = expression_value_kind(arena, node%value_index, context, &
                                       context%symbols(target_sym)%value_kind)
            call lower_expression_by_kind(arena, node%value_index, context, vk, &
                                          scalar, error_msg)
            if (len_trim(error_msg) > 0) return
            value = scalar
            if (vk /= context%symbols(target_sym)%value_kind) then
                call convert_element_kind(context, scalar, vk, &
                    context%symbols(target_sym)%value_kind, value, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            call emit_fill_loop(context, target_sym, value, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
        else
            call target_base_name(arena, node%target_index, base_name)
            if (len(base_name) > 0) then
                if (expression_mentions_name(arena, node%value_index, &
                                             base_name)) then
                    ! A section of the target array on the right is read
                    ! before any element of the left is written.
                    call array_expression_static_shape(arena, node%value_index, &
                                                       context, rank, extents)
                    if (rank > 0) then
                        call materialize_array_expression(arena, &
                            node%value_index, context, sym, error_msg)
                    else
                        call materialize_runtime_elemental(arena, &
                            node%value_index, context, sym, handled, error_msg)
                        if (len_trim(error_msg) == 0 .and. .not. handled) &
                            sym = 0
                    end if
                    if (len_trim(error_msg) > 0) return
                    if (sym > 0) then
                        call copy_array_elements(context, sym, target_sym, &
                                                 error_msg)
                        return
                    end if
                end if
            end if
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

    module subroutine materialize_reshape(arena, expr_index, context, &
                                          symbol_index, handled, error_msg)
        !! RESHAPE(source, shape) without ORDER and PAD keeps the source's
        !! element order: a linear copy into a temporary of the new shape.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: keyword
        integer :: i, value_index, source_index, source_sym, rank, kind
        integer :: extents(ARRAY_EXPR_MAX_RANK)

        handled = .false.
        symbol_index = 0
        call set_empty(error_msg)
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
        class default
            return
        end select
        if (source_index <= 0) return
        call array_expression_static_shape(arena, expr_index, context, rank, &
                                           extents)
        if (rank < 1) return
        kind = array_expression_element_kind(arena, source_index, context)
        select case (kind)
        case (VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
        case default
            return
        end select
        call materialize_array_value(arena, source_index, context, source_sym, &
                                     error_msg)
        if (len_trim(error_msg) > 0) return
        handled = .true.
        call create_array_expression_temp(context, kind, &
            product(extents(1:rank)), 0, symbol_index, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%array_rank = rank
        context%symbols(symbol_index)%array_dim_sizes(1:rank) = extents(1:rank)
        context%symbols(symbol_index)%array_dim_lowers(1:rank) = 1
        call copy_array_elements(context, source_sym, symbol_index, error_msg)
        if (len_trim(error_msg) > 0) return
        call cache_array_expression_symbol(context, expr_index, symbol_index)
    end subroutine materialize_reshape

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

    module subroutine materialize_array_value(arena, expr_index, context, &
                                              symbol_index, error_msg)
        !! Evaluate an array-valued right-hand side into a temporary: an
        !! expression of static shape, an array intrinsic such as RESHAPE, or
        !! an elementwise expression shaped at run time.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(assignment_node) :: temp_assignment
        integer :: rank, vk, extents(ARRAY_EXPR_MAX_RANK), dims(ARRAY_MAX_RANK)
        logical :: handled

        symbol_index = cached_array_expression_symbol(context, expr_index)
        if (symbol_index > 0) then
            call set_empty(error_msg)
            return
        end if
        if (is_alloc_array_result_call(arena, expr_index, context)) then
            call materialize_alloc_result_call(arena, expr_index, context, &
                                               symbol_index, error_msg)
            return
        end if
        call array_expression_static_shape(arena, expr_index, context, rank, &
                                           extents)
        if (rank > 0 .or. is_general_section(arena, expr_index, context)) then
            call materialize_array_expression(arena, expr_index, context, &
                                              symbol_index, error_msg)
            return
        end if
        call array_intrinsic_result_shape(arena, expr_index, context, vk, rank, &
                                          dims)
        if (rank > 0) then
            call create_array_expression_temp(context, vk, product(dims(1:rank)), &
                                              0, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(symbol_index)%array_rank = rank
            context%symbols(symbol_index)%array_dim_sizes(1:rank) = dims(1:rank)
            context%symbols(symbol_index)%array_dim_lowers(1:rank) = 1
            temp_assignment%target_index = 0
            temp_assignment%value_index = expr_index
            temp_assignment%line = get_node_line(arena, expr_index)
            temp_assignment%column = get_node_column(arena, expr_index)
            call lower_array_whole_assignment(arena, temp_assignment, &
                                              symbol_index, context, error_msg)
            return
        end if
        call materialize_runtime_elemental(arena, expr_index, context, &
                                           symbol_index, handled, error_msg)
        if (len_trim(error_msg) == 0 .and. .not. handled) &
            call unsupported_feature_error('array expression', &
                get_node_line(arena, expr_index), &
                get_node_column(arena, expr_index), &
                'direct LIRIC session cannot evaluate this array expression', &
                error_msg)
    end subroutine materialize_array_value

    subroutine materialize_alloc_result_call(arena, expr_index, context, &
                                             symbol_index, error_msg)
        !! f(...) returning an allocatable array: assign it to a temporary
        !! allocatable that is freed when the statement ends.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=64) :: temp_name
        type(lr_operand_desc_t) :: data_ptr
        integer :: n, kind, rank
        logical :: is_alloc

        symbol_index = 0
        call set_empty(error_msg)
        kind = 0
        rank = 0
        select type (call => arena%entries(expr_index)%node)
        type is (call_or_subscript_node)
            do n = 1, arena%size
                if (.not. node_exists(arena, n)) cycle
                select type (fn => arena%entries(n)%node)
                type is (function_def_node)
                    if (.not. allocated(fn%name)) cycle
                    if (.not. same_name(fn%name, call%name)) cycle
                    call alloc_array_result_info(fn, context, is_alloc, kind, rank)
                    exit
                end select
            end do
        end select
        if (kind == 0 .or. rank < 1) then
            call unsupported_feature_error('array expression', &
                get_node_line(arena, expr_index), &
                get_node_column(arena, expr_index), &
                'direct LIRIC session cannot evaluate this array function '// &
                'result', error_msg)
            return
        end if
        write (temp_name, '("__ffc.array.result.",I0)') context%symbol_count + 1
        call declare_allocatable(context, trim(temp_name), rank, kind, error_msg)
        if (len_trim(error_msg) > 0) return
        symbol_index = find_symbol_compat(context, trim(temp_name))
        call lower_alloc_array_result_assignment(arena, expr_index, symbol_index, &
                                                 context, error_msg)
        if (len_trim(error_msg) > 0) return
        ! The temporary's shape is the one its descriptor received.
        context%symbols(symbol_index)%allocatable_static_size = 0
        if (.not. emit_ptr_load(context%session, &
                context%symbols(symbol_index)%allocatable_descriptor_address, &
                data_ptr, error_msg)) return
        call register_array_temp(context, data_ptr)
        call cache_array_expression_symbol(context, expr_index, symbol_index)
    end subroutine materialize_alloc_result_call

    recursive logical function expression_mentions_name(arena, index, name) &
            result(found)
        !! True when the expression names the variable anywhere.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: index
        character(len=*), intent(in) :: name
        integer, allocatable :: children(:)
        integer :: k

        found = .false.
        if (.not. node_exists(arena, index)) return
        select type (n => arena%entries(index)%node)
        type is (identifier_node)
            if (allocated(n%name)) found = same_name(n%name, name)
            return
        type is (call_or_subscript_node)
            if (allocated(n%name)) found = same_name(n%name, name)
            if (found) return
        end select
        children = arena%get_children(index)
        do k = 1, size(children)
            found = expression_mentions_name(arena, children(k), name)
            if (found) return
        end do
    end function expression_mentions_name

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
        ! A bare call with an allocatable array result is its own temporary.
        if (is_alloc_array_result_call(arena, expr_index, context)) then
            call materialize_alloc_result_call(arena, expr_index, context, &
                                               symbol_index, error_msg)
            handled = len_trim(error_msg) == 0
            return
        end if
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
        call materialize_elemental_operands(arena, expr_index, .true., context, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        ! Operand temporaries, such as an array function result, now carry
        ! their element kinds.
        select case (array_expression_element_kind(arena, expr_index, context))
        case (VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
        case default
            return
        end select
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
        integer :: n_operands, n_bases, rank, k, d, sym
        logical :: ok, any_runtime, target_is_operand
        type(lr_operand_desc_t) :: extents(ARRAY_EXPR_MAX_RANK), total, partial

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, expr_index)) return
        if (.not. elemental_storage_ok(context, target_sym)) return
        rank = context%symbols(target_sym)%array_rank
        ! a = f(...) for a nonallocatable a and a function with an allocatable
        ! array result: copy the evaluated result.
        if (.not. context%symbols(target_sym)%is_allocatable .and. &
            is_alloc_array_result_call(arena, expr_index, context)) then
            call materialize_array_value(arena, expr_index, context, sym, &
                                         error_msg)
            if (len_trim(error_msg) > 0) return
            handled = .true.
            call copy_array_elements(context, sym, target_sym, error_msg)
            return
        end if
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
        if (any(element_bases(1:n_bases) == target_sym) .or. &
            any([(any(operands(1:n_operands) == element_bases(k)), &
                  k = 1, n_bases)])) then
            call hoist_element_references(arena, expr_index, &
                [operands(1:n_operands), target_sym], context, error_msg)
            if (len_trim(error_msg) > 0) return
            n_operands = 0
            n_bases = 0
            call collect_elemental_operands(arena, expr_index, context, &
                operands, n_operands, element_bases, n_bases, ok)
            if (.not. ok .or. n_operands == 0) return
        end if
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
        ! An element reference into a rebound operand would see the scalar
        ! element view instead of the array.
        do k = 1, n_bases
            if (any(operands(1:n_operands) == element_bases(k))) return
        end do
        ! An element reference into the destination would observe partially
        ! assigned values: evaluate into a temporary, then copy.
        if (any(element_bases(1:n_bases) == target_sym)) then
            ! An allocatable target may need reallocation to the new shape.
            if (context%symbols(target_sym)%is_allocatable) return
            call materialize_array_value(arena, expr_index, context, sym, error_msg)
            if (len_trim(error_msg) > 0) return
            handled = .true.
            call copy_array_elements(context, sym, target_sym, error_msg)
            return
        end if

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
            call check_operands_conform(arena, n, context, error_msg)
            if (len_trim(error_msg) > 0) return
            call materialize_elemental_operands(arena, n%left_index, .false., &
                                                context, error_msg)
            if (len_trim(error_msg) > 0) return
            call materialize_elemental_operands(arena, n%right_index, .false., &
                                                context, error_msg)
        type is (call_or_subscript_node)
            if (.not. allocated(n%name)) return
            ! A function with an allocatable array result, called with or
            ! without arguments, is evaluated once like a constructor.
            if (.not. is_root .and. .not. n%is_array_access) then
                if (is_alloc_array_result_call(arena, node_index, context)) then
                    call materialize_array_value(arena, node_index, context, sym, &
                                                 error_msg)
                    return
                end if
            end if
            if (.not. allocated(n%arg_indices)) return
            if (.not. is_root) then
                if (pointer_view(node_index)) return
            end if
            if (n%is_array_access) then
                if (is_general_section(arena, node_index, context) .or. &
                    is_fixed_rank1_vector_gather_candidate(arena, node_index, &
                                                           context)) then
                    call materialize_array_expression(arena, node_index, &
                                                      context, sym, error_msg)
                    return
                end if
                ! Vector subscripts are operands; the reference itself is
                ! evaluated per element.
                do i = 1, size(n%arg_indices)
                    call materialize_elemental_operands(arena, n%arg_indices(i), &
                                                        .false., context, error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
                return
            end if
            if (.not. is_elemental_intrinsic_name(n%name)) then
                ! An array-valued call of static shape, such as RESHAPE, is
                ! evaluated once like a constructor.
                if (.not. is_root .and. same_name(n%name, 'reshape')) &
                    call materialize_static_operand(node_index)
                return
            end if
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
            if (n%is_character_substring) return
            if (is_general_section(arena, node_index, context)) then
                call materialize_general_section(arena, node_index, context, sym, &
                                                 error_msg)
                return
            end if
            if (is_root) return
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

    subroutine check_operands_conform(arena, op, context, error_msg)
        !! Array operands of an elemental operator must have the same shape
        !! (F2023 10.1.5); shapes known at compile time are checked here.
        type(ast_arena_t), intent(in) :: arena
        type(binary_op_node), intent(in) :: op
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: left_rank, right_rank
        integer :: left(ARRAY_EXPR_MAX_RANK), right(ARRAY_EXPR_MAX_RANK)
        character(len=64) :: location

        call set_empty(error_msg)
        if (op%left_index <= 0) return
        call compile_time_shape(arena, op%left_index, context, left_rank, left)
        if (left_rank < 1) return
        call compile_time_shape(arena, op%right_index, context, right_rank, right)
        if (right_rank < 1) return
        if (left_rank == right_rank) then
            if (all(left(1:left_rank) == right(1:right_rank))) return
        end if
        write (location, '(" at line ",I0,", column ",I0)') op%line, op%column
        error_msg = 'operands of '//trim(op%operator)//' are not conformable'// &
            trim(location)
    end subroutine check_operands_conform

    subroutine compile_time_shape(arena, index, context, rank, extents)
        !! Static shape, extended to sections whose bounds differ by a
        !! constant, such as a(n+1:n+5).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: rank, extents(ARRAY_EXPR_MAX_RANK)
        integer :: d, extent

        call array_expression_static_shape(arena, index, context, rank, extents)
        if (rank > 0) return
        if (.not. node_exists(arena, index)) return
        select type (n => arena%entries(index)%node)
        type is (array_slice_node)
            if (n%is_character_substring) return
            do d = 1, n%num_dimensions
                if (.not. node_exists(arena, n%bounds_indices(d))) then
                    rank = 0
                    return
                end if
                select type (b => arena%entries(n%bounds_indices(d))%node)
                type is (range_expression_node)
                    extent = symbolic_extent(b)
                    if (extent < 0 .or. rank >= ARRAY_EXPR_MAX_RANK) then
                        rank = 0
                        return
                    end if
                    rank = rank + 1
                    extents(rank) = extent
                end select
            end do
        end select

    contains

        integer function symbolic_extent(range) result(extent)
            ! Extent of lo:hi[:s] when hi - lo folds to a constant; -1 if not.
            type(range_expression_node), intent(in) :: range
            integer(c_int64_t) :: lo_offset, hi_offset, stride
            character(len=:), allocatable :: lo_name, hi_name, err

            extent = -1
            if (range%start_index <= 0 .or. range%end_index <= 0) return
            stride = 1
            if (range%stride_index > 0) then
                call eval_i32_constant(arena, range%stride_index, context, &
                                       stride, err)
                if (len_trim(err) > 0 .or. stride == 0) return
            end if
            call split_offset(range%start_index, lo_name, lo_offset)
            call split_offset(range%end_index, hi_name, hi_offset)
            if (len(lo_name) == 0 .or. .not. same_name(lo_name, hi_name)) return
            extent = int(max(0_c_int64_t, (hi_offset - lo_offset + stride)/stride))
        end function symbolic_extent

        subroutine split_offset(expr, name, offset)
            ! expr as name + offset, for a name or a name plus or minus a
            ! constant; name is empty otherwise.
            integer, intent(in) :: expr
            character(len=:), allocatable, intent(out) :: name
            integer(c_int64_t), intent(out) :: offset
            character(len=:), allocatable :: err

            name = ''
            offset = 0
            if (is_identifier(arena, expr)) then
                call get_identifier_name(arena, expr, name, err)
                if (len_trim(err) > 0) name = ''
                return
            end if
            select type (e => arena%entries(expr)%node)
            type is (binary_op_node)
                if (trim(e%operator) /= '+' .and. trim(e%operator) /= '-') return
                if (.not. is_identifier(arena, e%left_index)) return
                call eval_i32_constant(arena, e%right_index, context, offset, err)
                if (len_trim(err) > 0) return
                if (trim(e%operator) == '-') offset = -offset
                call get_identifier_name(arena, e%left_index, name, err)
                if (len_trim(err) > 0) name = ''
            end select
        end subroutine split_offset
    end subroutine compile_time_shape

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
            ! A hoisted element reference is one value for every element.
            if (.not. context%symbols(sym)%is_array) return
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
                        operands, n_operands, element_bases, n_bases, ok)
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

    recursive subroutine hoist_element_references(arena, node_index, arrays, &
                                                  context, error_msg)
        !! a(i, j) with scalar subscripts into an array the loop rebinds or
        !! writes is the same value for every element: evaluate it once before
        !! the loop, which is also the value before the assignment.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        integer, intent(in) :: arrays(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(symbol_t) :: declared
        integer :: sym, i, temp, kw_value
        character(len=:), allocatable :: kw_name

        call set_empty(error_msg)
        if (.not. node_exists(arena, node_index)) return
        if (cached_array_expression_symbol(context, node_index) > 0) return
        select type (n => arena%entries(node_index)%node)
        type is (binary_op_node)
            call hoist_element_references(arena, n%left_index, arrays, context, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call hoist_element_references(arena, n%right_index, arrays, context, &
                                          error_msg)
        type is (call_or_subscript_node)
            if (.not. allocated(n%name) .or. .not. allocated(n%arg_indices)) return
            sym = find_symbol_compat(context, n%name)
            if (sym > 0) then
                if (any(arrays == sym) .and. &
                    is_scalar_broadcast_rhs(arena, node_index, context)) then
                    call lower_expression_by_kind(arena, node_index, context, &
                        context%symbols(sym)%value_kind, value, error_msg)
                    if (len_trim(error_msg) > 0) return
                    call create_array_expression_temp(context, &
                        context%symbols(sym)%value_kind, 1, 0, temp, error_msg)
                    if (len_trim(error_msg) > 0) return
                    declared = context%symbols(temp)
                    call bind_element_value(context%symbols(temp), declared, value)
                    call cache_array_expression_symbol(context, node_index, temp)
                    return
                end if
                if (is_elementwise_array_operand(context, sym)) return
            end if
            do i = 1, size(n%arg_indices)
                call reshape_keyword_arg(arena, n%arg_indices(i), kw_name, kw_value)
                call hoist_element_references(arena, kw_value, arrays, context, &
                                              error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        end select
    end subroutine hoist_element_references

    subroutine collect_element_reference(arena, n, sym, context, operands, &
                                         n_operands, element_bases, n_bases, ok)
        !! a(i, j) with scalar subscripts is one value for every element. One
        !! subscript may be a vector whose current element selects a(v(k), j).
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: n
        integer, intent(in) :: sym
        type(lowering_context_t), intent(in) :: context
        integer, intent(inout) :: operands(:), n_operands
        integer, intent(inout) :: element_bases(:), n_bases
        logical, intent(inout) :: ok
        integer :: subscript_operands(MAX_ELEMENTAL_OPERANDS), n_subscript, i
        integer :: n_vectors, k

        if (.not. allocated(n%arg_indices)) then
            ok = .false.
            return
        end if
        if (size(n%arg_indices) /= context%symbols(sym)%array_rank) then
            ok = .false.
            return
        end if
        n_vectors = 0
        do i = 1, size(n%arg_indices)
            n_subscript = 0
            call collect_elemental_operands(arena, n%arg_indices(i), context, &
                subscript_operands, n_subscript, element_bases, n_bases, ok)
            if (.not. ok) return
            if (n_subscript == 0) cycle
            ! Two vector subscripts select an outer product, not a zip.
            n_vectors = n_vectors + 1
            if (n_vectors > 1) then
                ok = .false.
                return
            end if
            do k = 1, n_subscript
                if (any(operands(1:n_operands) == subscript_operands(k))) cycle
                if (n_operands >= size(operands)) then
                    ok = .false.
                    return
                end if
                n_operands = n_operands + 1
                operands(n_operands) = subscript_operands(k)
            end do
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

    module subroutine lower_vector_target_assignment(arena, node, target, &
                                                     context, handled, error_msg)
        !! a(..., v, ...) = rhs with one vector subscript: one loop over v that
        !! stores rhs(k) into a(..., v(k), ...). A non-scalar rhs is evaluated
        !! into a temporary first, so it never observes the partial update.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(call_or_subscript_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: operands(MAX_ELEMENTAL_OPERANDS), n_operands
        integer :: element_bases(MAX_ELEMENTAL_OPERANDS), n_bases
        integer :: target_sym, rhs_sym
        integer :: k, vk
        logical :: ok
        type(lr_operand_desc_t) :: total, elements(MAX_ELEMENTAL_OPERANDS)
        type(lr_operand_desc_t) :: value, linear
        type(symbol_t) :: saved(MAX_ELEMENTAL_OPERANDS)
        type(index_loop_t) :: loop

        handled = .false.
        call check_vector_assignment(arena, node, context, error_msg)
        if (len_trim(error_msg) > 0) return
        if (is_general_section(arena, node%target_index, context)) then
            handled = .true.
            call lower_general_section_assignment(arena, node, context, error_msg)
            return
        end if
        if (.not. allocated(target%name) .or. target%base_expr_index > 0) return
        target_sym = find_symbol_compat(context, target%name)
        if (target_sym <= 0) return
        if (.not. elemental_storage_ok(context, target_sym)) return
        vk = context%symbols(target_sym)%value_kind
        do k = 1, size(target%arg_indices)
            call materialize_elemental_operands(arena, target%arg_indices(k), &
                                                .false., context, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        n_operands = 0
        n_bases = 0
        ok = .true.
        call collect_element_reference(arena, target, target_sym, context, &
            operands, n_operands, element_bases, n_bases, ok)
        if (.not. ok .or. n_operands == 0) return
        do k = 1, n_operands
            if (.not. elemental_storage_ok(context, operands(k))) return
            if (context%symbols(operands(k))%array_rank /= 1) return
        end do
        ! An element reference into a rebound operand would see its scalar
        ! element view.
        do k = 1, n_bases
            if (any(operands(1:n_operands) == element_bases(k))) return
        end do
        if (.not. is_scalar_broadcast_rhs(arena, node%value_index, context)) then
            call materialize_array_value(arena, node%value_index, context, &
                                         rhs_sym, error_msg)
            if (len_trim(error_msg) > 0) return
            if (context%symbols(rhs_sym)%array_rank /= 1) return
            if (n_operands >= size(operands)) return
            n_operands = n_operands + 1
            operands(n_operands) = rhs_sym
        end if

        handled = .true.
        call array_element_count_i32(context, operands(1), total, error_msg)
        if (len_trim(error_msg) > 0) return
        call begin_index_loop(context, total, loop, error_msg)
        if (len_trim(error_msg) > 0) return
        do k = 1, n_operands
            call load_array_element_at_operand(context, operands(k), loop%index, &
                                               elements(k), error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        do k = 1, n_operands
            saved(k) = context%symbols(operands(k))
            call bind_element_value(context%symbols(operands(k)), saved(k), &
                                    elements(k))
        end do
        call lower_element_value(arena, node%value_index, vk, context, value, &
                                 error_msg)
        if (len_trim(error_msg) == 0) &
            call lower_array_element_linear_index(arena, target, context, &
                target_sym, linear, error_msg, 'vector subscript assignment')
        do k = n_operands, 1, -1
            context%symbols(operands(k)) = saved(k)
        end do
        if (len_trim(error_msg) > 0) return
        call store_array_element_at_operand(context, target_sym, linear, value, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        call end_index_loop(context, loop, error_msg)
    end subroutine lower_vector_target_assignment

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
