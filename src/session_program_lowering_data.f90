submodule (session_program_lowering_impl) session_program_lowering_data
    !! `session_program_lowering_data` procedures, moved out of `session_program_lowering_data.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine flush_data_statements(arena, body_indices, context, error_msg, &
                                      zero_fill)
        !! Apply every DATA statement in the body, in textual order, as program
        !! initialisation. Called once at the specification/execution boundary so
        !! DATA values precede execution regardless of textual position. This is
        !! the main program's scope and runs exactly once per program, so the
        !! whole-array zero-fill it owes to F2018 8.5.16 (#2349) is emitted
        !! here; subprogram DATA replays through lower_statement per invocation
        !! and must not re-zero (static subprogram locals are #466 territory).
        !! zero_fill gates the memset; every current caller passes .true.
        !! because every flush runs ahead of the unit's executable statements.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: body_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in) :: zero_fill
        integer :: i, oi
        integer, allocatable :: seen(:)
        integer :: seen_n, seen_cap, s
        logical :: do_fill

        call set_empty(error_msg)
        seen_n = 0
        seen_cap = 64
        allocate (seen(seen_cap))
        do_fill = zero_fill
        do i = 1, size(body_indices)
            if (.not. is_data_statement_at(arena, body_indices(i))) cycle
            select type (node => arena%entries(body_indices(i))%node)
            type is (data_statement_node)
                ! Zero-fill each distinct eligible numeric array once, before
                ! any of this statement's element stores land (#2349). The seen
                ! list persists across all DATA statements of this flush so a
                ! second statement on the same array never erases the first.
                if (do_fill .and. allocated(node%object_indices)) then
                    do oi = 1, size(node%object_indices)
                        s = data_object_array_base_sym(arena, &
                            node%object_indices(oi), context)
                        if (s <= 0) cycle
                        if (seen_n > 0) then
                            if (any(seen(1:seen_n) == s)) cycle
                        end if
                        if (seen_n >= seen_cap) then
                            ! Grow rather than refuse. F2018 8.5.16 sets no
                            ! limit on the number of DATA objects, so a fixed
                            ! cap rejected valid programs: 64 distinct arrays
                            ! compiled and 65 did not, while gfortran accepted
                            ! both. A fixed 64 was added only to bound a fixed
                            ! array, so bounding it at another constant would
                            ! reproduce the same defect one level up.
                            call grow_seen_list(arena, body_indices(i), seen, &
                                                seen_cap, error_msg)
                            if (len_trim(error_msg) > 0) return
                        end if
                        call zero_fill_data_array_once(context, s, error_msg)
                        if (len_trim(error_msg) > 0) return
                        seen_n = seen_n + 1
                        seen(seen_n) = s
                    end do
                end if
                call lower_data_statement(arena, node, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end select
        end do
    end subroutine flush_data_statements

    subroutine grow_seen_list(arena, node_idx, seen, cap, error_msg)
        ! Double the seen list, preserving what is already recorded. Used when
        ! a unit has more distinct DATA arrays than the current capacity.
        ! Carries the DATA statement position so a failure names where, rather
        ! than surfacing at file:1:1 as a bare string does.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_idx
        integer, allocatable, intent(inout) :: seen(:)
        integer, intent(inout) :: cap
        character(len=:), allocatable, intent(out) :: error_msg

        integer, allocatable :: bigger(:)
        integer :: new_cap, status
        character(len=32) :: count_text
        character(len=64) :: location

        call set_empty(error_msg)
        write (location, '(" at line ",I0,", column ",I0)') &
            get_node_line(arena, node_idx), get_node_column(arena, node_idx)
        new_cap = cap * 2
        allocate (bigger(new_cap), stat=status)
        if (status /= 0) then
            write (count_text, '(I0)') new_cap
            error_msg = 'DATA zero-fill seen list could not grow to '// &
                trim(count_text)//' entries'//trim(location)
            return
        end if
        bigger(1:cap) = seen(1:cap)
        call move_alloc(bigger, seen)
        cap = new_cap
    end subroutine grow_seen_list

    logical function is_data_statement_at(arena, idx)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        is_data_statement_at = .false.
        if (.not. node_exists(arena, idx)) return
        select type (node => arena%entries(idx)%node)
        type is (data_statement_node)
            is_data_statement_at = .true.
        end select
    end function is_data_statement_at

    logical function is_suppressed_assignment_at(arena, idx)
        !! A hidden DATA-expansion assignment (suppress_codegen=.true.). FortFront
        !! emits these at the statement's textual position; ffc applies DATA via
        !! flush_data_statements instead, so they are skipped during the walk.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        is_suppressed_assignment_at = .false.
        if (.not. node_exists(arena, idx)) return
        select type (node => arena%entries(idx)%node)
        type is (assignment_node)
            is_suppressed_assignment_at = node%suppress_codegen
        end select
    end function is_suppressed_assignment_at

    logical function is_specification_statement_at(arena, idx)
        !! Specification-class statements precede execution and so do not force
        !! the deferred DATA flush. They must all be lowered (defining symbols)
        !! before DATA initialisers run; the flush fires only when the first
        !! executable statement appears.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=:), allocatable :: t

        is_specification_statement_at = .false.
        if (.not. node_exists(arena, idx)) return
        t = get_node_type_at(arena, idx)
        select case (t)
        case ('declaration', 'declaration_node', &
              'parameter_declaration', 'parameter_declaration_node', &
              'data_statement', 'data_statement_node', &
              'implicit_statement', 'implicit_statement_node', &
              'use_statement', 'use_statement_node', &
              'include_statement', 'include_statement_node', &
              'derived_type', 'derived_type_node', &
              'interface_block', 'interface_block_node', &
              'visibility_statement', 'visibility_statement_node')
            is_specification_statement_at = .true.
        end select
    end function is_specification_statement_at

    subroutine lower_data_statement(arena, node, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(data_value_cursor_t) :: cursor
        integer :: oi

        call set_empty(error_msg)
        if (.not. allocated(node%object_indices) .or. &
            .not. allocated(node%value_indices)) return
        cursor%vpos = 0
        do oi = 1, size(node%object_indices)
            call lower_data_object(arena, node, node%object_indices(oi), &
                                   cursor, context, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine lower_data_statement

    recursive integer function data_object_array_base_sym(arena, obj_index, &
                                                           context) result(sym)
        !! Base array symbol index for a DATA object designator, descending
        !! through implied-do objects and array sections to the named array.
        !! Returns 0 when the object does not name a resolvable array symbol.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: obj_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable :: name
        character(len=:), allocatable :: err
        integer :: j

        sym = 0
        if (.not. node_exists(arena, obj_index)) return
        select type (node => arena%entries(obj_index)%node)
        type is (io_implied_do_node)
            if (allocated(node%object_indices)) then
                do j = 1, size(node%object_indices)
                    sym = data_object_array_base_sym(arena, node%object_indices(j), &
                                                    context)
                    if (sym > 0) return
                end do
            end if
        type is (array_slice_node)
            call identifier_name(arena, node%array_index, name, err)
            if (len_trim(err) == 0) sym = find_symbol_compat(context, name)
        type is (call_or_subscript_node)
            sym = find_symbol_compat(context, node%name)
        type is (identifier_node)
            if (allocated(node%name)) sym = find_symbol_compat(context, node%name)
        end select
    end function data_object_array_base_sym

    subroutine zero_fill_data_array_once(context, sym, error_msg)
        !! Any DATA initialization of an array gives the whole object the
        !! default initial value for its type (zero for numeric), so elements
        !! the DATA list omits must read as zero, not stack garbage (#2349).
        !! Zero-fill the fixed contiguous numeric array's storage once, before
        !! any DATA element store lands in it. Non-contiguous, allocatable,
        !! COMMON, statically pre-initialized, derived, character, and complex
        !! arrays keep their existing paths.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(3), unused
        integer :: vk
        integer(c_int64_t) :: bytes, elem

        call set_empty(error_msg)
        if (sym <= 0) return
        if (.not. context%symbols(sym)%is_array) return
        if (context%symbols(sym)%is_allocatable) return
        if (context%symbols(sym)%is_derived) return
        if (context%symbols(sym)%is_common_bound) return
        if (context%symbols(sym)%is_static_data_initialized) return
        if (context%symbols(sym)%element_address%kind /= LR_OP_KIND_VREG) return
        if (context%symbols(sym)%array_size <= 0) return
        ! Once-per-program guard lives in flush_data_statements' seen list;
        ! this routine itself does not mutate symbol state (E: subprogram
        ! replays must never re-zero, and main's flush runs once per unit).
        vk = context%symbols(sym)%value_kind
        select case (vk)
        case (VALUE_I32, VALUE_F32, VALUE_LOGICAL)
            elem = 4_c_int64_t
        case (VALUE_F64, VALUE_I64)
            elem = 8_c_int64_t
        case (VALUE_I8)
            elem = 1_c_int64_t
        case (VALUE_I16)
            elem = 2_c_int64_t
        case default
            return
        end select
        bytes = int(context%symbols(sym)%array_size, c_int64_t) * elem
        args(1) = context%symbols(sym)%element_address
        args(2) = i32_immediate(context%session, 0_c_int64_t)
        args(3) = i64_immediate(context%session, bytes)
        if (.not. emit_ptr_call(context%session, 'memset', args, unused, &
                                error_msg)) return
    end subroutine zero_fill_data_array_once

    recursive subroutine lower_data_object(arena, node, obj_index, cursor, &
                                           context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: obj_index
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(call_or_subscript_node) :: target
        type(mono_type_t), allocatable :: inferred, element_type
        character(len=:), allocatable :: name
        logical :: found
        integer :: sym, k, asz

        call set_empty(error_msg)
        if (is_data_implied_do(arena, obj_index)) then
            call lower_data_implied_do_object(arena, node, obj_index, cursor, &
                                              context, error_msg)
            return
        end if
        if (is_array_element_object(arena, obj_index)) then
            call lower_data_array_element_object(arena, node, obj_index, cursor, &
                                                 context, error_msg)
            return
        end if
        if (is_data_section_object(arena, obj_index)) then
            call lower_data_section_object(arena, node, obj_index, cursor, &
                                           context, error_msg)
            return
        end if
        call identifier_name(arena, obj_index, name, error_msg)
        if (len_trim(error_msg) > 0) return
        sym = find_symbol_compat(context, name)
        if (sym <= 0) then
            ! DATA is flushed before executable references. Materialize an
            ! implicit array with a bare DIMENSION here, using the same
            ! registration path as an array-element reference; other missing
            ! targets retain the existing diagnostic below.
            target = call_or_subscript_node()
            target%name = name
            select type (object => arena%entries(obj_index)%node)
            type is (call_or_subscript_node)
                target = object
            class default
                call get_type_for_node(arena, obj_index, inferred, found)
                if (found .and. allocated(inferred)) then
                    target%resolved_type_kind = inferred%kind
                    if (inferred%kind == TARRAY .and. inferred%has_args() .and. &
                        inferred%get_args_count() > 0) then
                        element_type = inferred%get_arg(1)
                        target%resolved_type_kind = element_type%kind
                    end if
                else
                    target%resolved_type_kind = &
                        arena%entries(obj_index)%node%resolved_type_kind
                end if
            end select
            if (allocated(node%value_indices) .and. size(node%value_indices) > 0) then
                call get_type_for_node(arena, node%value_indices(1), inferred, found)
                if (found .and. allocated(inferred) .and. &
                    inferred%kind == TDOUBLE) target%resolved_type_kind = TDOUBLE
            end if
            call materialize_bare_dimension_array(arena, target, context, sym, &
                                                   error_msg)
            if (len_trim(error_msg) > 0) return
            sym = find_symbol_compat(context, name)
        end if
        if (sym <= 0) then
            error_msg = 'data statement target was not declared: '//trim(name)
            return
        end if
        if (context%symbols(sym)%is_static_data_initialized) then
            ! The values already live in the saved local's static bytes; consume
            ! them so later objects keep their place in the value list (#466).
            call skip_static_data_values(arena, node, cursor, sym, context, &
                                         error_msg)
            return
        end if
        if (context%symbols(sym)%is_derived) then
            call store_next_data_value_to_derived(arena, node, cursor, sym, &
                                                  name, context, error_msg)
        else if (context%symbols(sym)%is_array) then
            asz = context%symbols(sym)%array_size
            do k = 0, asz - 1
                call store_next_data_value_to_element(arena, node, cursor, sym, &
                                                      int(k, c_int64_t), context, &
                                                      error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        else
            call store_next_data_value_to_scalar(arena, node, cursor, sym, name, &
                                                  context, error_msg)
        end if
    end subroutine lower_data_object

    logical function is_data_section_object(arena, idx)
        !! A DATA object written as an array section, arr(lo:hi[:step]) or
        !! arr(:,j). FortFront represents it as an array_slice_node.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx

        is_data_section_object = .false.
        if (.not. node_exists(arena, idx)) return
        select type (n => arena%entries(idx)%node)
        type is (array_slice_node)
            is_data_section_object = .true.
        end select
    end function is_data_section_object

    subroutine lower_data_section_object(arena, node, obj_index, cursor, &
                                         context, error_msg)
        !! Expand an array-section DATA object into its elements in Fortran
        !! array element order (leftmost subscript varies fastest) and consume
        !! one value per element. Every subscript must fold to a compile-time
        !! constant, matching the constant-expression rule for DATA.
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: obj_index
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer, parameter :: max_rank = 7
        integer(c_int64_t) :: lowers(max_rank), extents(max_rank)
        integer(c_int64_t) :: first(max_rank), step(max_rank), count(max_rank)
        integer(c_int64_t) :: cur(max_rank), linear, stride
        character(len=:), allocatable :: name
        integer :: sym, rank, d
        integer(c_int64_t) :: total, k
        logical :: ok

        call set_empty(error_msg)
        select type (slice => arena%entries(obj_index)%node)
        type is (array_slice_node)
            call identifier_name(arena, slice%array_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = find_symbol_compat(context, name)
            if (sym <= 0) then
                error_msg = 'data statement target was not declared: '//trim(name)
                return
            end if
            if (.not. context%symbols(sym)%is_array) then
                error_msg = 'data statement section target is not an array: '// &
                            trim(name)
                return
            end if
            call base_array_decl_shape(context, name, max_rank, rank, lowers, &
                                       extents, ok)
            if (.not. ok) then
                error_msg = 'data statement section target has no '// &
                            'compile-time shape: '//trim(name)
                return
            end if
            call data_section_ranges(arena, context, slice, rank, lowers, &
                                     extents, first, step, count, error_msg)
            if (len_trim(error_msg) > 0) return
        class default
            error_msg = 'data statement object form not supported'
            return
        end select

        total = 1_c_int64_t
        do d = 1, rank
            total = total*count(d)
            cur(d) = first(d)
        end do
        do k = 1, total
            linear = 0_c_int64_t
            stride = 1_c_int64_t
            do d = 1, rank
                linear = linear + (cur(d) - lowers(d))*stride
                stride = stride*extents(d)
            end do
            call store_next_data_value_to_element(arena, node, cursor, sym, &
                                                  linear, context, error_msg)
            if (len_trim(error_msg) > 0) return
            do d = 1, rank
                cur(d) = cur(d) + step(d)
                if ((cur(d) - first(d))/step(d) < count(d)) exit
                cur(d) = first(d)
            end do
        end do
    end subroutine lower_data_section_object

    subroutine data_section_ranges(arena, context, slice, rank, lowers, extents, &
                                   first, step, count, error_msg)
        !! Per-dimension first index, stride, and element count of a section.
        !! An omitted dimension or a bare colon spans the declared bounds; a
        !! scalar subscript selects one element.
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(in) :: context
        type(array_slice_node), intent(in) :: slice
        integer, intent(in) :: rank
        integer(c_int64_t), intent(in) :: lowers(:), extents(:)
        integer(c_int64_t), intent(out) :: first(:), step(:), count(:)
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: lo, hi, st, scalar_value
        integer :: d, bounds_index
        logical :: ok

        call set_empty(error_msg)
        if (slice%num_dimensions > rank) then
            error_msg = 'data statement section has too many subscripts'
            return
        end if
        do d = 1, rank
            bounds_index = 0
            if (d <= slice%num_dimensions) bounds_index = slice%bounds_indices(d)
            first(d) = lowers(d)
            step(d) = 1_c_int64_t
            count(d) = extents(d)
            if (bounds_index <= 0) cycle
            if (.not. node_exists(arena, bounds_index)) then
                error_msg = 'data statement section subscript is missing'
                return
            end if
            select type (bnode => arena%entries(bounds_index)%node)
            type is (range_expression_node)
                call section_bound_const(arena, context, bnode%start_index, &
                                         lowers(d), lo, ok)
                if (ok) then
                    call section_bound_const(arena, context, bnode%end_index, &
                                        lowers(d) + extents(d) - 1_c_int64_t, &
                                        hi, ok)
                end if
                if (ok) then
                    call section_bound_const(arena, context, bnode%stride_index, &
                                             1_c_int64_t, st, ok)
                end if
                if (.not. ok) then
                    error_msg = 'data statement section bound is not a constant'
                    return
                end if
                if (st == 0_c_int64_t) then
                    error_msg = 'data statement section stride is zero'
                    return
                end if
                first(d) = lo
                step(d) = st
                count(d) = (hi - lo)/st + 1_c_int64_t
                if (count(d) < 0_c_int64_t) count(d) = 0_c_int64_t
            class default
                call eval_i32_constant(arena, bounds_index, context, &
                                       scalar_value, error_msg)
                if (len_trim(error_msg) > 0) then
                    error_msg = 'data statement section subscript is not a '// &
                                'constant'
                    return
                end if
                first(d) = scalar_value
                step(d) = 1_c_int64_t
                count(d) = 1_c_int64_t
            end select
        end do
    end subroutine data_section_ranges

    subroutine store_next_data_value_to_derived(arena, node, cursor, sym, name, &
                                                context, error_msg)
        !! A derived-type DATA object takes one structure-constructor value,
        !! stored component-by-component through the same slot layout the
        !! constructor assignment path uses, so nested constructors keep the
        !! declared component layout.
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(data_value_cursor_t), intent(inout) :: cursor
        integer, intent(in) :: sym
        character(len=*), intent(in) :: name
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: vidx, type_index
        logical :: handled

        call next_data_value(arena, node, cursor, context, vidx, error_msg)
        if (len_trim(error_msg) > 0) return
        type_index = context%symbols(sym)%derived_type_index
        handled = .false.
        if (type_index > 0 .and. .not. context%symbols(sym)%is_array) then
            if (is_derived_constructor_call(arena, vidx, context, type_index)) then
                call lower_derived_constructor_assignment(arena, vidx, context, &
                                                          sym, type_index, &
                                                          handled, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
        end if
        if (.not. handled) then
            error_msg = 'unsupported DATA initializer for derived-type '// &
                        'object '''//trim(name)//''''
        end if
    end subroutine store_next_data_value_to_derived

    subroutine skip_static_data_values(arena, node, cursor, sym, context, &
                                       error_msg)
        !! Advance the value cursor past the values belonging to a saved local
        !! whose DATA initializer was folded into its static global.
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(data_value_cursor_t), intent(inout) :: cursor
        integer, intent(in) :: sym
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: k, count, vidx

        call set_empty(error_msg)
        count = 1
        if (context%symbols(sym)%is_array) count = context%symbols(sym)%array_size
        do k = 1, count
            call next_data_value(arena, node, cursor, context, vidx, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine skip_static_data_values

    subroutine store_next_data_value_to_scalar(arena, node, cursor, sym, name, &
                                               context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(data_value_cursor_t), intent(inout) :: cursor
        integer, intent(in) :: sym
        character(len=*), intent(in) :: name
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: vidx

        call next_data_value(arena, node, cursor, context, vidx, error_msg)
        if (len_trim(error_msg) > 0) return
        if (context%symbols(sym)%is_pointer) then
            if (pointer_target_is_null(arena, vidx)) then
                ! DATA with NULL() disassociates a scalar data pointer before
                ! execution, just like a declaration initializer or NULLIFY.
                context%symbols(sym)%is_associated = .false.
                context%symbols(sym)%has_runtime_association = .false.
                context%symbols(sym)%has_address = .false.
                context%symbols(sym)%is_reference = .false.
                call set_empty(error_msg)
            else
                error_msg = 'DATA initializer for pointer '''//trim(name)// &
                    ''' must be NULL()'
            end if
            return
        end if
        call lower_scalar_initializer(context, name, &
                                      context%symbols(sym)%value_kind, vidx, &
                                      error_msg)
    end subroutine store_next_data_value_to_scalar

    subroutine store_next_data_value_to_element(arena, node, cursor, sym, &
                                                linear_index, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(data_value_cursor_t), intent(inout) :: cursor
        integer, intent(in) :: sym
        integer(c_int64_t), intent(in) :: linear_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        integer :: vidx

        call next_data_value(arena, node, cursor, context, vidx, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_data_value_operand(arena, vidx, &
                                      context%symbols(sym)%value_kind, context, &
                                      value, error_msg)
        if (len_trim(error_msg) > 0) return
        call store_array_linear_element(context, sym, linear_index, value, &
                                        error_msg)
    end subroutine store_next_data_value_to_element

    subroutine lower_data_value_operand(arena, vidx, vk, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: vidx, vk
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        if (vk == VALUE_F32) then
            call lower_f32_expression(arena, vidx, context, value, error_msg)
        else if (vk == VALUE_F64) then
            call lower_f64_expression(arena, vidx, context, value, error_msg)
        else if (vk == VALUE_LOGICAL) then
            call lower_logical_expression(arena, vidx, context, value, error_msg)
        else
            call lower_i32_expression(arena, vidx, context, value, error_msg)
        end if
    end subroutine lower_data_value_operand

    ! Bind the loop variable to each constant in the control range and, for
    ! every inner object expression, drive the array-element assignment path so
    ! coeff(i)/coeff(i+2) resolve against the bound value.
    recursive subroutine lower_data_implied_do_object(arena, node, obj_index, cursor, &
                                            context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: obj_index
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: start_v, end_v, step_v, var_sym, iv
        type(lr_operand_desc_t) :: saved_value
        logical :: saved_has_const
        integer(c_int64_t) :: saved_const

        ! Control bounds may reference an enclosing implied-do variable (nested
        ! ((arr(i,j),i=1,j),j=1,3)); fold them after the outer iteration bound
        ! its variable, so resolve the control inside the loop, not before it.
        select type (idn => arena%entries(obj_index)%node)
        type is (io_implied_do_node)
            var_sym = find_symbol_compat(context, idn%var_name)
        class default
            error_msg = 'data implied-do node expected'
            return
        end select
        if (var_sym <= 0) then
            error_msg = 'data implied-do control variable not declared'
            return
        end if
        saved_value = context%symbols(var_sym)%value
        saved_has_const = context%symbols(var_sym)%has_i32_constant
        saved_const = context%symbols(var_sym)%i32_constant
        call data_implied_do_control(arena, obj_index, context, var_sym, &
                                     start_v, end_v, step_v, error_msg)
        if (len_trim(error_msg) > 0) return
        iv = start_v
        do
            if (step_v > 0 .and. iv > end_v) exit
            if (step_v < 0 .and. iv < end_v) exit
            call bind_loop_var_constant(context, var_sym, iv, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_implied_do_inner_objects(arena, node, obj_index, cursor, &
                                                context, error_msg)
            if (len_trim(error_msg) > 0) return
            iv = iv + step_v
        end do
        context%symbols(var_sym)%value = saved_value
        context%symbols(var_sym)%has_i32_constant = saved_has_const
        context%symbols(var_sym)%i32_constant = saved_const
    end subroutine lower_data_implied_do_object

    recursive subroutine lower_implied_do_inner_objects(arena, node, obj_index, cursor, &
                                              context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: obj_index
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: j

        select type (idn => arena%entries(obj_index)%node)
        type is (io_implied_do_node)
            if (.not. allocated(idn%object_indices)) return
            do j = 1, size(idn%object_indices)
                call lower_data_object(arena, node, idn%object_indices(j), &
                                       cursor, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        end select
    end subroutine lower_implied_do_inner_objects

    ! A non-implied-do array element target such as coeff(i) from an unrolled
    ! implied-do: consume one value, lower it, and store to the resolved slot.
    subroutine lower_data_array_element_object(arena, node, obj_index, cursor, &
                                               context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: obj_index
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, addr
        integer :: vidx, sym, vk

        select type (tgt => arena%entries(obj_index)%node)
        type is (call_or_subscript_node)
            sym = find_symbol_compat(context, tgt%name)
            if (sym <= 0) then
                error_msg = 'data statement target was not declared: '//tgt%name
                return
            end if
            vk = context%symbols(sym)%value_kind
            call next_data_value(arena, node, cursor, context, vidx, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_data_value_operand(arena, vidx, vk, context, value, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            if (vk == VALUE_F32 .or. vk == VALUE_F64) then
                call lower_real_array_element_address(arena, tgt, context, vk, &
                                                      addr, error_msg, &
                                                      'data implied-do target')
            else
                call lower_i32_array_element_address(arena, tgt, context, addr, &
                                                     error_msg, &
                                                     'data implied-do target')
            end if
            if (len_trim(error_msg) > 0) return
            call store_data_element_value(context, vk, value, addr, error_msg)
        class default
            error_msg = 'data statement object form not supported'
        end select
    end subroutine lower_data_array_element_object

    subroutine store_data_element_value(context, vk, value, addr, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        type(lr_operand_desc_t), intent(in) :: value, addr
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (vk == VALUE_F32) then
            if (.not. emit_liric_f32_store(context%session, value, addr, &
                                           error_msg)) return
        else if (vk == VALUE_F64) then
            if (.not. emit_liric_f64_store(context%session, value, addr, &
                                           error_msg)) return
        else
            if (.not. emit_i32_store(context%session, value, addr, error_msg)) return
        end if
    end subroutine store_data_element_value

    subroutine bind_loop_var_constant(context, var_sym, iv, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: var_sym, iv
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value

        call set_empty(error_msg)
        value = i32_immediate(context%session, int(iv, c_int64_t))
        context%symbols(var_sym)%value = value
        ! Expose the bound value to eval_i32_constant so nested implied-do
        ! bounds that name this variable fold to a compile-time constant.
        context%symbols(var_sym)%has_i32_constant = .true.
        context%symbols(var_sym)%i32_constant = int(iv, c_int64_t)
        context%symbols(var_sym)%is_transient_i32_constant = .true.
        ! The DATA implied-DO variable is a specification-time control
        ! variable.  Its bound value is needed by constant folding and
        ! subscripting, but the standard leaves the variable undefined after
        ! the implied-DO; do not leak the temporary binding into runtime
        ! storage.
    end subroutine bind_loop_var_constant

    subroutine data_implied_do_control(arena, obj_index, context, var_sym, &
                                       start_v, end_v, step_v, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: obj_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: var_sym, start_v, end_v, step_v
        character(len=:), allocatable, intent(out) :: error_msg

        var_sym = 0
        start_v = 0
        end_v = 0
        step_v = 1
        call set_empty(error_msg)
        select type (idn => arena%entries(obj_index)%node)
        type is (io_implied_do_node)
            if (.not. allocated(idn%var_name)) then
                error_msg = 'data implied-do has no control variable'
                return
            end if
            var_sym = find_symbol_compat(context, idn%var_name)
            if (var_sym <= 0) then
                error_msg = 'data implied-do control variable not declared: '// &
                            idn%var_name
                return
            end if
            call data_fold_const_int(arena, idn%start_expr_index, context, &
                                     start_v, error_msg)
            if (len_trim(error_msg) > 0) return
            call data_fold_const_int(arena, idn%end_expr_index, context, end_v, &
                                     error_msg)
            if (len_trim(error_msg) > 0) return
            if (idn%step_expr_index > 0) then
                call data_fold_const_int(arena, idn%step_expr_index, context, &
                                         step_v, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (step_v == 0) error_msg = 'data implied-do step is zero'
        class default
            error_msg = 'data implied-do node expected'
        end select
    end subroutine data_implied_do_control

    ! Pull the next value AST index. When the cursor enters an implied-do value
    ! it binds the control variable for each inner evaluation so value
    ! expressions (i*1.0) read the right constant.
    recursive subroutine next_data_value(arena, node, cursor, context, vidx, &
                                         error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: vidx
        character(len=:), allocatable, intent(out) :: error_msg

        vidx = 0
        call set_empty(error_msg)
        if (cursor%count > 0) then
            call bind_loop_var_constant(context, cursor%var_sym, cursor%cur, &
                                        error_msg)
            if (len_trim(error_msg) > 0) return
            vidx = cursor%inner
            cursor%cur = cursor%cur + cursor%step
            cursor%count = cursor%count - 1
            return
        end if
        cursor%vpos = cursor%vpos + 1
        if (cursor%vpos > size(node%value_indices)) then
            error_msg = 'data statement value count does not match objects'
            return
        end if
        vidx = node%value_indices(cursor%vpos)
        if (is_data_implied_do(arena, vidx)) then
            call open_value_implied_do(arena, vidx, cursor, context, error_msg)
            if (len_trim(error_msg) > 0) return
            call next_data_value(arena, node, cursor, context, vidx, error_msg)
        end if
    end subroutine next_data_value

    subroutine open_value_implied_do(arena, vidx, cursor, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: vidx
        type(data_value_cursor_t), intent(inout) :: cursor
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: start_v, end_v, step_v, var_sym, n

        call data_implied_do_control(arena, vidx, context, var_sym, start_v, &
                                     end_v, step_v, error_msg)
        if (len_trim(error_msg) > 0) return
        select type (idn => arena%entries(vidx)%node)
        type is (io_implied_do_node)
            if (.not. allocated(idn%object_indices)) then
                error_msg = 'data value implied-do has no expression'
                return
            end if
            if (size(idn%object_indices) /= 1) then
                error_msg = 'data value implied-do must hold one expression'
                return
            end if
            cursor%inner = idn%object_indices(1)
        end select
        n = (end_v - start_v)/step_v + 1
        if (n < 0) n = 0
        cursor%count = n
        cursor%var_sym = var_sym
        cursor%cur = start_v
        cursor%step = step_v
    end subroutine open_value_implied_do

    logical function is_data_implied_do(arena, idx)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        is_data_implied_do = .false.
        if (.not. node_exists(arena, idx)) return
        select type (n => arena%entries(idx)%node)
        type is (io_implied_do_node)
            is_data_implied_do = .true.
        end select
    end function is_data_implied_do

    logical function is_array_element_object(arena, idx)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        is_array_element_object = .false.
        if (.not. node_exists(arena, idx)) return
        select type (n => arena%entries(idx)%node)
        type is (call_or_subscript_node)
            is_array_element_object = allocated(n%arg_indices)
        end select
    end function is_array_element_object

    subroutine data_fold_const_int(arena, idx, context, value, error_msg)
        !! Fold an implied-do control bound to a compile-time integer. Reuses
        !! eval_i32_constant, which handles literals, integer arithmetic, named
        !! parameters, and enclosing implied-do variables bound to a constant.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: v64

        value = 0
        call set_empty(error_msg)
        if (.not. node_exists(arena, idx)) then
            error_msg = 'data implied-do bound is not a constant'
            return
        end if
        call eval_i32_constant(arena, idx, context, v64, error_msg)
        if (len_trim(error_msg) > 0) return
        value = int(v64)
    end subroutine data_fold_const_int

    ! DATA statement object and initializer restrictions (#383).
    !
    ! A data-stmt-object must be a variable that is definable at
    ! initialization time: not a named constant, not a pointer, and not an
    ! entity that already carries a declaration initializer. A data-stmt-value
    ! must be a constant expression, so every name it references has to be a
    ! named constant, and its type must agree with the object's type class.
    ! Each of these is checked before lowering, where the typed declarations
    ! are the earliest layer that carries the attributes.
    subroutine check_data_statement_restrictions(arena, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: n

        call set_empty(error_msg)
        do n = 1, arena%size
            if (.not. node_exists(arena, n)) cycle
            select type (nd => arena%entries(n)%node)
            type is (data_statement_node)
                call check_one_data_statement(arena, nd, error_msg)
            end select
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine check_data_statement_restrictions

    subroutine check_one_data_statement(arena, node, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: bound, obj_class
        integer :: i

        call set_empty(error_msg)
        if (.not. allocated(node%object_indices)) return
        bound = '|'
        do i = 1, size(node%object_indices)
            call collect_implied_do_names(arena, node%object_indices(i), bound)
        end do
        if (allocated(node%value_indices)) then
            do i = 1, size(node%value_indices)
                if (repeated_value(i)) cycle
                call collect_implied_do_names(arena, node%value_indices(i), bound)
            end do
        end if
        obj_class = ''
        do i = 1, size(node%object_indices)
            call check_data_object_node(arena, node%object_indices(i), &
                                        obj_class, error_msg, &
                                        data_object_has_null_value(arena, node, i))
            if (len_trim(error_msg) > 0) return
        end do
        if (.not. allocated(node%value_indices)) return
        do i = 1, size(node%value_indices)
            if (repeated_value(i)) cycle
            call check_data_value_node(arena, node%value_indices(i), obj_class, &
                                       bound, error_msg)
            if (len_trim(error_msg) > 0) return
        end do

    contains

        logical function repeated_value(position)
            ! A repeat factor r*c lists the node of c r times; check it once.
            integer, intent(in) :: position

            repeated_value = .false.
            if (position > 1) repeated_value = &
                node%value_indices(position) == node%value_indices(position - 1)
        end function repeated_value
    end subroutine check_one_data_statement

    recursive subroutine collect_implied_do_names(arena, idx, bound)
        !! Append every implied-do control variable name reachable from idx to
        !! the '|'-delimited membership string. Those names are bound by the
        !! DATA statement itself, so they are not required to be constants.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=:), allocatable, intent(inout) :: bound
        integer :: j

        if (.not. node_exists(arena, idx)) return
        select type (nd => arena%entries(idx)%node)
        type is (io_implied_do_node)
            if (allocated(nd%var_name)) then
                bound = bound//trim(lowercase_text(nd%var_name))//'|'
            end if
            if (.not. allocated(nd%object_indices)) return
            do j = 1, size(nd%object_indices)
                call collect_implied_do_names(arena, nd%object_indices(j), bound)
            end do
        end select
    end subroutine collect_implied_do_names

    recursive subroutine check_data_object_node(arena, idx, obj_class, error_msg, &
                                               allow_null_pointer)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=:), allocatable, intent(inout) :: obj_class
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in) :: allow_null_pointer
        character(len=:), allocatable :: name
        integer :: j, decl

        call set_empty(error_msg)
        if (.not. node_exists(arena, idx)) return
        select type (nd => arena%entries(idx)%node)
        type is (io_implied_do_node)
            if (.not. allocated(nd%object_indices)) return
            do j = 1, size(nd%object_indices)
                call check_data_object_node(arena, nd%object_indices(j), &
                                            obj_class, error_msg, .false.)
                if (len_trim(error_msg) > 0) return
            end do
            return
        end select
        call data_base_name(arena, idx, name)
        if (len_trim(name) == 0) return
        decl = declaration_index_for_name(arena, name)
        if (decl <= 0) return
        obj_class = data_type_class_of_declaration(arena, decl)
        call check_data_object_attributes(arena, decl, name, idx, &
                                          allow_null_pointer, error_msg)
    end subroutine check_data_object_node

    logical function data_object_has_null_value(arena, node, object_position)
        type(ast_arena_t), intent(in) :: arena
        type(data_statement_node), intent(in) :: node
        integer, intent(in) :: object_position
        integer :: object_index

        data_object_has_null_value = .false.
        if (size(node%object_indices) /= 1) return
        if (.not. allocated(node%value_indices)) return
        if (size(node%value_indices) /= 1) return
        object_index = node%object_indices(object_position)
        if (.not. is_identifier(arena, object_index)) return
        data_object_has_null_value = pointer_target_is_null(arena, &
                                                            node%value_indices(1))
    end function data_object_has_null_value

    subroutine check_data_object_attributes(arena, decl, name, idx, &
                                            allow_null_pointer, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: decl, idx
        character(len=*), intent(in) :: name
        logical, intent(in) :: allow_null_pointer
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=64) :: location

        call set_empty(error_msg)
        write (location, '(" at line ",I0,", column ",I0)') &
            get_node_line(arena, idx), get_node_column(arena, idx)
        select type (dn => arena%entries(decl)%node)
        type is (declaration_node)
            if (dn%is_parameter) then
                error_msg = 'named constant '''//trim(name)//''' shall not '// &
                    'appear in a DATA statement'//trim(location)
            else if (dn%is_pointer .and. .not. allow_null_pointer) then
                error_msg = 'data-stmt-object '''//trim(name)//''' has the '// &
                    'POINTER attribute'//trim(location)
            else if (dn%has_initializer) then
                error_msg = 'symbol '''//trim(name)//''' already is '// &
                    'initialized in its declaration'//trim(location)
            end if
        end select
    end subroutine check_data_object_attributes

    recursive subroutine check_data_value_node(arena, idx, obj_class, bound, &
                                               error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=*), intent(in) :: obj_class, bound
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name, val_class
        character(len=64) :: location
        integer :: j, decl

        call set_empty(error_msg)
        if (.not. node_exists(arena, idx)) return
        call check_data_value_children(arena, idx, obj_class, bound, error_msg)
        if (len_trim(error_msg) > 0) return
        val_class = data_value_type_class(arena, idx)
        write (location, '(" at line ",I0,", column ",I0)') &
            get_node_line(arena, idx), get_node_column(arena, idx)
        if (len(obj_class) > 0 .and. len(val_class) > 0) then
            if (obj_class /= val_class) then
                error_msg = 'incompatible types in DATA statement: '// &
                    obj_class//' object with '//val_class//' value'// &
                    trim(location)
                return
            end if
        end if
        call data_base_name(arena, idx, name)
        if (len_trim(name) == 0) return
        if (index(bound, '|'//trim(lowercase_text(name))//'|') > 0) return
        decl = declaration_index_for_name(arena, name)
        if (decl <= 0) return
        j = decl
        select type (dn => arena%entries(j)%node)
        type is (declaration_node)
            if (.not. dn%is_parameter) then
                error_msg = 'symbol '''//trim(name)//''' must be a '// &
                    'PARAMETER in DATA statement'//trim(location)
            end if
        end select
    end subroutine check_data_value_node

    recursive subroutine check_data_value_children(arena, idx, obj_class, bound, &
                                                   error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=*), intent(in) :: obj_class, bound
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: op, err
        integer :: j, li, ri, ln, cl

        call set_empty(error_msg)
        if (is_binary_op(arena, idx)) then
            call get_binary_op_info(arena, idx, op, li, ri, ln, cl, err)
            if (len_trim(err) > 0) return
            call check_data_value_node(arena, li, '', bound, error_msg)
            if (len_trim(error_msg) > 0) return
            call check_data_value_node(arena, ri, obj_class, bound, error_msg)
            return
        end if
        select type (nd => arena%entries(idx)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(nd%arg_indices)) return
            do j = 1, size(nd%arg_indices)
                call check_data_value_node(arena, nd%arg_indices(j), '', bound, &
                                           error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        type is (io_implied_do_node)
            if (.not. allocated(nd%object_indices)) return
            do j = 1, size(nd%object_indices)
                call check_data_value_node(arena, nd%object_indices(j), &
                                           obj_class, bound, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        end select
    end subroutine check_data_value_children

    subroutine data_base_name(arena, idx, name)
        !! The name a DATA object or value expression is rooted at: the
        !! identifier itself, or the array name of an element reference.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=:), allocatable, intent(out) :: name

        name = ''
        if (.not. node_exists(arena, idx)) return
        select type (nd => arena%entries(idx)%node)
        type is (identifier_node)
            if (allocated(nd%name)) name = trim(nd%name)
        type is (call_or_subscript_node)
            if (allocated(nd%name)) name = trim(nd%name)
        end select
    end subroutine data_base_name

    integer function declaration_index_for_name(arena, name) result(idx)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: name
        integer :: n, k

        idx = 0
        do n = 1, arena%size
            if (.not. node_exists(arena, n)) cycle
            select type (nd => arena%entries(n)%node)
            type is (declaration_node)
                if (allocated(nd%var_name)) then
                    if (same_name(nd%var_name, name)) then
                        idx = n
                        return
                    end if
                end if
                if (.not. allocated(nd%var_names)) cycle
                do k = 1, size(nd%var_names)
                    if (same_name(trim(nd%var_names(k)), name)) then
                        idx = n
                        return
                    end if
                end do
            end select
        end do
    end function declaration_index_for_name

    function data_type_class_of_declaration(arena, decl) result(cls)
        !! 'character' or 'numeric' for a declaration, '' when unknown.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: decl
        character(len=:), allocatable :: cls

        cls = ''
        if (.not. node_exists(arena, decl)) return
        select type (dn => arena%entries(decl)%node)
        type is (declaration_node)
            if (.not. allocated(dn%type_name)) return
            cls = data_type_class_of_name(dn%type_name)
        end select
    end function data_type_class_of_declaration

    function data_type_class_of_name(type_name) result(cls)
        character(len=*), intent(in) :: type_name
        character(len=:), allocatable :: cls, low

        cls = ''
        low = trim(lowercase_text(type_name))
        if (len(low) >= 9) then
            if (low(1:9) == 'character') then
                cls = 'character'
                return
            end if
        end if
        select case (low)
        case ('integer', 'real', 'logical', 'complex', 'double precision')
            cls = 'numeric'
        end select
    end function data_type_class_of_name

    function data_value_type_class(arena, idx) result(cls)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: idx
        character(len=:), allocatable :: cls, name
        integer :: decl

        cls = ''
        if (.not. node_exists(arena, idx)) return
        select type (nd => arena%entries(idx)%node)
        type is (literal_node)
            if (nd%literal_kind == LITERAL_STRING) then
                cls = 'character'
            else
                cls = 'numeric'
            end if
            return
        end select
        call data_base_name(arena, idx, name)
        if (len_trim(name) == 0) return
        decl = declaration_index_for_name(arena, name)
        if (decl <= 0) return
        cls = data_type_class_of_declaration(arena, decl)
    end function data_value_type_class


end submodule session_program_lowering_data
