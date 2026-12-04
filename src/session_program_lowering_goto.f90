submodule (session_program_lowering_impl) session_program_lowering_goto
    implicit none
contains
    ! GOTO / labeled-statement lowering (#270).
    !
    ! Fortran statement labels (the `100` in `100 continue`) plus GOTO form an
    ! arbitrary control-flow graph. The value-tracking lowerer normally keeps a
    ! scalar's current SSA value in the symbol table, which only works inside a
    ! structured construct that can place phi nodes at its merge. Across GOTO
    ! edges that breaks down, so a body with labels promotes every numeric or
    ! logical scalar local to a stack slot: reads load and writes store (the
    ! existing is_reference path), and the backend's mem2reg rebuilds SSA. Each
    ! labeled statement owns a LIRIC block; a GOTO is a plain branch to it.

    module procedure body_has_statement_labels
    character(len=16), allocatable :: labels(:)
    integer :: n

    allocate (labels(8))
    n = 0
    call collect_statement_labels(arena, body_indices, labels, n)
    body_has_statement_labels = n > 0
    end procedure body_has_statement_labels

    ! A GOTO may target a labeled statement nested in any enclosing
    ! construct body, so the label table covers the whole statement tree.
    recursive subroutine collect_statement_labels(arena, indices, labels, n)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: indices(:)
        character(len=16), allocatable, intent(inout) :: labels(:)
        integer, intent(inout) :: n
        character(len=16), allocatable :: grown(:)
        character(len=:), allocatable :: label
        integer :: i, j

        do i = 1, size(indices)
            if (.not. node_exists(arena, indices(i))) cycle
            if (is_internal_procedure_entry(arena, indices(i))) cycle
            label = get_node_stmt_label(arena, indices(i))
            if (len_trim(label) > 0) then
                if (n == size(labels)) then
                    allocate (grown(2*n))
                    grown(1:n) = labels(1:n)
                    call move_alloc(grown, labels)
                end if
                n = n + 1
                labels(n) = trim(label)
            end if
            select type (node => arena%entries(indices(i))%node)
            type is (if_node)
                if (allocated(node%then_body_indices)) call &
                    collect_statement_labels(arena, node%then_body_indices, labels, n)
                if (allocated(node%elseif_blocks)) then
                    do j = 1, size(node%elseif_blocks)
                        if (allocated(node%elseif_blocks(j)%body_indices)) call &
                            collect_statement_labels(arena, &
                            node%elseif_blocks(j)%body_indices, labels, n)
                    end do
                end if
                if (allocated(node%else_body_indices)) call &
                    collect_statement_labels(arena, node%else_body_indices, labels, n)
            type is (do_loop_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (do_while_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (block_construct_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (associate_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (case_block_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (case_default_node)
                if (allocated(node%body_indices)) call &
                    collect_statement_labels(arena, node%body_indices, labels, n)
            type is (select_case_node)
                if (allocated(node%case_indices)) call &
                    collect_statement_labels(arena, node%case_indices, labels, n)
                if (node%default_index > 0) call &
                    collect_statement_labels(arena, [node%default_index], labels, n)
            end select
        end do
    end subroutine collect_statement_labels

    module procedure is_executable_body_node
    character(len=:), allocatable :: node_type

    is_executable_body_node = .false.
    if (.not. node_exists(arena, node_index)) return
    node_type = get_node_type_at(arena, node_index)
    select case (trim(node_type))
    case ('declaration', 'declaration_node', &
            'parameter_declaration', 'parameter_declaration_node', &
            'implicit_statement', 'implicit_statement_node', &
            'comment', 'comment_node', &
            'use_statement', 'use_statement_node', &
            'interface_block', 'interface_block_node', &
            'derived_type', 'derived_type_node', &
            'module', 'module_node')
        is_executable_body_node = .false.
    case default
        is_executable_body_node = .true.
    end select
    end procedure is_executable_body_node

    module procedure lower_labeled_program_body
    integer :: i
    integer :: first_exec

    value = i32_immediate(context%session, 0_c_int64_t)
    call set_empty(error_msg)

    ! Lower leading declarations with the normal path; labels never attach
    ! to them. Find where the executable region begins.
    first_exec = size(body_indices) + 1
    do i = 1, size(body_indices)
        if (is_internal_procedure_entry(arena, body_indices(i))) cycle
        if (is_executable_body_node(arena, body_indices(i))) then
            first_exec = i
            exit
        end if
        if (.not. lower_declaration_region_node(arena, body_indices(i), &
            has_nested_program, context, &
            value, error_msg)) return
    end do

    call promote_scalars_to_memory(context, error_msg)
    if (len_trim(error_msg) > 0) return

    ! DATA initialization applies before execution begins, ahead of the
    ! first labeled executable (#2349); this path bypasses the structured
    ! body walk, so the flush runs here. zero-fill of whole arrays is
    ! included: this runs exactly once per program, like the structured
    ! walk's first-executable flush.
    ! DATA initialization applies before execution begins, ahead of the
    ! first executable statement, exactly like the structured body walk
    ! (#2349): FortFront emits the DATA expansion as ordinary assignments
    ! at the DATA's textual position, so a flush that ran later could
    ! erase values an earlier executable assignment already set. The
    ! whole-array zero-fill rides on this once-per-program flush.
    call flush_data_statements(arena, body_indices, context, error_msg, &
        .true.)
    if (len_trim(error_msg) > 0) return

    call build_label_table(arena, body_indices(first_exec:), context, &
        error_msg)
    if (len_trim(error_msg) > 0) return

    call lower_labeled_executables(arena, body_indices(first_exec:), &
        context, value, error_msg)

    context%in_labeled_body = .false.
    context%label_count = 0
    end procedure lower_labeled_program_body

    module procedure lower_declaration_region_node
    character(len=:), allocatable :: node_type

    ok = .false.
    node_type = get_node_type_at(arena, node_index)
    if (node_type == 'module_node' .or. node_type == 'module') then
        if (.not. has_nested_program .and. &
            .not. context%unit_is_module_only) then
            call unsupported_feature_error('module definition', &
                get_node_line(arena, node_index), &
                get_node_column(arena, node_index), &
                'direct LIRIC session only supports modules as USE '// &
                'targets, not as top-level program units', error_msg)
            return
        end if
        ok = .true.
        return
    end if
    call lower_statement(arena, node_index, context, value, error_msg)
    if (len_trim(error_msg) > 0) return
    ok = .true.
    end procedure lower_declaration_region_node

    ! Move scalar locals into stack slots so their values survive GOTO edges.
    module procedure promote_scalars_to_memory
    integer :: i

    call set_empty(error_msg)
    do i = 1, context%symbol_count
        if (context%symbols(i)%is_parameter) cycle
        if (context%symbols(i)%is_allocatable) cycle
        call materialize_scalar_symbol(context, i, error_msg)
        if (len_trim(error_msg) > 0) return
    end do
    end procedure promote_scalars_to_memory

    module procedure build_label_table
    character(len=16), allocatable :: labels(:)
    integer :: i, n

    call set_empty(error_msg)
    allocate (labels(8))
    n = 0
    call collect_statement_labels(arena, exec_indices, labels, n)
    if (allocated(context%label_names)) deallocate (context%label_names)
    if (allocated(context%label_blocks)) deallocate (context%label_blocks)
    allocate (context%label_names(max(n, 1)))
    allocate (context%label_blocks(max(n, 1)))
    context%label_count = n
    do i = 1, n
        context%label_names(i) = labels(i)
        context%label_blocks(i) = create_liric_block(context%session)
    end do
    context%in_labeled_body = .true.
    end procedure build_label_table

    module procedure find_label_block
    integer :: i

    found = .false.
    find_label_block = 0_c_int32_t
    do i = 1, context%label_count
        if (trim(context%label_names(i)) == trim(label)) then
            find_label_block = context%label_blocks(i)
            found = .true.
            return
        end if
    end do
    end procedure find_label_block

    module procedure lower_labeled_executables
    integer :: i

    value = i32_immediate(context%session, 0_c_int64_t)
    call set_empty(error_msg)
    do i = 1, size(exec_indices)
        if (is_internal_procedure_entry(arena, exec_indices(i))) cycle
        ! DATA statements and their suppress_codegen expansions were applied
        ! once by the program-init flush in lower_labeled_program_body;
        ! replaying them at the label walk would re-initialize on every
        ! GOTO-around of this region.
        if (is_data_statement_at(arena, exec_indices(i))) cycle
        if (is_suppressed_assignment_at(arena, exec_indices(i))) cycle
        call lower_statement(arena, exec_indices(i), context, value, &
            error_msg)
        if (len_trim(error_msg) > 0) return
    end do
    end procedure lower_labeled_executables

    module procedure lower_procedure_body
    integer :: i, first_exec
    logical :: labeled

    terminated = .false.
    value = i32_immediate(context%session, 0_c_int64_t)
    call set_empty(error_msg)
    ! A procedure context may start as a copy of its host's context.
    context%in_labeled_body = .false.
    context%label_count = 0
    labeled = body_has_statement_labels(arena, body_indices)

    first_exec = size(body_indices) + 1
    do i = 1, size(body_indices)
        if (is_internal_procedure_entry(arena, body_indices(i))) cycle
        if (is_executable_body_node(arena, body_indices(i))) then
            first_exec = i
            exit
        end if
        call lower_statement(arena, body_indices(i), context, value, &
            error_msg)
        if (len_trim(error_msg) > 0) exit
    end do
    if (len_trim(error_msg) == 0) &
        call seed_implicit_locals(arena, context, error_msg)
    if (labeled) then
        if (len_trim(error_msg) == 0) &
            call promote_scalars_to_memory(context, error_msg)
        if (len_trim(error_msg) == 0) &
            call build_label_table(arena, body_indices(first_exec:), &
            context, error_msg)
    end if
    if (len_trim(error_msg) == 0) &
        call lower_statement_list(arena, body_indices(first_exec:), &
        context, value, terminated, error_msg)

    context%in_labeled_body = .false.
    context%label_count = 0
    end procedure lower_procedure_body

    ! A local of an external or module procedure without a type declaration
    ! is typed implicitly. FortFront types its references, so each one gets
    ! a symbol of that type before the executable part is lowered.
    subroutine seed_implicit_locals(arena, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: id_name, err
        integer :: i, host

        call set_empty(error_msg)
        if (context%lazy_mode) return
        if (context%current_proc_node_index <= 0) return
        host = enclosing_unit(arena, context%current_proc_node_index)
        if (host > 0) then
            select type (node => arena%entries(host)%node)
            type is (module_node)
                host = 0
            end select
        end if
        do i = 1, arena%size
            if (.not. node_exists(arena, i)) cycle
            if (.not. is_identifier(arena, i)) cycle
            if (enclosing_unit(arena, i) /= context%current_proc_node_index) cycle
            call get_identifier_name(arena, i, id_name, err)
            if (len_trim(err) > 0 .or. len_trim(id_name) == 0) cycle
            if (find_symbol_compat(context, id_name) > 0) cycle
            if (external_procedure_index(context, id_name) > 0) cycle
            ! A name the host also uses is host-associated (F2023 19.5.1.4).
            if (host > 0) then
                if (unit_references(arena, host, id_name)) cycle
            end if
            call try_seed_inferred_symbol(arena, i, id_name, context, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call seed_implicit_do_variables(arena, context, &
                                        context%current_proc_node_index, error_msg)
    end subroutine seed_implicit_locals

    ! A DO variable is text in its loop node, so no identifier carries its
    ! implicit type. Its symbol must exist before the loop body is lowered.
    module procedure seed_implicit_do_variables
    integer :: i, symbol_index

    call set_empty(error_msg)
    if (unit <= 0) return
    do i = 1, arena%size
        if (.not. node_exists(arena, i)) cycle
        select type (node => arena%entries(i)%node)
        type is (do_loop_node)
            if (.not. allocated(node%var_name)) cycle
            if (len_trim(node%var_name) == 0) cycle
            if (enclosing_unit(arena, i) /= unit) cycle
            symbol_index = find_or_implicit_symbol(context, node%var_name, &
                                                   error_msg)
            if (len_trim(error_msg) > 0) return
        end select
    end do
    end procedure seed_implicit_do_variables

    logical function unit_references(arena, unit, name) result(found)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: unit
        character(len=*), intent(in) :: name
        integer :: i

        found = .false.
        do i = 1, arena%size
            if (.not. node_exists(arena, i)) cycle
            select type (node => arena%entries(i)%node)
            type is (declaration_node)
                if (.not. allocated(node%var_name)) cycle
                if (.not. same_name(node%var_name, name)) cycle
                found = enclosing_unit(arena, i) == unit
            type is (identifier_node)
                if (.not. allocated(node%name)) cycle
                if (.not. same_name(node%name, name)) cycle
                found = enclosing_unit(arena, i) == unit
            end select
            if (found) return
        end do
    end function unit_references

    ! Innermost program unit or procedure above node_index, or 0.
    integer function enclosing_unit(arena, node_index) result(unit)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        integer :: idx, steps

        unit = 0
        idx = arena%entries(node_index)%parent_index
        steps = 0
        do while (idx > 0 .and. steps < arena%size)
            steps = steps + 1
            if (.not. node_exists(arena, idx)) return
            select type (node => arena%entries(idx)%node)
            type is (program_node)
                unit = idx
            type is (function_def_node)
                unit = idx
            type is (subroutine_def_node)
                unit = idx
            type is (module_node)
                unit = idx
            end select
            if (unit > 0) return
            idx = arena%entries(idx)%parent_index
        end do
    end function enclosing_unit

    module procedure lower_goto
    character(len=:), allocatable :: label
    integer(c_int32_t) :: target_block
    logical :: found

    if (.not. context%in_labeled_body) then
        call unsupported_feature_error('goto statement', &
            get_node_line(arena, node_index), &
            get_node_column(arena, node_index), &
            'goto is only lowered inside a labeled program body', error_msg)
        return
    end if
    if (goto_is_computed(arena, node_index)) then
        call lower_computed_goto(arena, node_index, context, error_msg)
        return
    end if
    label = get_goto_label(arena, node_index)
    if (len_trim(label) == 0) then
        error_msg = 'goto statement is missing a target label'
        return
    end if
    target_block = find_label_block(context, label, found)
    if (.not. found) then
        error_msg = 'goto targets undefined statement label: '//trim(label)
        return
    end if
    if (.not. emit_liric_br(context%session, target_block, error_msg)) return
    context%current_block_terminated = .true.
    end procedure lower_goto

    ! Computed `goto (L1, L2, ..., Ln), expr`: branch to the block of the
    ! expr-th label (1-based). An out-of-range selector falls through, as the
    ! standard requires. Lowered as a chain of equality tests against 1..n.
    module procedure lower_computed_goto
    character(len=:), allocatable :: label_list, label
    integer :: selector_index
    type(lr_operand_desc_t) :: selector, ordinal, condition
    integer(c_int32_t) :: target_block, next_block
    logical :: found
    integer :: pos, n_done, list_len, start

    selector_index = get_goto_selector_index(arena, node_index)
    if (selector_index == 0) then
        error_msg = 'computed goto is missing a selector expression'
        return
    end if
    call lower_i32_expression(arena, selector_index, context, selector, &
        error_msg)
    if (len_trim(error_msg) > 0) return

    label_list = get_goto_label_list(arena, node_index)
    list_len = len_trim(label_list)
    if (list_len == 0) then
        error_msg = 'computed goto has no target labels'
        return
    end if

    n_done = 0
    start = 1
    do while (start <= list_len)
        pos = index(label_list(start:list_len), ',')
        if (pos == 0) then
            label = adjustl(label_list(start:list_len))
            start = list_len + 1
        else
            label = adjustl(label_list(start:start + pos - 2))
            start = start + pos
        end if
        label = trim(label)
        if (len_trim(label) == 0) cycle
        n_done = n_done + 1
        target_block = find_label_block(context, label, found)
        if (.not. found) then
            error_msg = 'computed goto targets undefined statement label: ' &
                //trim(label)
            return
        end if
        ordinal = i32_immediate(context%session, int(n_done, c_int64_t))
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, selector, &
            ordinal, condition, error_msg)) return
        next_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, condition, &
            target_block, next_block, error_msg)) &
            return
        if (.not. set_liric_block(context%session, next_block, error_msg)) &
            return
        context%current_block_id = next_block
    end do
    ! Fall through to the statement after the computed goto for an
    ! out-of-range selector; the current block stays open.
    context%current_block_terminated = .false.
    end procedure lower_computed_goto
end submodule session_program_lowering_goto
