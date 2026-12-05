submodule (session_program_lowering_impl) session_program_lowering_control
    implicit none
contains
    module procedure lower_if
        integer :: empty_else(0)

        if (node%condition_index <= 0) then
            error_msg = 'direct LIRIC session IF requires a condition index'
            return
        end if

        ! An ELSE IF chain is lowered as a cascade: arm 0 is the main IF, and
        ! each elseif becomes the IF nested in the previous arm's else branch.
        ! This reuses the two-way symbol merge at every level. Arithmetic IF
        ! desugars its expr==0 arm into exactly such an elseif (#280).
        if (allocated(node%else_body_indices)) then
            call lower_if_arm(arena, node, 0, node%else_body_indices, context, &
                              value, error_msg)
        else
            call lower_if_arm(arena, node, 0, empty_else, context, value, &
                              error_msg)
        end if
    end procedure lower_if

    module procedure lower_if_arm
        type(lr_operand_desc_t) :: condition
        type(symbol_t), allocatable :: saved_symbols(:)
        integer :: saved_symbol_count
        integer(c_int32_t) :: then_block, else_block, merge_block
        type(branch_result_t) :: then_result, else_result
        integer :: condition_index, n_elseif, i
        integer, allocatable :: then_indices(:)
        logical :: has_more_arms

        n_elseif = 0
        if (allocated(node%elseif_blocks)) n_elseif = size(node%elseif_blocks)
        if (elseif_index == 0) then
            condition_index = node%condition_index
        else
            condition_index = node%elseif_blocks(elseif_index)%condition_index
        end if
        has_more_arms = elseif_index < n_elseif

        call lower_i1_condition(arena, condition_index, context, condition, &
                                error_msg)
        if (len_trim(error_msg) > 0) return

        then_block = create_liric_block(context%session)
        else_block = create_liric_block(context%session)
        merge_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, condition, then_block, &
                                    else_block, error_msg)) return

        allocate(saved_symbols(context%symbol_count))
        do i = 1, context%symbol_count
            saved_symbols(i) = context%symbols(i)
        end do
        saved_symbol_count = context%symbol_count

        if (elseif_index == 0) then
            if (allocated(node%then_body_indices)) then
                then_indices = node%then_body_indices
            else
                allocate(then_indices(0))
            end if
            call lower_if_branch(arena, then_indices, then_block, &
                                 merge_block, context, value, then_result, &
                                 error_msg)
        else
            if (allocated(node%elseif_blocks(elseif_index)%body_indices)) then
                then_indices = node%elseif_blocks(elseif_index)%body_indices
            else
                allocate(then_indices(0))
            end if
            call lower_if_branch(arena, then_indices, then_block, &
                                 merge_block, context, value, &
                                 then_result, error_msg)
        end if
        if (len_trim(error_msg) > 0) return

        do i = 1, saved_symbol_count
            context%symbols(i) = saved_symbols(i)
        end do
        context%symbol_count = saved_symbol_count

        ! The else branch is either the next elseif arm or the final else body.
        if (.not. set_liric_block(context%session, else_block, error_msg)) return
        context%current_block_id = else_block
        context%current_block_terminated = .false.
        if (has_more_arms) then
            call lower_if_arm(arena, node, elseif_index + 1, else_indices, &
                              context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            call snapshot_branch_result(context, else_result)
            if (.not. else_result%terminated) then
                if (.not. emit_liric_br(context%session, merge_block, error_msg)) &
                    return
            end if
        else
            call lower_if_branch(arena, else_indices, else_block, merge_block, &
                                 context, value, else_result, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        do i = 1, saved_symbol_count
            context%symbols(i) = saved_symbols(i)
        end do
        context%symbol_count = saved_symbol_count
        deallocate(saved_symbols)

        ! Array temporaries of one branch are dead after it and must not make
        ! the branches' symbol tables disagree.
        call drop_branch_temporaries(then_result, saved_symbol_count)
        call drop_branch_temporaries(else_result, saved_symbol_count)

        if (then_result%terminated .and. else_result%terminated) then
            context%current_block_terminated = .true.
            call set_empty(error_msg)
            return
        end if

        if (.not. set_liric_block(context%session, merge_block, error_msg)) return
        context%current_block_id = merge_block
        context%current_block_terminated = .false.

        call drop_stale_array_expression_cache(context, saved_symbol_count)
        if (.not. then_result%terminated .and. .not. else_result%terminated) then
            call merge_branch_symbols(context, then_result, else_result, error_msg)
        else if (.not. then_result%terminated) then
            do i = 1, then_result%symbol_count
                context%symbols(i) = then_result%symbols(i)
            end do
            context%symbol_count = then_result%symbol_count
            call set_empty(error_msg)
        else
            do i = 1, else_result%symbol_count
                context%symbols(i) = else_result%symbols(i)
            end do
            context%symbol_count = else_result%symbol_count
            call set_empty(error_msg)
        end if
    end procedure lower_if_arm

    subroutine drop_branch_temporaries(result, base_count)
        type(branch_result_t), intent(inout) :: result
        integer, intent(in) :: base_count

        do while (result%symbol_count > base_count)
            if (index(result%symbols(result%symbol_count)%name, &
                      '__ffc.array.expr.') /= 1) exit
            result%symbol_count = result%symbol_count - 1
        end do
    end subroutine drop_branch_temporaries

    module procedure snapshot_branch_result
        integer :: i

        result%terminated = context%current_block_terminated
        if (allocated(result%symbols)) deallocate(result%symbols)
        allocate(result%symbols(context%symbol_count))
        do i = 1, context%symbol_count
            result%symbols(i) = context%symbols(i)
        end do
        result%symbol_count = context%symbol_count
        result%predecessor_block_id = context%current_block_id
    end procedure snapshot_branch_result

    module procedure lower_if_branch
        integer :: i

        if (.not. set_liric_block(context%session, block_id, error_msg)) return
        context%current_block_id = block_id
        ! The previous arm may have ended in a GOTO; this arm is reachable.
        context%current_block_terminated = .false.

        call lower_statement_list(arena, node_indices, context, value, &
                                  result%terminated, error_msg)
        if (len_trim(error_msg) > 0) return

        if (.not. allocated(result%symbols)) then
            allocate(result%symbols(context%symbol_count))
        end if
        do i = 1, context%symbol_count
            result%symbols(i) = context%symbols(i)
        end do
        result%symbol_count = context%symbol_count
        result%predecessor_block_id = context%current_block_id

        if (.not. result%terminated) then
            if (.not. emit_liric_br(context%session, merge_block, error_msg)) return
        end if

        call set_empty(error_msg)
    end procedure lower_if_branch

    module procedure merge_branch_symbols
        integer :: i

        if (then_result%symbol_count /= else_result%symbol_count) then
            error_msg = 'direct LIRIC session IF cannot merge branch declarations'
            return
        end if

        context%symbol_count = then_result%symbol_count
        do i = 1, then_result%symbol_count
            if (trim(then_result%symbols(i)%name) /= &
                trim(else_result%symbols(i)%name)) then
                error_msg = 'direct LIRIC session IF branch symbols diverged'
                return
            end if

            context%symbols(i) = then_result%symbols(i)
            if (then_result%symbols(i)%value_kind /= &
                else_result%symbols(i)%value_kind) then
                error_msg = 'direct LIRIC session IF branch symbol types diverged'
                return
            end if
            if (same_operand(then_result%symbols(i)%value, &
                             else_result%symbols(i)%value)) then
                context%symbols(i)%value = then_result%symbols(i)%value
            else
                call merge_symbol_value(context, then_result, else_result, i, &
                                        error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            call merge_runtime_state(context, then_result, else_result, i, &
                                     error_msg)
            if (len_trim(error_msg) > 0) return
        end do

        call set_empty(error_msg)
    end procedure merge_branch_symbols

    subroutine merge_runtime_state(context, then_result, else_result, index, &
                                   error_msg)
        !! Allocation and association are run-time state. A static extent the
        !! branches disagree on is dropped so that uses read the descriptor.
        !! A scalar pointer associated in both branches selects its target
        !! address by a phi; other diverging associations have no run-time
        !! representation yet (#950) and are refused rather than resolved to
        !! one branch.
        type(lowering_context_t), intent(inout) :: context
        type(branch_result_t), intent(in) :: then_result, else_result
        integer, intent(in) :: index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: then_address, else_address

        call set_empty(error_msg)
        associate (then_symbol => then_result%symbols(index), &
                   else_symbol => else_result%symbols(index), &
                   merged => context%symbols(index))
            if (merged%is_allocatable .and. &
                then_symbol%allocatable_static_size /= &
                else_symbol%allocatable_static_size) &
                merged%allocatable_static_size = 0
            if (.not. is_data_pointer(merged)) return
            if (same_association(then_symbol, else_symbol)) return
            if (.not. merged%is_array .and. .not. merged%is_derived .and. &
                merged%value_kind /= VALUE_CHARACTER .and. &
                (then_symbol%is_associated .or. else_symbol%is_associated)) then
                ! The target address is selected by a phi; a branch that leaves
                ! the pointer disassociated contributes a null address.
                then_address = null_ptr_operand(context)
                else_address = null_ptr_operand(context)
                if (then_symbol%is_associated .and. then_symbol%has_address) &
                    then_address = then_symbol%address
                if (else_symbol%is_associated .and. else_symbol%has_address) &
                    else_address = else_symbol%address
                if (.not. emit_liric_phi(context%session, then_address, &
                        then_result%predecessor_block_id, else_address, &
                        else_result%predecessor_block_id, merged%address, &
                        error_msg)) return
                merged%is_associated = .true.
                merged%has_address = .true.
                merged%is_reference = .true.
                return
            end if
            call unsupported_feature_error('pointer association', 0, 0, &
                'direct LIRIC session cannot associate pointer '// &
                trim(merged%name)//' differently in IF branches (#950)', &
                error_msg)
        end associate
    end subroutine merge_runtime_state

    logical function is_data_pointer(symbol)
        type(symbol_t), intent(in) :: symbol

        is_data_pointer = symbol%is_pointer .and. .not. symbol%is_proc_pointer &
            .and. .not. symbol%is_allocatable
    end function is_data_pointer

    logical function same_association(left, right)
        !! Two compile-time pointer states designate the same target.
        type(symbol_t), intent(in) :: left, right

        same_association = (left%is_associated .eqv. right%is_associated) .and. &
            (left%has_address .eqv. right%has_address) .and. &
            same_operand(left%address, right%address) .and. &
            same_operand(left%element_address, right%element_address)
    end function same_association

    module procedure enter_loop_state
    !! Symbols whose allocation or association the loop body may change.
    !! Their static extents are dropped before the body is lowered, since
    !! each iteration starts from the state the previous one left.
    integer :: n, i, sym
    character(len=64), allocatable :: names(:)

    allocate (names(8))
    n = 0
    call collect_state_targets(arena, body_indices, names, n)
    allocate (targets(0), entry_symbols(0))
    do i = 1, n
        sym = find_symbol_compat(context, trim(names(i)))
        if (sym <= 0) cycle
        if (any(targets == sym)) cycle
        targets = [targets, sym]
        entry_symbols = [entry_symbols, context%symbols(sym)]
        if (context%symbols(sym)%is_allocatable) &
            context%symbols(sym)%allocatable_static_size = 0
    end do
    end procedure enter_loop_state

    module procedure leave_loop_state
    !! After the loop the state is that of the last iteration, or the
    !! entry state when the body never ran.
    integer :: i, sym

    call set_empty(error_msg)
    do i = 1, size(targets)
        sym = targets(i)
        if (sym > context%symbol_count) cycle
        if (context%symbols(sym)%is_allocatable) &
            context%symbols(sym)%allocatable_static_size = 0
        if (.not. is_data_pointer(context%symbols(sym))) cycle
        if (same_association(entry_symbols(i), context%symbols(sym))) cycle
        call unsupported_feature_error('pointer association', 0, 0, &
            'direct LIRIC session cannot change the association of '// &
            'pointer '//trim(context%symbols(sym)%name)// &
            ' inside a loop (#950)', error_msg)
        return
    end do
    end procedure leave_loop_state

    recursive subroutine collect_state_targets(arena, indices, names, n)
        !! Names a statement list allocates, deallocates, assigns, associates,
        !! nullifies or passes to a subroutine, including nested constructs.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: indices(:)
        character(len=64), allocatable, intent(inout) :: names(:)
        integer, intent(inout) :: n
        integer, allocatable :: args(:)
        character(len=:), allocatable :: err
        integer :: i, j

        do i = 1, size(indices)
            if (.not. node_exists(arena, indices(i))) cycle
            if (is_subroutine_call_statement(arena, indices(i))) then
                call get_subroutine_call_arg_indices(arena, indices(i), args, err)
                if (len_trim(err) == 0 .and. allocated(args)) &
                    call add_targets(args, whole_only=.true.)
                cycle
            end if
            select type (node => arena%entries(indices(i))%node)
            type is (allocate_statement_node)
                if (allocated(node%var_indices)) &
                    call add_targets(node%var_indices)
            type is (deallocate_statement_node)
                if (allocated(node%var_indices)) &
                    call add_targets(node%var_indices)
            type is (nullify_node)
                if (allocated(node%pointer_indices)) &
                    call add_targets(node%pointer_indices)
            type is (pointer_assignment_node)
                call add_targets([node%pointer_index])
            type is (assignment_node)
                call add_targets([node%target_index], whole_only=.true.)
            type is (if_node)
                if (allocated(node%then_body_indices)) call &
                    collect_state_targets(arena, node%then_body_indices, names, n)
                if (allocated(node%elseif_blocks)) then
                    do j = 1, size(node%elseif_blocks)
                        if (allocated(node%elseif_blocks(j)%body_indices)) call &
                            collect_state_targets(arena, &
                            node%elseif_blocks(j)%body_indices, names, n)
                    end do
                end if
                if (allocated(node%else_body_indices)) call &
                    collect_state_targets(arena, node%else_body_indices, names, n)
            type is (do_loop_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (do_while_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (block_construct_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (associate_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (case_block_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (case_default_node)
                if (allocated(node%body_indices)) call &
                    collect_state_targets(arena, node%body_indices, names, n)
            type is (select_case_node)
                if (allocated(node%case_indices)) call &
                    collect_state_targets(arena, node%case_indices, names, n)
                if (node%default_index > 0) call &
                    collect_state_targets(arena, [node%default_index], names, n)
            end select
        end do

    contains

        subroutine add_targets(target_indices, whole_only)
            !! whole_only: only a whole variable can be reallocated by an
            !! assignment or a call, not an element or a section of it.
            integer, intent(in) :: target_indices(:)
            logical, intent(in), optional :: whole_only
            character(len=:), allocatable :: root
            character(len=64), allocatable :: grown(:)
            integer :: k, value_index

            do k = 1, size(target_indices)
                value_index = target_indices(k)
                ! A keyword actual (call f(x=a)) wraps its value.
                if (node_exists(arena, value_index)) then
                    select type (actual => arena%entries(value_index)%node)
                    type is (assignment_node)
                        if (actual%is_keyword_argument) &
                            value_index = actual%value_index
                    end select
                end if
                if (present(whole_only)) then
                    if (whole_only .and. .not. is_identifier(arena, value_index)) &
                        cycle
                end if
                call target_base_name(arena, value_index, root)
                if (len_trim(root) == 0) cycle
                if (n == size(names)) then
                    allocate (grown(2*n))
                    grown(1:n) = names(1:n)
                    call move_alloc(grown, names)
                end if
                n = n + 1
                names(n) = trim(root)
            end do
        end subroutine add_targets
    end subroutine collect_state_targets

    module procedure merge_symbol_value

        select case (then_result%symbols(index)%value_kind)
        case (VALUE_I32, VALUE_LOGICAL)
            if (.not. emit_liric_i32_phi(context%session, &
                                         then_result%symbols(index)%value, &
                                         then_result%predecessor_block_id, &
                                         else_result%symbols(index)%value, &
                                         else_result%predecessor_block_id, &
                                         context%symbols(index)%value, &
                                         error_msg)) return
        case (VALUE_F32, VALUE_F64, VALUE_I64)
            if (.not. emit_liric_phi(context%session, &
                                     then_result%symbols(index)%value, &
                                     then_result%predecessor_block_id, &
                                     else_result%symbols(index)%value, &
                                     else_result%predecessor_block_id, &
                                     context%symbols(index)%value, &
                                     error_msg)) return
        case (VALUE_CHARACTER)
            ! Both deferred-length and fixed-length character symbols carry
            ! their current data pointer as the SSA %value field.  Print
            ! and concat sites read %value directly, so we need a phi on
            ! the pointer in the merge block; otherwise downstream uses
            ! pull an SSA value that is only defined in one predecessor.
            ! For deferred-length characters, the (data_ptr, length)
            ! allocas remain shared across branches, so deferred_data /
            ! deferred_length stay valid in then_result.
            if (.not. emit_liric_phi(context%session, &
                                     then_result%symbols(index)%value, &
                                     then_result%predecessor_block_id, &
                                     else_result%symbols(index)%value, &
                                     else_result%predecessor_block_id, &
                                     context%symbols(index)%value, &
                                     error_msg)) return
            context%symbols(index)%is_deferred_character = &
                then_result%symbols(index)%is_deferred_character
            context%symbols(index)%is_runtime_fixed_character = &
                then_result%symbols(index)%is_runtime_fixed_character
            context%symbols(index)%deferred_data = &
                then_result%symbols(index)%deferred_data
            context%symbols(index)%deferred_length = &
                then_result%symbols(index)%deferred_length
            context%symbols(index)%has_character_ownership = &
                then_result%symbols(index)%has_character_ownership
            context%symbols(index)%deferred_capacity = &
                then_result%symbols(index)%deferred_capacity
            context%symbols(index)%deferred_storage = &
                then_result%symbols(index)%deferred_storage
            context%symbols(index)%character_length = &
                then_result%symbols(index)%character_length
            context%symbols(index)%has_character_value = &
                then_result%symbols(index)%has_character_value
        case (VALUE_DERIVED)
            ! Derived-type symbols hold their storage in element_address (a
            ! stable alloca emitted at declaration time).  Both branches store
            ! into that same address, so the symbol value field is not used
            ! and no phi is needed; just adopt the then-branch snapshot.
            context%symbols(index) = then_result%symbols(index)
        case default
            error_msg = 'direct LIRIC session IF cannot merge unknown symbol kind'
            return
        end select

        call set_empty(error_msg)
    end procedure merge_symbol_value

    module procedure same_operand

        same_operand = lhs%kind == rhs%kind .and. lhs%payload == rhs%payload &
                       .and. lhs%global_offset == rhs%global_offset
    end procedure same_operand

    module procedure lower_pause
        character(len=:), allocatable :: msg_text, banner
        type(lr_operand_desc_t) :: fa(3), fmtop, msgop, ch, is_eof
        type(lr_operand_desc_t) :: eof_imm
        integer(c_int32_t) :: fmt_gid, msg_gid
        integer(c_int32_t) :: exit_block, resume_block
        character(len=64) :: gname

        call set_empty(error_msg)
        banner = 'To resume execution, type go.  '// &
                 'Other input will terminate the job.'//achar(10)
        if (allocated(node%pause_message)) then
            call strip_literal_quotes(node%pause_message, msg_text)
        else
            msg_text = ''
        end if

        ! Banner string and format. The format prints "PAUSE <msg>" plus the
        ! resume line; the message rides as a %s argument (empty when absent, so
        ! the no-message form is "PAUSE " with its trailing space, as gfortran).
        context%string_literal_count = context%string_literal_count + 1
        gname = ffc_unit_global_name( &
            context, 'pause.msg.', context%string_literal_count)
        call create_printf_format_global(context%session, trim(gname), &
                                         msg_text, msg_gid, error_msg)
        if (len_trim(error_msg) > 0) return
        msgop = printf_format_ptr(context%session, msg_gid)
        context%string_literal_count = context%string_literal_count + 1
        gname = ffc_unit_global_name( &
            context, 'pause.fmt.', context%string_literal_count)
        call create_printf_format_global(context%session, trim(gname), &
                                         'PAUSE %s'//achar(10)//banner, fmt_gid, &
                                         error_msg)
        if (len_trim(error_msg) > 0) return
        fmtop = printf_format_ptr(context%session, fmt_gid)
        fa(1) = i32_immediate(context%session, 2_c_int64_t)
        fa(2) = fmtop
        fa(3) = msgop
        if (.not. emit_dprintf(context%session, fa, error_msg)) return

        ! getchar(); branch on EOF.
        if (.not. emit_getchar(context%session, ch, error_msg)) return
        eof_imm = i32_immediate(context%session, -1_c_int64_t)
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, ch, eof_imm, &
                                      is_eof, error_msg)) return
        exit_block = create_liric_block(context%session)
        resume_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, is_eof, exit_block, &
                                    resume_block, error_msg)) return

        if (.not. set_liric_block(context%session, exit_block, error_msg)) return
        context%current_block_id = exit_block
        if (.not. emit_exit(context%session, &
                            i32_immediate(context%session, 0_c_int64_t), &
                            error_msg)) return
        ! exit() does not return; close the block with an unreachable branch back
        ! to the resume path so the function stays well formed.
        if (.not. emit_liric_br(context%session, resume_block, error_msg)) return

        if (.not. set_liric_block(context%session, resume_block, error_msg)) return
        context%current_block_id = resume_block
        context%current_block_terminated = .false.
        call set_empty(error_msg)
    end procedure lower_pause
end submodule session_program_lowering_control
