submodule (session_program_lowering_impl) session_program_lowering_formatted_output
    !! Formatted PRINT and WRITE, and formatted and list-directed READ,
    !! through the runtime transfer interpreter (_ffc_fmt_* and _ffc_rd_* in
    !! runtime/ffc_runtime.c). The format is passed as text, so literal
    !! formats, FORMAT statements and character-variable formats share one
    !! path, and edit-descriptor semantics live in one place.
    use ast_nodes_io, only: format_statement_node
    implicit none

    ! Transfer modes of an I/O list item.
    integer, parameter :: TRANSFER_WRITE = 1, TRANSFER_READ = 2, &
                          TRANSFER_UF_WRITE = 3, TRANSFER_UF_READ = 4

contains

    module procedure runtime_formatted_print_applies
    integer :: i

    applies = .false.
    if (.not. allocated(node%format_spec)) return
    if (len_trim(node%format_spec) == 0) return
    ! List-directed output to standard output keeps its own lowering for
    ! now, which handles more array expressions.
    if (trim(node%format_spec) == '*') return
    if (.not. format_name_is_character(node%format_spec, context)) return
    if (allocated(node%expression_indices)) then
        do i = 1, size(node%expression_indices)
            if (.not. runtime_format_item_supported(arena, &
                    node%expression_indices(i), context)) return
        end do
    end if
    applies = .true.
    end procedure runtime_formatted_print_applies

    module procedure lower_runtime_formatted_print
    type(lr_operand_desc_t) :: fmt_ptr, fmt_len
    type(lr_operand_desc_t) :: args(4)

    call set_empty(error_msg)
    call transfer_format_operands(arena, node_index, node%format_spec, 0, 0, &
                                  context, fmt_ptr, fmt_len, error_msg)
    if (len_trim(error_msg) > 0) return
    args(1) = i32_immediate(context%session, 6_c_int64_t)
    args(2) = fmt_ptr
    args(3) = fmt_len
    args(4) = i32_immediate(context%session, 1_c_int64_t)
    if (.not. emit_void_call(context%session, '_ffc_fmt_begin', args, &
                             error_msg)) return
    call emit_runtime_format_items(arena, node%expression_indices, &
                                   context, error_msg)
    if (len_trim(error_msg) > 0) return
    call emit_runtime_format_end(context, error_msg)
    end procedure lower_runtime_formatted_print

    module procedure runtime_formatted_write_applies
    character(len=:), allocatable :: advance
    integer :: i, unit_node

    applies = .false.
    if (allocated(node%namelist_group)) then
        if (len_trim(node%namelist_group) > 0) return
    end if
    if (node%format_expr_index <= 0) then
        if (.not. allocated(node%format_spec)) return
        if (len_trim(node%format_spec) == 0) return
        if (trim(node%format_spec) == '*' .and. &
            is_stdout_unit_text(node%unit_spec)) return
        if (.not. format_name_is_character(node%format_spec, context)) return
    end if
    if (allocated(node%specifiers)) then
        do i = 1, size(node%specifiers)
            if (.not. allocated(node%specifiers(i)%name)) return
            select case (node%specifiers(i)%name)
            case ('unit', 'fmt', 'iostat', 'iomsg', 'advance')
            case default
                return
            end select
        end do
    end if
    advance = write_advance_text(node)
    if (len(advance) > 0 .and. advance /= 'yes' .and. advance /= 'no') &
        return
    unit_node = write_specifier_node(node, 'unit')
    if (unit_node > 0 .and. .not. is_stdout_unit_text(node%unit_spec)) then
        if (expression_value_rank(arena, unit_node, context) /= 0) return
        if (is_character_operand(arena, unit_node, context)) then
            if (advance == 'no') return
        else if (expression_value_kind(arena, unit_node, context, &
                                       VALUE_I32) /= VALUE_I32) then
            return
        end if
    else if (.not. is_stdout_unit_text(node%unit_spec)) then
        return
    end if
    if (allocated(node%arg_indices)) then
        do i = 1, size(node%arg_indices)
            if (.not. runtime_format_item_supported(arena, &
                    node%arg_indices(i), context)) return
        end do
    end if
    applies = .true.
    end procedure runtime_formatted_write_applies

    module procedure lower_runtime_formatted_write
    type(lr_operand_desc_t) :: fmt_ptr, fmt_len, unit_op, buf_ptr, buf_len
    type(lr_operand_desc_t) :: args(4), iargs(5)
    character(len=:), allocatable :: format_spec
    integer :: unit_node, format_node

    call set_empty(error_msg)
    format_spec = ''
    if (allocated(node%format_spec)) format_spec = node%format_spec
    format_node = node%format_expr_index
    if (format_node <= 0) format_node = write_specifier_node(node, 'fmt')
    call transfer_format_operands(arena, node_index, format_spec, &
                                  node%format_expr_index, format_node, &
                                  context, fmt_ptr, fmt_len, error_msg)
    if (len_trim(error_msg) > 0) return
    unit_node = write_specifier_node(node, 'unit')
    if (unit_node > 0 .and. .not. is_stdout_unit_text(node%unit_spec)) then
        if (is_character_operand(arena, unit_node, context)) then
            call char_expr_operands(arena, unit_node, context, buf_ptr, &
                                    buf_len, error_msg)
            if (len_trim(error_msg) > 0) return
            iargs(1) = buf_ptr
            if (.not. emit_liric_i32_to_i64(context%session, buf_len, &
                    iargs(2), error_msg, sign_extend=.true.)) return
            iargs(3) = i64_immediate(context%session, 1_c_int64_t)
            iargs(4) = fmt_ptr
            iargs(5) = fmt_len
            if (.not. emit_void_call(context%session, &
                    '_ffc_fmt_begin_internal', iargs, error_msg)) return
            call emit_runtime_format_items(arena, node%arg_indices, &
                                           context, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_runtime_format_end(context, error_msg)
            if (len_trim(error_msg) > 0) return
            call store_write_iostat_success(node, context, error_msg)
            return
        end if
        call lower_expression_by_kind(arena, unit_node, context, VALUE_I32, &
                                      unit_op, error_msg)
        if (len_trim(error_msg) > 0) return
    else
        unit_op = i32_immediate(context%session, 6_c_int64_t)
    end if
    args(1) = unit_op
    args(2) = fmt_ptr
    args(3) = fmt_len
    if (write_advance_text(node) == 'no') then
        args(4) = i32_immediate(context%session, 0_c_int64_t)
    else
        args(4) = i32_immediate(context%session, 1_c_int64_t)
    end if
    if (.not. emit_void_call(context%session, '_ffc_fmt_begin', args, &
                             error_msg)) return
    call emit_runtime_format_items(arena, node%arg_indices, context, &
                                   error_msg)
    if (len_trim(error_msg) > 0) return
    call emit_runtime_format_end(context, error_msg)
    if (len_trim(error_msg) > 0) return
    call store_write_iostat_success(node, context, error_msg)
    end procedure lower_runtime_formatted_write

    module procedure runtime_read_applies
    integer :: i, unit_node

    applies = .false.
    if (allocated(node%namelist_group)) then
        if (len_trim(node%namelist_group) > 0) return
    end if
    if (node%format_expr_index <= 0) then
        if (.not. allocated(node%format_spec)) return
        if (len_trim(node%format_spec) == 0) return
        if (.not. format_name_is_character(node%format_spec, context)) return
    end if
    if (allocated(node%specifiers)) then
        do i = 1, size(node%specifiers)
            if (.not. allocated(node%specifiers(i)%name)) return
            select case (node%specifiers(i)%name)
            case ('unit', 'fmt', 'iostat', 'iomsg', 'end', 'err')
            case default
                return
            end select
        end do
    end if
    unit_node = read_specifier_node(node, 'unit')
    if (unit_node > 0 .and. .not. is_stdin_unit_text(node%unit_spec)) then
        if (expression_value_rank(arena, unit_node, context) /= 0) return
        if (.not. is_character_operand(arena, unit_node, context)) then
            if (expression_value_kind(arena, unit_node, context, &
                                      VALUE_I32) /= VALUE_I32) return
        end if
    else if (.not. is_stdin_unit_text(node%unit_spec)) then
        return
    end if
    if (allocated(node%var_indices)) then
        do i = 1, size(node%var_indices)
            if (.not. runtime_read_item_supported(arena, node%var_indices(i), &
                                                  context)) return
        end do
    end if
    applies = .true.
    end procedure runtime_read_applies

    module procedure lower_runtime_read
    type(lr_operand_desc_t) :: fmt_ptr, fmt_len, unit_op, buf_ptr, buf_len
    type(lr_operand_desc_t) :: args(4), iargs(6), status, handles
    type(lr_operand_desc_t), allocatable :: noargs(:)
    character(len=:), allocatable :: format_spec, iostat_name, iomsg_name
    character(len=:), allocatable :: end_label, err_label
    integer :: unit_node, format_node, i
    logical :: internal

    call set_empty(error_msg)
    internal = .false.
    iostat_name = ''
    iomsg_name = ''
    end_label = ''
    err_label = ''
    if (allocated(node%io_control_list)) then
        call io_control_value(node%io_control_list, 'iostat', iostat_name)
        call io_control_value(node%io_control_list, 'iomsg', iomsg_name)
        call io_control_value(node%io_control_list, 'end', end_label)
        call io_control_value(node%io_control_list, 'err', err_label)
    end if
    if (len_trim(iostat_name) > 0 .or. len_trim(end_label) > 0 .or. &
        len_trim(err_label) > 0) then
        handles = i32_immediate(context%session, 1_c_int64_t)
    else
        handles = i32_immediate(context%session, 0_c_int64_t)
    end if
    format_spec = ''
    if (allocated(node%format_spec)) format_spec = node%format_spec
    format_node = node%format_expr_index
    if (format_node <= 0) format_node = read_specifier_node(node, 'fmt')
    call transfer_format_operands(arena, node_index, format_spec, &
                                  node%format_expr_index, format_node, &
                                  context, fmt_ptr, fmt_len, error_msg)
    if (len_trim(error_msg) > 0) return
    unit_node = read_specifier_node(node, 'unit')
    if (unit_node > 0 .and. .not. is_stdin_unit_text(node%unit_spec)) then
        if (is_character_operand(arena, unit_node, context)) then
            call char_expr_operands(arena, unit_node, context, buf_ptr, &
                                    buf_len, error_msg)
            if (len_trim(error_msg) > 0) return
            iargs(1) = buf_ptr
            if (.not. emit_liric_i32_to_i64(context%session, buf_len, &
                    iargs(2), error_msg, sign_extend=.true.)) return
            iargs(3) = i64_immediate(context%session, 1_c_int64_t)
            iargs(4) = fmt_ptr
            iargs(5) = fmt_len
            iargs(6) = handles
            if (.not. emit_void_call(context%session, &
                    '_ffc_rd_begin_internal', iargs, error_msg)) return
            internal = .true.
        else
            call lower_expression_by_kind(arena, unit_node, context, &
                                          VALUE_I32, unit_op, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
    else
        unit_op = i32_immediate(context%session, 5_c_int64_t)
    end if
    if (.not. internal) then
        args(1) = unit_op
        args(2) = fmt_ptr
        args(3) = fmt_len
        args(4) = handles
        if (.not. emit_void_call(context%session, '_ffc_rd_begin', args, &
                                 error_msg)) return
    end if
    if (allocated(node%var_indices)) then
        do i = 1, size(node%var_indices)
            call emit_runtime_transfer_item(arena, node%var_indices(i), &
                                            context, TRANSFER_READ, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end if
    allocate (noargs(0))
    if (.not. emit_i32_call(context%session, '_ffc_rd_end', noargs, status, &
                            error_msg)) return
    call store_io_status(context, iostat_name, iomsg_name, status, error_msg)
    if (len_trim(error_msg) > 0) return
    call branch_on_read_status(context, node, end_label, LR_CMP_EQ, -1, &
                               status, error_msg)
    if (len_trim(error_msg) > 0) return
    call branch_on_read_status(context, node, err_label, LR_CMP_SGT, 0, &
                               status, error_msg)
    end procedure lower_runtime_read

    module procedure runtime_uf_write_applies
    integer :: i

    applies = .false.
    if (.not. unformatted_control(node%format_spec, node%format_expr_index, &
                                  node%namelist_group, node%unit_spec)) return
    if (.not. unformatted_specifiers_ok(node%specifiers)) return
    if (write_specifier_node(node, 'unit') <= 0) return
    if (.not. unit_is_integer(arena, write_specifier_node(node, 'unit'), &
                              context)) return
    if (allocated(node%arg_indices)) then
        do i = 1, size(node%arg_indices)
            if (.not. runtime_format_item_supported(arena, &
                    node%arg_indices(i), context)) return
        end do
    end if
    applies = .true.
    end procedure runtime_uf_write_applies

    module procedure runtime_uf_read_applies
    integer :: i

    applies = .false.
    if (.not. unformatted_control(node%format_spec, node%format_expr_index, &
                                  node%namelist_group, node%unit_spec)) return
    if (.not. unformatted_specifiers_ok(node%specifiers)) return
    if (read_specifier_node(node, 'unit') <= 0) return
    if (.not. unit_is_integer(arena, read_specifier_node(node, 'unit'), &
                              context)) return
    if (allocated(node%var_indices)) then
        do i = 1, size(node%var_indices)
            if (.not. runtime_read_item_supported(arena, node%var_indices(i), &
                                                  context)) return
        end do
    end if
    applies = .true.
    end procedure runtime_uf_read_applies

    module procedure lower_runtime_uf_write
    integer :: i

    call begin_unformatted(arena, write_specifier_node(node, 'unit'), .true., &
                           node%io_control_list, context, error_msg)
    if (len_trim(error_msg) > 0) return
    if (allocated(node%arg_indices)) then
        do i = 1, size(node%arg_indices)
            call emit_runtime_transfer_item(arena, node%arg_indices(i), &
                                            context, TRANSFER_UF_WRITE, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end if
    call end_unformatted(node%io_control_list, context, error_msg)
    end procedure lower_runtime_uf_write

    module procedure lower_runtime_uf_read
    type(lr_operand_desc_t) :: status
    character(len=:), allocatable :: end_label, err_label
    integer :: i

    call begin_unformatted(arena, read_specifier_node(node, 'unit'), .false., &
                           node%io_control_list, context, error_msg)
    if (len_trim(error_msg) > 0) return
    if (allocated(node%var_indices)) then
        do i = 1, size(node%var_indices)
            call emit_runtime_transfer_item(arena, node%var_indices(i), &
                                            context, TRANSFER_UF_READ, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end if
    call end_unformatted(node%io_control_list, context, error_msg, status)
    if (len_trim(error_msg) > 0) return
    end_label = ''
    err_label = ''
    if (allocated(node%io_control_list)) then
        call io_control_value(node%io_control_list, 'end', end_label)
        call io_control_value(node%io_control_list, 'err', err_label)
    end if
    call branch_on_read_status(context, node, end_label, LR_CMP_EQ, -1, &
                               status, error_msg)
    if (len_trim(error_msg) > 0) return
    call branch_on_read_status(context, node, err_label, LR_CMP_SGT, 0, &
                               status, error_msg)
    end procedure lower_runtime_uf_read

    logical function unformatted_control(format_spec, format_expr, group, &
                                         unit_spec) result(ok)
        ! A data transfer without format or namelist group is unformatted
        ! (F2018 12.6.2.1). Standard input and output are formatted.
        character(len=:), allocatable, intent(in) :: format_spec, group
        character(len=:), allocatable, intent(in) :: unit_spec
        integer, intent(in) :: format_expr

        ok = .false.
        if (format_expr > 0) return
        if (allocated(format_spec)) then
            if (len_trim(format_spec) > 0) return
        end if
        if (allocated(group)) then
            if (len_trim(group) > 0) return
        end if
        if (.not. allocated(unit_spec)) return
        if (trim(adjustl(unit_spec)) == '*') return
        ok = .true.
    end function unformatted_control

    logical function unformatted_specifiers_ok(specifiers) result(ok)
        type(io_specifier_t), allocatable, intent(in) :: specifiers(:)
        integer :: i

        ok = .true.
        if (.not. allocated(specifiers)) return
        do i = 1, size(specifiers)
            ok = .false.
            if (.not. allocated(specifiers(i)%name)) return
            select case (specifiers(i)%name)
                ! ASYNCHRONOUS= permits, but does not require, a deferred
                ! transfer (F2018 12.6.2.5).
            case ('unit', 'iostat', 'iomsg', 'end', 'err', 'asynchronous')
            case default
                return
            end select
            ok = .true.
        end do
    end function unformatted_specifiers_ok

    logical function unit_is_integer(arena, unit_node, context) result(ok)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: unit_node
        type(lowering_context_t), intent(in) :: context

        ok = .false.
        if (expression_value_rank(arena, unit_node, context) /= 0) return
        if (is_character_operand(arena, unit_node, context)) return
        ok = expression_value_kind(arena, unit_node, context, VALUE_I32) == &
             VALUE_I32
    end function unit_is_integer

    subroutine begin_unformatted(arena, unit_node, write, control_list, &
                                 context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: unit_node
        logical, intent(in) :: write
        character(len=:), allocatable, intent(in) :: control_list
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: iostat_name, end_label, err_label
        type(lr_operand_desc_t) :: args(3)
        logical :: handles

        call set_empty(error_msg)
        iostat_name = ''
        end_label = ''
        err_label = ''
        if (allocated(control_list)) then
            call io_control_value(control_list, 'iostat', iostat_name)
            call io_control_value(control_list, 'end', end_label)
            call io_control_value(control_list, 'err', err_label)
        end if
        handles = len_trim(iostat_name) > 0 .or. len_trim(end_label) > 0 .or. &
                  len_trim(err_label) > 0
        call lower_expression_by_kind(arena, unit_node, context, VALUE_I32, &
                                      args(1), error_msg)
        if (len_trim(error_msg) > 0) return
        args(2) = i32_immediate(context%session, &
                                merge(1_c_int64_t, 0_c_int64_t, write))
        args(3) = i32_immediate(context%session, &
                                merge(1_c_int64_t, 0_c_int64_t, handles))
        if (.not. emit_void_call(context%session, '_ffc_uf_begin', args, &
                                 error_msg)) return
    end subroutine begin_unformatted

    subroutine end_unformatted(control_list, context, error_msg, status)
        character(len=:), allocatable, intent(in) :: control_list
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), intent(out), optional :: status
        type(lr_operand_desc_t), allocatable :: noargs(:)
        type(lr_operand_desc_t) :: result
        character(len=:), allocatable :: iostat_name, iomsg_name

        allocate (noargs(0))
        if (.not. emit_i32_call(context%session, '_ffc_uf_end', noargs, result, &
                                error_msg)) return
        if (present(status)) status = result
        iostat_name = ''
        iomsg_name = ''
        if (allocated(control_list)) then
            call io_control_value(control_list, 'iostat', iostat_name)
            call io_control_value(control_list, 'iomsg', iomsg_name)
        end if
        call store_io_status(context, iostat_name, iomsg_name, result, error_msg)
    end subroutine end_unformatted

    logical function format_name_is_character(spec, context) result(ok)
        ! A bare name in the format position may also be a NAMELIST group
        ! (F2018 12.6.2.1), which takes the namelist lowering instead.
        character(len=*), intent(in) :: spec
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: text
        integer :: sym

        ok = .true.
        text = trim(adjustl(spec))
        if (text == '*') return
        if (scan(text(1:1), '0123456789(''"') > 0) return
        sym = find_symbol_compat(context, text)
        ok = sym > 0
        if (ok) ok = context%symbols(sym)%value_kind == VALUE_CHARACTER
    end function format_name_is_character

    logical function is_stdin_unit_text(unit_spec) result(is_stdin)
        character(len=:), allocatable, intent(in) :: unit_spec

        is_stdin = .false.
        if (.not. allocated(unit_spec)) return
        is_stdin = trim(adjustl(unit_spec)) == '*'
    end function is_stdin_unit_text

    integer function read_specifier_node(node, name) result(index)
        type(read_statement_node), intent(in) :: node
        character(len=*), intent(in) :: name
        integer :: i

        index = 0
        if (.not. allocated(node%specifiers)) return
        do i = 1, size(node%specifiers)
            if (.not. allocated(node%specifiers(i)%name)) cycle
            if (node%specifiers(i)%name == name) then
                index = node%specifiers(i)%value_node_index
                return
            end if
        end do
    end function read_specifier_node

    recursive logical function runtime_read_item_supported(arena, item, &
                                                           context) &
            result(supported)
        ! Scalar variables of intrinsic type, elements of default integer and
        ! real arrays, whole contiguous arrays and implied-dos of these. A
        ! character variable needs a declared length.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        type(array_section_info_t) :: info
        character(len=:), allocatable :: name, error_msg
        integer :: sym, vk

        supported = .false.
        if (.not. node_exists(arena, item)) return
        select type (n => arena%entries(item)%node)
        type is (io_implied_do_node)
            supported = implied_do_items_supported(arena, n, context, .true.)
            return
        end select
        if (whole_array_item_symbol(arena, item, context) > 0 .or. &
            constant_section_item(arena, item, context, info)) then
            supported = .true.
            return
        end if
        if (is_identifier(arena, item)) then
            call get_identifier_name(arena, item, name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = resolve_symbol_at_node(context, item, name)
            if (sym <= 0) return
            associate (s => context%symbols(sym))
                if (s%is_array .or. s%is_parameter .or. s%is_derived) return
                if (s%is_pointer .or. s%is_allocatable) return
                select case (s%value_kind)
                case (VALUE_CHARACTER)
                    supported = .not. s%is_deferred_character .and. &
                                .not. s%is_runtime_fixed_character .and. &
                                s%character_length > 0
                case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64, VALUE_F32, &
                        VALUE_F64, VALUE_LOGICAL)
                    supported = .true.
                end select
            end associate
            return
        end if
        select type (n => arena%entries(item)%node)
        type is (call_or_subscript_node)
            ! FortFront does not mark element references inside an
            ! implied-do as array accesses, so the symbol decides.
            if (.not. allocated(n%name)) return
            sym = find_symbol_compat(context, n%name)
            if (sym <= 0) return
            if (.not. context%symbols(sym)%is_array) return
            if (expression_value_rank(arena, item, context) /= 0) return
            vk = context%symbols(sym)%value_kind
            supported = vk == VALUE_I32 .or. vk == VALUE_F32 .or. &
                        vk == VALUE_F64
        end select
    end function runtime_read_item_supported

    subroutine emit_runtime_read_item(arena, item, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        type(lr_operand_desc_t) :: address
        integer :: sym, vk

        call set_empty(error_msg)
        if (is_identifier(arena, item)) then
            call get_identifier_name(arena, item, name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = resolve_symbol_at_node(context, item, name)
            if (context%symbols(sym)%value_kind == VALUE_CHARACTER) then
                call read_fixed_character_symbol(context, sym, error_msg)
                return
            end if
            call scalar_symbol_address(context, sym, address, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_read_call(context, context%symbols(sym)%value_kind, &
                                address, error_msg)
            if (len_trim(error_msg) > 0) return
            call reload_scalar_symbol(context, sym, error_msg)
            return
        end if
        select type (n => arena%entries(item)%node)
        type is (call_or_subscript_node)
            sym = find_symbol_compat(context, n%name)
            vk = context%symbols(sym)%value_kind
            if (vk == VALUE_I32) then
                call lower_i32_array_element_address(arena, n, context, &
                                                     address, error_msg)
            else
                call lower_array_element_address_for_kind(arena, n, context, &
                                                          vk, address, &
                                                          error_msg)
            end if
            if (len_trim(error_msg) > 0) return
            call emit_read_call(context, vk, address, error_msg)
        end select
    end subroutine emit_runtime_read_item

    subroutine emit_read_call(context, vk, address, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        type(lr_operand_desc_t), intent(in) :: address
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(2)
        character(len=:), allocatable :: entry
        integer :: kind_bytes

        select case (vk)
        case (VALUE_F32)
            entry = '_ffc_rd_real'
            kind_bytes = 4
        case (VALUE_F64)
            entry = '_ffc_rd_real'
            kind_bytes = 8
        case (VALUE_LOGICAL)
            entry = '_ffc_rd_logical'
            kind_bytes = 4
        case (VALUE_I8)
            entry = '_ffc_rd_int'
            kind_bytes = 1
        case (VALUE_I16)
            entry = '_ffc_rd_int'
            kind_bytes = 2
        case (VALUE_I64)
            entry = '_ffc_rd_int'
            kind_bytes = 8
        case default
            entry = '_ffc_rd_int'
            kind_bytes = 4
        end select
        args(1) = address
        args(2) = i32_immediate(context%session, int(kind_bytes, c_int64_t))
        if (.not. emit_void_call(context%session, entry, args, error_msg)) return
        call set_empty(error_msg)
    end subroutine emit_read_call

    subroutine scalar_symbol_address(context, sym, address, error_msg)
        ! The storage of a scalar read target. A register-held local gets a
        ! stack slot seeded with its current value, since a null value or an
        ! earlier failure must leave the variable unchanged.
        use liric_session_memory_bindings, only: emit_i8_alloca, &
            emit_i16_alloca, emit_i8_store, emit_i16_store
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        type(lr_operand_desc_t), intent(out) :: address
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: previous
        logical :: ok

        call set_empty(error_msg)
        if (context%symbols(sym)%has_address) then
            address = context%symbols(sym)%address
            return
        end if
        previous = context%symbols(sym)%value
        select case (context%symbols(sym)%value_kind)
        case (VALUE_I8)
            ok = emit_i8_alloca(context%session, address, error_msg)
            if (ok) ok = emit_i8_store(context%session, previous, address, &
                                       error_msg)
        case (VALUE_I16)
            ok = emit_i16_alloca(context%session, address, error_msg)
            if (ok) ok = emit_i16_store(context%session, previous, address, &
                                        error_msg)
        case (VALUE_I64)
            ok = emit_i64_alloca(context%session, address, error_msg)
            if (ok) ok = emit_i64_store(context%session, previous, address, &
                                        error_msg)
        case (VALUE_F32)
            ok = emit_liric_f32_alloca(context%session, address, error_msg)
            if (ok) ok = emit_liric_f32_store(context%session, previous, &
                                              address, error_msg)
        case (VALUE_F64)
            ok = emit_liric_f64_alloca(context%session, address, error_msg)
            if (ok) ok = emit_liric_f64_store(context%session, previous, &
                                              address, error_msg)
        case default
            ok = emit_i32_alloca(context%session, address, error_msg)
            if (ok) ok = emit_i32_store(context%session, previous, address, &
                                        error_msg)
        end select
        if (.not. ok) return
        context%symbols(sym)%address = address
        context%symbols(sym)%has_address = .true.
        context%symbols(sym)%is_reference = .true.
        call set_empty(error_msg)
    end subroutine scalar_symbol_address

    subroutine reload_scalar_symbol(context, sym, error_msg)
        use liric_session_memory_bindings, only: emit_i8_load, emit_i16_load
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        logical :: ok

        associate (s => context%symbols(sym))
            select case (s%value_kind)
            case (VALUE_I8)
                ok = emit_i8_load(context%session, s%address, value, error_msg)
            case (VALUE_I16)
                ok = emit_i16_load(context%session, s%address, value, error_msg)
            case (VALUE_I64)
                ok = emit_i64_load(context%session, s%address, value, error_msg)
            case (VALUE_F32)
                ok = emit_liric_f32_load(context%session, s%address, value, &
                                         error_msg)
            case (VALUE_F64)
                ok = emit_liric_f64_load(context%session, s%address, value, &
                                         error_msg)
            case default
                ok = emit_i32_load(context%session, s%address, value, error_msg)
            end select
        end associate
        if (.not. ok) return
        context%symbols(sym)%value = value
        call set_empty(error_msg)
    end subroutine reload_scalar_symbol

    subroutine read_fixed_character_symbol(context, sym, error_msg, &
                                           unformatted)
        ! The runtime fills a copy of the current value, which the ordinary
        ! fixed-length assignment then stores, so a null value keeps it.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in), optional :: unformatted
        type(lr_operand_desc_t) :: buf, length, args(2)
        integer :: n

        n = context%symbols(sym)%character_length
        length = i32_immediate(context%session, int(n, c_int64_t))
        if (.not. emit_alloca_bytes(context%session, &
                i64_immediate(context%session, int(n + 1, c_int64_t)), buf, &
                error_msg)) return
        if (context%symbols(sym)%has_character_value) then
            if (.not. emit_memcpy(context%session, buf, &
                    context%symbols(sym)%value, &
                    i64_immediate(context%session, int(n, c_int64_t)), &
                    error_msg)) return
        else
            call fill_spaces(context, buf, length, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        args(1) = buf
        args(2) = i64_immediate(context%session, int(n, c_int64_t))
        if (present(unformatted)) then
            if (.not. emit_void_call(context%session, '_ffc_uf_item', args, &
                                     error_msg)) return
        else
            if (.not. emit_void_call(context%session, '_ffc_rd_char', args, &
                                     error_msg)) return
        end if
        call store_fixed_character_value(context, sym, buf, length, error_msg)
    end subroutine read_fixed_character_symbol

    subroutine branch_on_read_status(context, node, label, predicate, &
                                     threshold, status, error_msg)
        ! END= and ERR= transfer control to their statement label when the
        ! status shows end of file or an error.
        type(lowering_context_t), intent(inout) :: context
        type(read_statement_node), intent(in) :: node
        character(len=*), intent(in) :: label
        integer, intent(in) :: predicate, threshold
        type(lr_operand_desc_t), intent(in) :: status
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: taken
        integer(c_int32_t) :: target_block, continue_block
        logical :: found

        call set_empty(error_msg)
        if (len_trim(label) == 0) return
        if (.not. context%in_labeled_body) then
            call unsupported_feature_error('read statement', node%line, &
                node%column, 'END= and ERR= labels are only lowered inside '// &
                'a labeled program body', error_msg)
            return
        end if
        target_block = find_label_block(context, trim(label), found)
        if (.not. found) then
            error_msg = 'read branch targets undefined statement label: '// &
                        trim(label)
            return
        end if
        if (.not. emit_liric_i32_icmp(context%session, predicate, status, &
                i32_immediate(context%session, int(threshold, c_int64_t)), &
                taken, error_msg)) return
        continue_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, taken, target_block, &
                                     continue_block, error_msg)) return
        if (.not. set_liric_block(context%session, continue_block, error_msg)) &
            return
        context%current_block_id = continue_block
        context%current_block_terminated = .false.
    end subroutine branch_on_read_status

    logical function is_stdout_unit_text(unit_spec) result(is_stdout)
        character(len=:), allocatable, intent(in) :: unit_spec

        is_stdout = .false.
        if (.not. allocated(unit_spec)) return
        is_stdout = trim(adjustl(unit_spec)) == '*' .or. &
                    unit_spec_is_output_unit(trim(adjustl(unit_spec)))
    end function is_stdout_unit_text

    integer function write_specifier_node(node, name) result(index)
        type(write_statement_node), intent(in) :: node
        character(len=*), intent(in) :: name
        integer :: i

        index = 0
        if (.not. allocated(node%specifiers)) return
        do i = 1, size(node%specifiers)
            if (.not. allocated(node%specifiers(i)%name)) cycle
            if (node%specifiers(i)%name == name) then
                index = node%specifiers(i)%value_node_index
                return
            end if
        end do
    end function write_specifier_node

    function write_advance_text(node) result(advance)
        ! ADVANCE= as lower-case text without quotes, or '' when absent. A
        ! value that is not a character constant comes back verbatim, so the
        ! caller sees it is neither 'yes' nor 'no'.
        type(write_statement_node), intent(in) :: node
        character(len=:), allocatable :: advance
        character(len=:), allocatable :: raw
        integer :: i, n

        advance = ''
        if (.not. allocated(node%io_control_list)) return
        call io_control_value(node%io_control_list, 'advance', raw)
        raw = trim(adjustl(raw))
        n = len(raw)
        if (n == 0) return
        if (n >= 2 .and. (raw(1:1) == '''' .or. raw(1:1) == '"') .and. &
            raw(n:n) == raw(1:1)) then
            raw = trim(adjustl(raw(2:n - 1)))
            do i = 1, len(raw)
                if (raw(i:i) >= 'A' .and. raw(i:i) <= 'Z') &
                    raw(i:i) = achar(iachar(raw(i:i)) + 32)
            end do
        else
            raw = '?'//raw
        end if
        advance = raw
    end function write_advance_text

    recursive logical function runtime_format_item_supported(arena, item, &
                                                             context) &
            result(supported)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        type(array_section_info_t) :: info
        integer :: vk, rank

        supported = .false.
        if (.not. node_exists(arena, item)) return
        select type (n => arena%entries(item)%node)
        type is (io_implied_do_node)
            supported = implied_do_items_supported(arena, n, context, .false.)
            return
        end select
        if (whole_array_item_symbol(arena, item, context) > 0 .or. &
            constant_section_item(arena, item, context, info)) then
            supported = .true.
            return
        end if
        call runtime_item_type(arena, item, context, vk, rank)
        if (rank /= 0) return
        select type (n => arena%entries(item)%node)
        type is (array_slice_node)
            if (.not. n%is_character_substring) return
        end select
        select case (vk)
        case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64, VALUE_F32, VALUE_F64, &
                VALUE_LOGICAL, VALUE_CHARACTER)
            supported = .true.
        end select
    end function runtime_format_item_supported

    subroutine runtime_item_type(arena, item, context, vk, rank)
        ! Value kind and rank of an output item from the lowering's own type
        ! inference. FortFront's resolved type only refines what that
        ! inference reports as default integer for anything but a variable:
        ! logical operators and calls, and kind-suffixed integer constants.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: vk, rank
        integer :: real_kind, sym

        rank = expression_value_rank(arena, item, context)
        ! The lowering's own inference reports some array-valued results,
        ! such as elemental calls on arrays, as scalars.
        select type (n => arena%entries(item)%node)
        type is (array_literal_node)
            rank = max(rank, 1)
        type is (call_or_subscript_node)
            sym = 0
            if (allocated(n%name)) sym = find_symbol_compat(context, n%name)
            if (sym > 0) then
                if (context%symbols(sym)%is_array .or. &
                    context%symbols(sym)%array_rank > 0) sym = -1
            end if
            if (sym >= 0 .and. n%resolved_rank > 0) &
                rank = max(rank, n%resolved_rank)
        end select
        if (is_character_operand(arena, item, context)) then
            vk = VALUE_CHARACTER
            return
        end if
        real_kind = scalar_real_expr_kind(arena, item, context)
        if (real_kind == VALUE_F32 .or. real_kind == VALUE_F64) then
            vk = real_kind
            return
        end if
        vk = expression_value_kind(arena, item, context, VALUE_I32)
        associate (n => arena%entries(item)%node)
            ! A character value the lowering cannot address is not an item
            ! the runtime path can take.
            if (n%resolved_type_found .and. n%resolved_type_kind == TCHAR) then
                vk = 0
                return
            end if
        end associate
        if (vk /= VALUE_I32) return
        if (is_identifier(arena, item)) return
        associate (n => arena%entries(item)%node)
            if (.not. n%resolved_type_found) return
            if (n%resolved_type_kind == TLOGICAL) then
                vk = VALUE_LOGICAL
            else if (n%resolved_type_kind == TINT) then
                select case (n%resolved_kind_value)
                case (1); vk = VALUE_I8
                case (2); vk = VALUE_I16
                case (8); vk = VALUE_I64
                end select
            end if
        end associate
    end subroutine runtime_item_type

    subroutine emit_runtime_format_items(arena, items, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, allocatable, intent(in) :: items(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i

        call set_empty(error_msg)
        if (.not. allocated(items)) return
        do i = 1, size(items)
            call emit_runtime_transfer_item(arena, items(i), context, &
                                            TRANSFER_WRITE, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine emit_runtime_format_items

    recursive subroutine emit_runtime_transfer_item(arena, item, context, &
                                                    mode, error_msg)
        ! One I/O list item in transfer mode `mode` (TRANSFER_* above): an
        ! implied-do expands here, a whole array goes to the runtime as one
        ! block.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: mode
        character(len=:), allocatable, intent(out) :: error_msg
        type(array_section_info_t) :: info
        integer :: sym

        call set_empty(error_msg)
        select type (n => arena%entries(item)%node)
        type is (io_implied_do_node)
            call emit_runtime_implied_do(arena, n, context, mode, error_msg)
            return
        end select
        sym = whole_array_item_symbol(arena, item, context)
        if (sym > 0) then
            call emit_runtime_array_item(arena, item, sym, context, mode, &
                                         error_msg)
        else if (constant_section_item(arena, item, context, info)) then
            call emit_runtime_section_item(info, context, mode, error_msg)
        else if (mode == TRANSFER_READ) then
            call emit_runtime_read_item(arena, item, context, error_msg)
        else if (mode == TRANSFER_WRITE) then
            call emit_runtime_format_item(arena, item, context, error_msg)
        else
            call emit_unformatted_scalar_item(arena, item, context, &
                                              mode == TRANSFER_UF_READ, &
                                              error_msg)
        end if
    end subroutine emit_runtime_transfer_item

    integer function whole_array_item_symbol(arena, item, context) result(sym)
        ! The symbol of a whole array whose elements lie contiguously at a
        ! base address the lowering knows: an explicit-shape array, a rank-1
        ! automatic array or an allocatable. 0 for anything else.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: name, error_msg

        sym = 0
        if (.not. is_identifier(arena, item)) return
        call get_identifier_name(arena, item, name, error_msg)
        if (len_trim(error_msg) > 0) return
        sym = resolve_symbol_at_node(context, item, name)
        if (sym <= 0) then
            sym = 0
            return
        end if
        associate (s => context%symbols(sym))
            ! An allocatable array has array_rank but not is_array.
            if (.not. (s%is_array .or. (s%is_allocatable .and. &
                                        s%array_rank > 0)) .or. &
                s%is_pointer .or. s%is_derived .or. &
                s%is_polymorphic .or. s%is_assumed_rank .or. &
                s%is_assumed_shape_dummy .or. s%has_runtime_array_stride .or. &
                s%array_stride_bytes /= 0) then
                sym = 0
                return
            end if
            select case (s%value_kind)
            case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64, VALUE_F32, &
                    VALUE_F64, VALUE_LOGICAL)
            case (VALUE_CHARACTER)
                if (s%character_length <= 0 .or. s%is_deferred_character) &
                    sym = 0
            case default
                sym = 0
            end select
            if (sym == 0) return
            if (s%is_allocatable) return
            if (s%is_runtime_array) then
                if (s%array_rank /= 1) sym = 0
                return
            end if
            if (s%array_size <= 0) sym = 0
        end associate
    end function whole_array_item_symbol

    subroutine emit_runtime_array_item(arena, item, sym, context, mode, &
                                       error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item, sym
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: mode
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: base, count, extent, product_op
        integer :: d

        call set_empty(error_msg)
        associate (s => context%symbols(sym))
            if (s%is_allocatable) then
                call allocatable_array_actual_data_address(arena, item, context, &
                                                           base, error_msg)
                if (len_trim(error_msg) > 0) return
                count = i64_immediate(context%session, 1_c_int64_t)
                do d = 1, max(context%symbols(sym)%array_rank, 1)
                    call actual_extent_i64(arena, item, context, d, extent, &
                                           error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                            count, extent, product_op, error_msg)) return
                    count = product_op
                end do
            else if (s%is_runtime_array) then
                base = s%element_address
                if (.not. emit_liric_i32_to_i64(context%session, &
                        s%runtime_dim_size(1), count, error_msg, &
                        sign_extend=.true.)) return
            else
                base = s%element_address
                count = i64_immediate(context%session, &
                                      int(s%array_size, c_int64_t))
            end if
        end associate
        call emit_array_transfer_call(context, sym, base, count, mode, &
                                      error_msg)
    end subroutine emit_runtime_array_item

    logical function constant_section_item(arena, item, context, info) &
            result(ok)
        ! A section with constant bounds of an explicit-shape array, whose
        ! elements the lowering can enumerate at compile time.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        type(array_section_info_t), intent(out) :: info
        character(len=:), allocatable :: error_msg

        ok = .false.
        select type (slice => arena%entries(item)%node)
        type is (array_slice_node)
            call describe_array_section(arena, slice, context, info, error_msg, &
                                        any_element=.true.)
            if (len_trim(error_msg) > 0) return
            if (info%has_runtime_bounds .or. info%source_index <= 0) return
            associate (s => context%symbols(info%source_index))
                if (s%is_allocatable .or. s%is_runtime_array .or. &
                    s%is_pointer .or. s%is_derived .or. &
                    s%is_assumed_shape_dummy .or. s%array_size <= 0 .or. &
                    s%has_runtime_array_stride .or. &
                    s%array_stride_bytes /= 0) return
                select case (s%value_kind)
                case (VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64, VALUE_F32, &
                        VALUE_F64, VALUE_LOGICAL)
                case (VALUE_CHARACTER)
                    if (s%character_length <= 0) return
                case default
                    return
                end select
            end associate
            ok = .true.
        end select
    end function constant_section_item

    subroutine emit_runtime_section_item(info, context, mode, error_msg)
        ! Elements in array element order, one runtime call per run of
        ! elements adjacent in storage.
        type(array_section_info_t), intent(in) :: info
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: mode
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: n, k, first, run, elem_bytes
        integer :: d, type_code, kind_bytes

        call set_empty(error_msg)
        n = 1_c_int64_t
        do d = 1, info%source_rank
            if (info%keep_dim(d)) n = n*info%section_extents(d)
        end do
        call transfer_type_code(context%symbols(info%source_index), type_code, &
                                kind_bytes)
        elem_bytes = int(kind_bytes, c_int64_t)
        if (type_code < 0) elem_bytes = &
            int(context%symbols(info%source_index)%character_length, c_int64_t)
        k = 0_c_int64_t
        do while (k < n)
            first = array_section_source_linear_index(info, k)
            run = 1_c_int64_t
            do while (k + run < n)
                if (array_section_source_linear_index(info, k + run) /= &
                    first + run) exit
                run = run + 1_c_int64_t
            end do
            call emit_block_transfer(context, info%source_index, &
                                     first*elem_bytes, run, mode, error_msg)
            if (len_trim(error_msg) > 0) return
            k = k + run
        end do
    end subroutine emit_runtime_section_item

    subroutine transfer_type_code(s, type_code, kind_bytes)
        ! Runtime type code of an array's elements: 0 integer, 1 real,
        ! 2 logical, -1 character.
        type(symbol_t), intent(in) :: s
        integer, intent(out) :: type_code, kind_bytes

        select case (s%value_kind)
        case (VALUE_F32)
            type_code = 1
            kind_bytes = 4
        case (VALUE_F64)
            type_code = 1
            kind_bytes = 8
        case (VALUE_LOGICAL)
            type_code = 2
            kind_bytes = 4
        case (VALUE_I8)
            type_code = 0
            kind_bytes = 1
        case (VALUE_I16)
            type_code = 0
            kind_bytes = 2
        case (VALUE_I64)
            type_code = 0
            kind_bytes = 8
        case (VALUE_CHARACTER)
            type_code = -1
            kind_bytes = 0
        case default
            type_code = 0
            kind_bytes = 4
        end select
    end subroutine transfer_type_code

    subroutine emit_block_transfer(context, sym, byte_offset, count, mode, &
                                   error_msg)
        ! count elements of array sym starting byte_offset bytes into its
        ! storage.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        integer(c_int64_t), intent(in) :: byte_offset, count
        integer, intent(in) :: mode
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: base

        if (byte_offset == 0_c_int64_t) then
            base = context%symbols(sym)%element_address
        else
            if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                    context%symbols(sym)%element_address, &
                    i64_immediate(context%session, byte_offset), base, &
                    error_msg)) return
        end if
        call emit_array_transfer_call(context, sym, base, &
                                      i64_immediate(context%session, count), &
                                      mode, error_msg)
    end subroutine emit_block_transfer

    subroutine emit_array_transfer_call(context, sym, base, count, mode, &
                                        error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym, mode
        type(lr_operand_desc_t), intent(in) :: base, count
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(4), cargs(3), uargs(2), bytes
        integer :: type_code, kind_bytes
        integer(c_int64_t) :: elem_bytes
        character(len=:), allocatable :: entry

        call transfer_type_code(context%symbols(sym), type_code, kind_bytes)
        if (mode == TRANSFER_UF_READ .or. mode == TRANSFER_UF_WRITE) then
            elem_bytes = int(kind_bytes, c_int64_t)
            if (type_code < 0) elem_bytes = &
                int(context%symbols(sym)%character_length, c_int64_t)
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, count, &
                    i64_immediate(context%session, elem_bytes), bytes, &
                    error_msg)) return
            uargs(1) = base
            uargs(2) = bytes
            if (.not. emit_void_call(context%session, '_ffc_uf_item', uargs, &
                                     error_msg)) return
            return
        end if
        if (type_code < 0) then
            cargs(1) = base
            cargs(2) = count
            cargs(3) = i64_immediate(context%session, &
                int(context%symbols(sym)%character_length, c_int64_t))
            entry = '_ffc_fmt_char_array'
            if (mode == TRANSFER_READ) entry = '_ffc_rd_char_array'
            if (.not. emit_void_call(context%session, entry, cargs, &
                                     error_msg)) return
            return
        end if
        args(1) = base
        args(2) = count
        args(3) = i32_immediate(context%session, int(type_code, c_int64_t))
        args(4) = i32_immediate(context%session, int(kind_bytes, c_int64_t))
        entry = '_ffc_fmt_array'
        if (mode == TRANSFER_READ) entry = '_ffc_rd_array'
        if (.not. emit_void_call(context%session, entry, args, error_msg)) return
    end subroutine emit_array_transfer_call

    subroutine emit_unformatted_scalar_item(arena, item, context, input, &
                                            error_msg)
        ! The internal representation of one scalar item: an output value
        ! goes through a stack slot, an input target is filled in place.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: input
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        type(lr_operand_desc_t) :: address, value, length, args(2), wide
        integer :: sym, vk, rank, bytes

        call set_empty(error_msg)
        if (input) then
            if (is_identifier(arena, item)) then
                call get_identifier_name(arena, item, name, error_msg)
                if (len_trim(error_msg) > 0) return
                sym = resolve_symbol_at_node(context, item, name)
                vk = context%symbols(sym)%value_kind
                if (vk == VALUE_CHARACTER) then
                    call read_fixed_character_symbol(context, sym, error_msg, &
                                                     unformatted=.true.)
                    return
                end if
                call scalar_symbol_address(context, sym, address, error_msg)
                if (len_trim(error_msg) > 0) return
                call emit_uf_item(context, address, value_kind_bytes(vk), &
                                  error_msg)
                if (len_trim(error_msg) > 0) return
                call reload_scalar_symbol(context, sym, error_msg)
                return
            end if
            select type (n => arena%entries(item)%node)
            type is (call_or_subscript_node)
                sym = find_symbol_compat(context, n%name)
                vk = context%symbols(sym)%value_kind
                if (vk == VALUE_I32) then
                    call lower_i32_array_element_address(arena, n, context, &
                                                         address, error_msg)
                else
                    call lower_array_element_address_for_kind(arena, n, &
                        context, vk, address, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                call emit_uf_item(context, address, value_kind_bytes(vk), &
                                  error_msg)
            end select
            return
        end if
        call runtime_item_type(arena, item, context, vk, rank)
        if (vk == VALUE_CHARACTER) then
            call char_expr_operands(arena, item, context, address, length, &
                                    error_msg)
            if (len_trim(error_msg) > 0) return
            args(1) = address
            if (.not. emit_liric_i32_to_i64(context%session, length, args(2), &
                                            error_msg, sign_extend=.true.)) return
            if (.not. emit_void_call(context%session, '_ffc_uf_item', args, &
                                     error_msg)) return
            return
        end if
        if (vk == VALUE_LOGICAL) then
            call lower_logical_expression(arena, item, context, value, error_msg)
        else
            call lower_expression_by_kind(arena, item, context, vk, value, &
                                          error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        bytes = value_kind_bytes(vk)
        if (vk == VALUE_LOGICAL) bytes = logical_item_bytes(arena, item, context)
        if (bytes == 8) then
            ! A logical(8) value occupies eight bytes; widen it before the store.
            if (.not. emit_liric_i32_to_i64(context%session, value, wide, &
                                            error_msg)) return
            call make_reference_argument(context, VALUE_I64, wide, address, &
                                         error_msg)
        else
            ! logical(1) and logical(2) are the low bytes of the slot.
            call make_reference_argument(context, vk, value, address, error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        call emit_uf_item(context, address, bytes, error_msg)
    end subroutine emit_unformatted_scalar_item

    ! Storage size of a logical output item: the kind of a named variable,
    ! default logical otherwise.
    integer function logical_item_bytes(arena, item, context) result(bytes)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: name, err
        integer :: sym

        bytes = 4
        if (.not. is_identifier(arena, item)) return
        call get_identifier_name(arena, item, name, err)
        if (len_trim(err) > 0) return
        sym = find_symbol_compat(context, name)
        if (sym <= 0) return
        if (context%symbols(sym)%logical_kind_bytes > 0) &
            bytes = context%symbols(sym)%logical_kind_bytes
    end function logical_item_bytes

    integer function value_kind_bytes(vk) result(bytes)
        integer, intent(in) :: vk

        select case (vk)
        case (VALUE_I8)
            bytes = 1
        case (VALUE_I16)
            bytes = 2
        case (VALUE_I64, VALUE_F64)
            bytes = 8
        case default
            bytes = 4
        end select
    end function value_kind_bytes

    subroutine emit_uf_item(context, address, bytes, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: address
        integer, intent(in) :: bytes
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(2)

        args(1) = address
        args(2) = i64_immediate(context%session, int(bytes, c_int64_t))
        if (.not. emit_void_call(context%session, '_ffc_uf_item', args, &
                                 error_msg)) return
        call set_empty(error_msg)
    end subroutine emit_uf_item

    recursive logical function implied_do_items_supported(arena, node, &
                                                          context, input) &
            result(supported)
        ! An implied-do whose bounds fold to constants is unrolled, so each
        ! object must be an item the runtime transfer accepts.
        type(ast_arena_t), intent(in) :: arena
        type(io_implied_do_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        logical, intent(in) :: input
        integer, allocatable :: objects(:)
        integer(c_int64_t) :: value
        character(len=:), allocatable :: error_msg
        integer :: i

        supported = .false.
        if (.not. allocated(node%var_name)) return
        call implied_do_objects(node, objects)
        if (size(objects) == 0) return
        call eval_i32_constant(arena, node%start_expr_index, context, value, &
                               error_msg)
        if (len_trim(error_msg) > 0) return
        call eval_i32_constant(arena, node%end_expr_index, context, value, &
                               error_msg)
        if (len_trim(error_msg) > 0) return
        if (node%step_expr_index > 0) then
            call eval_i32_constant(arena, node%step_expr_index, context, value, &
                                   error_msg)
            if (len_trim(error_msg) > 0) return
            if (value == 0_c_int64_t) return
        end if
        do i = 1, size(objects)
            if (input) then
                if (.not. runtime_read_item_supported(arena, objects(i), &
                                                      context)) return
            else
                if (.not. runtime_format_item_supported(arena, objects(i), &
                                                        context)) return
            end if
        end do
        supported = .true.
    end function implied_do_items_supported

    subroutine implied_do_objects(node, objects)
        ! FortFront fills either the object list or the single expression.
        type(io_implied_do_node), intent(in) :: node
        integer, allocatable, intent(out) :: objects(:)

        if (allocated(node%object_indices)) then
            objects = node%object_indices
        else if (node%expr_index > 0) then
            objects = [node%expr_index]
        else
            allocate (objects(0))
        end if
    end subroutine implied_do_objects

    recursive subroutine emit_runtime_implied_do(arena, node, context, mode, &
                                                 error_msg)
        ! The control variable is bound to each constant value in turn, so
        ! every object lowers as an ordinary item (F2018 12.6.3).
        type(ast_arena_t), intent(in) :: arena
        type(io_implied_do_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: mode
        character(len=:), allocatable, intent(out) :: error_msg
        integer, allocatable :: objects(:)
        integer(c_int64_t) :: lo, hi, step, ival
        integer :: vsym, b
        logical :: created_temp
        type(symbol_t) :: saved_sym

        call implied_do_objects(node, objects)
        call eval_i32_constant(arena, node%start_expr_index, context, lo, &
                               error_msg)
        if (len_trim(error_msg) > 0) return
        call eval_i32_constant(arena, node%end_expr_index, context, hi, &
                               error_msg)
        if (len_trim(error_msg) > 0) return
        step = 1_c_int64_t
        if (node%step_expr_index > 0) then
            call eval_i32_constant(arena, node%step_expr_index, context, step, &
                                   error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        call bind_io_implied_do_var(context, node%var_name, vsym, &
                                    created_temp, saved_sym)
        ival = lo
        do while ((step > 0 .and. ival <= hi) .or. (step < 0 .and. ival >= hi))
            context%symbols(vsym)%i32_constant = ival
            context%symbols(vsym)%value = i32_immediate(context%session, ival)
            context%symbols(vsym)%has_address = .false.
            context%symbols(vsym)%is_reference = .false.
            do b = 1, size(objects)
                call emit_runtime_transfer_item(arena, objects(b), context, &
                                                mode, error_msg)
                if (len_trim(error_msg) > 0) exit
            end do
            if (len_trim(error_msg) > 0) exit
            ival = ival + step
        end do
        call release_io_implied_do_var(context, vsym, created_temp, saved_sym)
    end subroutine emit_runtime_implied_do

    subroutine emit_runtime_format_item(arena, item, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, wide, data_ptr, length, args(2)
        type(lr_operand_desc_t) :: one(1)
        integer :: vk, kind_bytes, rank

        call set_empty(error_msg)
        call runtime_item_type(arena, item, context, vk, rank)
        if (vk == VALUE_CHARACTER) then
            call char_expr_operands(arena, item, context, data_ptr, length, &
                                    error_msg)
            if (len_trim(error_msg) > 0) return
            args(1) = data_ptr
            if (.not. emit_liric_i32_to_i64(context%session, length, args(2), &
                                            error_msg, sign_extend=.true.)) return
            if (.not. emit_void_call(context%session, '_ffc_fmt_char', args, &
                                     error_msg)) return
            return
        end if
        select case (vk)
        case (VALUE_LOGICAL)
            call lower_logical_expression(arena, item, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            one(1) = value
            if (.not. emit_void_call(context%session, '_ffc_fmt_logical', one, &
                                     error_msg)) return
            return
        case (VALUE_F32, VALUE_F64)
            call lower_expression_by_kind(arena, item, context, vk, value, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            if (vk == VALUE_F32) then
                if (.not. emit_liric_f32_to_f64(context%session, value, wide, &
                                                error_msg)) return
                kind_bytes = 4
            else
                wide = value
                kind_bytes = 8
            end if
            args(1) = wide
            args(2) = i32_immediate(context%session, int(kind_bytes, c_int64_t))
            if (.not. emit_void_call(context%session, '_ffc_fmt_real', args, &
                                     error_msg)) return
            return
        end select
        call lower_expression_by_kind(arena, item, context, vk, value, error_msg)
        if (len_trim(error_msg) > 0) return
        select case (vk)
        case (VALUE_I8)
            if (.not. emit_liric_i8_to_i32(context%session, value, wide, &
                                           error_msg)) return
            value = wide
            kind_bytes = 1
        case (VALUE_I16)
            if (.not. emit_liric_i16_to_i32(context%session, value, wide, &
                                            error_msg)) return
            value = wide
            kind_bytes = 2
        case (VALUE_I64)
            kind_bytes = 8
        case default
            kind_bytes = 4
        end select
        if (vk == VALUE_I64) then
            wide = value
        else
            if (.not. emit_liric_i32_to_i64(context%session, value, wide, &
                                            error_msg, sign_extend=.true.)) return
        end if
        args(1) = wide
        args(2) = i32_immediate(context%session, int(kind_bytes, c_int64_t))
        if (.not. emit_void_call(context%session, '_ffc_fmt_int', args, &
                                 error_msg)) return
    end subroutine emit_runtime_format_item

    subroutine emit_runtime_format_end(context, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: noargs(:)
        type(lr_operand_desc_t) :: status

        allocate (noargs(0))
        if (.not. emit_i32_call(context%session, '_ffc_fmt_end', noargs, status, &
                                error_msg)) return
        call set_empty(error_msg)
    end subroutine emit_runtime_format_end

    subroutine transfer_format_operands(arena, stmt_index, format_spec, &
                                        format_expr, format_node, context, &
                                        fmt_ptr, fmt_len, error_msg)
        ! A NULL format of length -1 tells the runtime to use list-directed
        ! editing.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: stmt_index, format_expr, format_node
        character(len=*), intent(in) :: format_spec
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: fmt_ptr, fmt_len
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (trim(adjustl(format_spec)) == '*' .and. format_expr <= 0) then
            fmt_ptr = null_ptr_operand(context)
            fmt_len = i64_immediate(context%session, -1_c_int64_t)
            return
        end if
        call runtime_format_operands(arena, stmt_index, format_spec, &
                                     format_node, context, fmt_ptr, fmt_len, &
                                     error_msg)
    end subroutine transfer_format_operands

    subroutine runtime_format_operands(arena, stmt_index, format_spec, &
                                       format_node, context, fmt_ptr, fmt_len, &
                                       error_msg)
        ! The format text as a pointer and i64 length: a character constant, the
        ! FORMAT statement a label names, or a character expression.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: stmt_index
        character(len=*), intent(in) :: format_spec
        integer, intent(in) :: format_node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: fmt_ptr, fmt_len
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: spec, text
        character(len=64) :: string_name
        type(lr_operand_desc_t) :: length
        integer :: sym

        call set_empty(error_msg)
        spec = trim(adjustl(format_spec))
        if (format_node > 0 .and. .not. is_constant_format_text(spec)) then
            call char_expr_operands(arena, format_node, context, fmt_ptr, &
                                    length, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, length, fmt_len, &
                                            error_msg, sign_extend=.true.)) return
            return
        end if
        if (len(spec) == 0) then
            error_msg = 'formatted transfer has no format'
            return
        end if
        if (spec(1:1) == '''' .or. spec(1:1) == '"') then
            call unquote_format_literal(spec, text)
        else if (verify(spec, '0123456789') == 0) then
            call format_statement_text(arena, stmt_index, spec, text, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            sym = find_symbol_compat(context, spec)
            if (sym <= 0) then
                error_msg = 'format is not a character constant, label or '// &
                            'variable: '//spec
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_CHARACTER) then
                error_msg = 'format variable is not of type character: '//spec
                return
            end if
            call char_length_operands(context, sym, fmt_ptr, length, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, length, fmt_len, &
                                            error_msg, sign_extend=.true.)) return
            return
        end if
        call validate_constant_format(text, error_msg)
        if (len_trim(error_msg) > 0) return
        context%string_literal_count = context%string_literal_count + 1
        string_name = ffc_unit_global_name(context, 'fmt.', &
                                           context%string_literal_count)
        call materialize_liric_string(context%session, trim(string_name), text, &
                                      fmt_ptr, error_msg)
        if (len_trim(error_msg) > 0) return
        fmt_len = i64_immediate(context%session, int(len(text), c_int64_t))
    end subroutine runtime_format_operands

    subroutine validate_constant_format(text, error_msg)
        ! Compile-time check of a constant format (13.2), so a malformed one is
        ! diagnosed at its statement instead of failing when it executes.
        character(len=*), intent(in) :: text
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i, n, depth, w, d
        character :: c, quote

        call set_empty(error_msg)
        n = len_trim(text)
        i = 1
        call skip_blanks(text, i)
        if (i > n) then
            error_msg = 'format is empty'
            return
        end if
        if (text(i:i) /= '(') then
            error_msg = 'format must begin with a left parenthesis'
            return
        end if
        depth = 0
        do while (i <= n)
            c = upper(text(i:i))
            select case (c)
            case ('(')
                depth = depth + 1
                i = i + 1
            case (')')
                depth = depth - 1
                i = i + 1
                if (depth == 0) return
            case ("'", '"')
                quote = text(i:i)
                i = i + 1
                do
                    if (i > n) then
                        error_msg = 'unterminated character constant in format'
                        return
                    end if
                    if (text(i:i) == quote) then
                        if (i < n) then
                            if (text(i + 1:i + 1) == quote) then
                                i = i + 2
                                cycle
                            end if
                        end if
                        i = i + 1
                        exit
                    end if
                    i = i + 1
                end do
            case ('I', 'B', 'O', 'Z', 'F', 'D', 'E', 'G')
                i = i + 1
                if (c == 'E' .and. i <= n) then
                    if (scan(upper(text(i:i)), 'NS') > 0) i = i + 1
                end if
                if (c == 'B' .and. i <= n) then
                    if (scan(upper(text(i:i)), 'NZ') > 0) then
                        i = i + 1
                        cycle
                    end if
                end if
                if (c == 'D' .and. i <= n) then
                    if (scan(upper(text(i:i)), 'CP') > 0) then
                        i = i + 1
                        cycle
                    end if
                end if
                call read_count(text, i, w)
                d = -1
                if (i <= n) then
                    if (text(i:i) == '.') then
                        i = i + 1
                        call read_count(text, i, d)
                        if (d < 0) then
                            error_msg = c//' edit descriptor has no digit count'
                            return
                        end if
                    end if
                end if
                if (w < 0 .or. (scan(c, 'FDE') > 0 .and. d < 0)) then
                    if (scan(c, 'FDE') > 0) then
                        error_msg = c//' edit descriptor requires width and '// &
                                    'precision'
                    else
                        error_msg = c//' edit descriptor requires a width'
                    end if
                    return
                end if
                if (c == 'E' .and. i <= n) then
                    if (upper(text(i:i)) == 'E') then
                        i = i + 1
                        call read_count(text, i, w)
                    end if
                end if
            case default
                i = i + 1
            end select
        end do
        error_msg = 'format has no closing parenthesis'
    end subroutine validate_constant_format

    subroutine skip_blanks(text, i)
        character(len=*), intent(in) :: text
        integer, intent(inout) :: i

        do while (i <= len(text))
            if (text(i:i) /= ' ') exit
            i = i + 1
        end do
    end subroutine skip_blanks

    subroutine read_count(text, i, value)
        ! A digit string at text(i:), or -1 when there is none.
        character(len=*), intent(in) :: text
        integer, intent(inout) :: i
        integer, intent(out) :: value

        value = -1
        call skip_blanks(text, i)
        do while (i <= len(text))
            if (text(i:i) < '0' .or. text(i:i) > '9') exit
            if (value < 0) value = 0
            value = 10*value + (iachar(text(i:i)) - iachar('0'))
            i = i + 1
            call skip_blanks(text, i)
        end do
    end subroutine read_count

    pure character function upper(c)
        character, intent(in) :: c

        upper = c
        if (c >= 'a' .and. c <= 'z') upper = achar(iachar(c) - 32)
    end function upper

    logical function is_constant_format_text(spec) result(is_constant)
        character(len=*), intent(in) :: spec

        is_constant = .false.
        if (len(spec) == 0) return
        if (spec(1:1) == '''' .or. spec(1:1) == '"') then
            is_constant = spec(len(spec):len(spec)) == spec(1:1)
            return
        end if
        is_constant = verify(spec, '0123456789') == 0
    end function is_constant_format_text

    subroutine unquote_format_literal(spec, text)
        character(len=*), intent(in) :: spec
        character(len=:), allocatable, intent(out) :: text
        character :: quote
        integer :: i, n

        quote = spec(1:1)
        n = len(spec)
        text = ''
        i = 2
        do while (i < n)
            if (spec(i:i) == quote .and. i + 1 < n) then
                if (spec(i + 1:i + 1) == quote) then
                    text = text//quote
                    i = i + 2
                    cycle
                end if
            end if
            text = text//spec(i:i)
            i = i + 1
        end do
    end subroutine unquote_format_literal

    subroutine format_statement_text(arena, stmt_index, label, text, error_msg)
        ! The FORMAT statement with this label in the scoping unit of the
        ! referencing statement (labels are local to a scoping unit, 6.2.5).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: stmt_index
        character(len=*), intent(in) :: label
        character(len=:), allocatable, intent(out) :: text
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i, unit_of_stmt, found
        integer :: wanted

        call set_empty(error_msg)
        read (label, *) wanted
        unit_of_stmt = enclosing_program_unit(arena, stmt_index)
        found = 0
        do i = 1, arena%entry_count
            if (.not. allocated(arena%entries(i)%node)) cycle
            select type (n => arena%entries(i)%node)
            type is (format_statement_node)
                if (.not. allocated(n%stmt_label)) cycle
                if (.not. same_label(n%stmt_label, wanted)) cycle
                if (enclosing_program_unit(arena, i) /= unit_of_stmt) cycle
                if (.not. allocated(n%format_spec)) cycle
                text = n%format_spec
                found = i
                exit
            end select
        end do
        if (found == 0) then
            error_msg = 'FORMAT statement label not defined: '//trim(label)
        end if
    end subroutine format_statement_text

    logical function same_label(text, wanted)
        character(len=*), intent(in) :: text
        integer, intent(in) :: wanted
        integer :: value, ios

        read (text, *, iostat=ios) value
        same_label = ios == 0 .and. value == wanted
    end function same_label

    integer function enclosing_program_unit(arena, start) result(unit_index)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: start
        integer :: i, guard

        unit_index = 0
        i = arena%entries(start)%parent_index
        guard = 0
        do while (i > 0 .and. guard < arena%entry_count)
            guard = guard + 1
            if (.not. allocated(arena%entries(i)%node)) exit
            select type (n => arena%entries(i)%node)
            type is (program_node)
                unit_index = i
                return
            type is (subroutine_def_node)
                unit_index = i
                return
            type is (function_def_node)
                unit_index = i
                return
            type is (module_node)
                unit_index = i
                return
            end select
            i = arena%entries(i)%parent_index
        end do
    end function enclosing_program_unit

end submodule session_program_lowering_formatted_output
