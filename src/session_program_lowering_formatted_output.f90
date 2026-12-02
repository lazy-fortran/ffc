submodule (session_program_lowering_impl) session_program_lowering_formatted_output
    !! Formatted PRINT and WRITE through the runtime format interpreter
    !! (_ffc_fmt_* in runtime/ffc_runtime.c). The format is passed as text,
    !! so literal formats, FORMAT statements and character-variable formats
    !! share one path, and edit-descriptor semantics live in one place.
    use ast_nodes_io, only: format_statement_node
    implicit none

contains

    module procedure runtime_formatted_print_applies
    integer :: i

    applies = .false.
    if (.not. allocated(node%format_spec)) return
    if (trim(node%format_spec) == '*') return
    if (len_trim(node%format_spec) == 0) return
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
    call runtime_format_operands(arena, node_index, node%format_spec, 0, &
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
        if (trim(node%format_spec) == '*') return
        if (len_trim(node%format_spec) == 0) return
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
    call runtime_format_operands(arena, node_index, format_spec, &
                                 format_node, context, fmt_ptr, fmt_len, &
                                 error_msg)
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

    logical function runtime_format_item_supported(arena, item, context) &
            result(supported)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: item
        type(lowering_context_t), intent(in) :: context
        integer :: vk, rank

        supported = .false.
        if (.not. node_exists(arena, item)) return
        select type (n => arena%entries(item)%node)
        type is (io_implied_do_node)
            return
        end select
        call runtime_item_type(arena, item, context, vk, rank)
        if (rank /= 0) return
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
        integer :: real_kind

        rank = expression_value_rank(arena, item, context)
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
            call emit_runtime_format_item(arena, items(i), context, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine emit_runtime_format_items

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
