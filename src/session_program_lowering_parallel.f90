submodule (session_program_lowering_impl) session_program_lowering_parallel
    !! ISO parallel facilities for the single-image program. With one image
    !! every synchronization completes at once and every image inquiry has
    !! the value of image 1 in the initial team.
    implicit none
contains

    module procedure lower_image_control
    call set_empty(error_msg)
    select case (node%statement)
    case ("sync all", "sync memory")
        continue
    case ("sync images")
        if (.not. node%all_images) then
            call check_image_set(arena, node, context, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
    case default
        call unsupported_feature_error(upper(node%statement)//' statement', &
            node%line, node%column, &
            'direct LIRIC session supports SYNC ALL, SYNC IMAGES and '// &
            'SYNC MEMORY only', error_msg)
        return
    end select
    call define_success_status(arena, node%stat_index, upper(node%statement), &
        node%line, node%column, context, error_msg)
    end procedure lower_image_control

    module procedure lower_collective_call
    ! With one image every collective leaves A unchanged and succeeds, so only
    ! STAT= is defined. ERRMSG= stays unchanged on success (F2023 16.6).
    character(len=:), allocatable :: keyword
    integer :: i, value_index, stat_index, line, column
    logical :: has_a, has_image
    type(lr_operand_desc_t) :: image

    call set_empty(error_msg)
    line = 0
    column = 0
    if (size(arg_indices) > 0) then
        line = get_node_line(arena, arg_indices(1))
        column = get_node_column(arena, arg_indices(1))
    end if
    has_a = .false.
    has_image = .false.
    stat_index = 0
    do i = 1, size(arg_indices)
        call reshape_keyword_arg(arena, arg_indices(i), keyword, value_index)
        if (len(keyword) == 0) keyword = positional_keyword(name, i)
        select case (keyword)
        case ('a')
            has_a = .true.
        case ('result_image', 'source_image')
            has_image = .true.
            ! The only valid image index is 1. Lowering evaluates it for its
            ! side effects and type.
            call lower_i32_expression(arena, value_index, context, image, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
        case ('operation', 'errmsg')
            continue
        case ('stat')
            stat_index = value_index
        case default
            error_msg = upper(name)//': unexpected argument '//keyword
            return
        end select
    end do
    if (.not. has_a) then
        error_msg = upper(name)//': argument A is required'
        return
    end if
    if (same_name(name, 'co_broadcast') .and. .not. has_image) then
        error_msg = 'CO_BROADCAST: argument SOURCE_IMAGE is required'
        return
    end if
    call define_success_status(arena, stat_index, upper(name), line, column, &
        context, error_msg)
    end procedure lower_collective_call

    pure function positional_keyword(name, position) result(keyword)
        character(len=*), intent(in) :: name
        integer, intent(in) :: position
        character(len=:), allocatable :: keyword

        select case (position)
        case (1)
            keyword = 'a'
        case (2)
            select case (name)
            case ('co_broadcast')
                keyword = 'source_image'
            case ('co_reduce')
                keyword = 'operation'
            case default
                keyword = 'result_image'
            end select
        case (3)
            keyword = 'stat'
            if (name == 'co_reduce') keyword = 'result_image'
        case (4)
            keyword = 'errmsg'
            if (name == 'co_reduce') keyword = 'stat'
        case (5)
            keyword = 'errmsg'
            if (name /= 'co_reduce') keyword = '?'
        case default
            keyword = '?'
        end select
    end function positional_keyword

    module procedure lower_single_image_inquiry
    ! NUM_IMAGES() and THIS_IMAGE() of the initial team are both 1. The
    ! TEAM, TEAM_NUMBER and COARRAY forms need team and coarray metadata.
    call set_empty(error_msg)
    if (allocated(node%arg_indices)) then
        if (size(node%arg_indices) > 0) then
            call unsupported_feature_error(trim(node%name)//' argument', &
                node%line, node%column, 'direct LIRIC session supports '// &
                'NUM_IMAGES() and THIS_IMAGE() without arguments only', &
                error_msg)
            return
        end if
    end if
    value = i32_immediate(context%session, 1_c_int64_t)
    end procedure lower_single_image_inquiry

    subroutine check_image_set(arena, node, context, error_msg)
        ! An image set is a scalar or rank-one integer expression. A scalar
        ! is evaluated for its side effects. Its only valid value is 1, which
        ! names this image and needs no synchronization.
        type(ast_arena_t), intent(in) :: arena
        type(image_control_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value

        call set_empty(error_msg)
        associate (expr => arena%entries(node%operand_index)%node)
            if (.not. expr%resolved_type_found) return
            select case (expr%resolved_type_kind)
            case (TREAL, TDOUBLE, TCOMPLEX, TLOGICAL, TCHAR, TDERIVED)
                call image_control_error(node, &
                    'image set must be an integer scalar or rank-one array', &
                    error_msg)
                return
            end select
            if (expr%resolved_type_kind /= TINT) return
            if (expr%resolved_rank > 1) then
                call image_control_error(node, &
                    'image set must be an integer scalar or rank-one array', &
                    error_msg)
                return
            end if
            if (expr%resolved_rank /= 0) return
        end associate
        call lower_i32_expression(arena, node%operand_index, context, value, &
                                  error_msg)
    end subroutine check_image_set

    subroutine define_success_status(arena, stat_index, statement, line, &
                                     column, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: stat_index, line, column
        character(len=*), intent(in) :: statement
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: sym

        call set_empty(error_msg)
        if (stat_index <= 0) return
        if (is_identifier(arena, stat_index)) then
            call get_identifier_name(arena, stat_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = find_symbol_compat(context, name)
        else
            sym = 0
        end if
        if (sym <= 0) then
            call unsupported_feature_error('STAT= specifier', line, &
                column, 'direct LIRIC session supports a named scalar '// &
                'default integer STAT= variable only', error_msg)
            return
        end if
        if (context%symbols(sym)%value_kind /= VALUE_I32 .or. &
            context%symbols(sym)%is_array .or. &
            context%symbols(sym)%array_rank > 0) then
            error_msg = statement//': STAT= variable must be a scalar '// &
                'default integer'//location(line, column)
            return
        end if
        call assign_i32_to_symbol(context, sym, &
            i32_immediate(context%session, 0_c_int64_t), error_msg)
    end subroutine define_success_status

    subroutine image_control_error(node, message, error_msg)
        type(image_control_node), intent(in) :: node
        character(len=*), intent(in) :: message
        character(len=:), allocatable, intent(out) :: error_msg

        error_msg = upper(node%statement)//': '//message// &
            location(node%line, node%column)
    end subroutine image_control_error

    function location(line, column) result(text)
        integer, intent(in) :: line, column
        character(len=:), allocatable :: text
        character(len=64) :: buffer

        write (buffer, '(" at line ",I0,", column ",I0)') line, column
        text = trim(buffer)
    end function location

    pure function upper(text) result(out)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: out
        integer :: i, c

        out = text
        do i = 1, len(text)
            c = iachar(text(i:i))
            if (c >= iachar('a') .and. c <= iachar('z')) out(i:i) = achar(c - 32)
        end do
    end function upper

end submodule session_program_lowering_parallel
