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

    module procedure lower_atomic_call
    ! With one image no other access races with an atomic subroutine, so an
    ! ordinary load and store implement it (F2023 16.5).
    integer :: atom, value, old, compare, new, stat_index, i, line, column
    character(len=:), allocatable :: keyword
    character(len=16), allocatable :: positions(:)
    type(assignment_node) :: copy
    integer :: value_index

    call set_empty(error_msg)
    select case (name)
    case ('atomic_define')
        positions = [character(len=16) :: 'atom', 'value', 'stat']
    case ('atomic_ref')
        positions = [character(len=16) :: 'value', 'atom', 'stat']
    case ('atomic_cas')
        positions = [character(len=16) :: 'atom', 'old', 'compare', 'new', 'stat']
    case ('atomic_add', 'atomic_and', 'atomic_or', 'atomic_xor')
        positions = [character(len=16) :: 'atom', 'value', 'stat']
    case default
        positions = [character(len=16) :: 'atom', 'value', 'old', 'stat']
    end select
    atom = 0
    value = 0
    old = 0
    compare = 0
    new = 0
    stat_index = 0
    line = 0
    column = 0
    if (size(arg_indices) > 0) then
        line = get_node_line(arena, arg_indices(1))
        column = get_node_column(arena, arg_indices(1))
    end if
    do i = 1, size(arg_indices)
        call reshape_keyword_arg(arena, arg_indices(i), keyword, value_index)
        if (len(keyword) == 0) then
            if (i > size(positions)) then
                error_msg = upper(name)//': too many arguments'
                return
            end if
            keyword = trim(positions(i))
        end if
        select case (keyword)
        case ('atom')
            atom = value_index
        case ('value')
            value = value_index
        case ('old')
            old = value_index
        case ('compare')
            compare = value_index
        case ('new')
            new = value_index
        case ('stat')
            stat_index = value_index
        case default
            error_msg = upper(name)//': unexpected argument '//keyword
            return
        end select
    end do
    do i = 1, size(positions)
        if (trim(positions(i)) == 'stat') cycle
        if (argument_index(trim(positions(i))) == 0) then
            error_msg = upper(name)//': argument '//upper(trim(positions(i)))// &
                ' is required'
            return
        end if
    end do
    select case (expression_value_kind(arena, atom, context, VALUE_I32))
    case (VALUE_I32)
    case (VALUE_LOGICAL)
        if (name /= 'atomic_define' .and. name /= 'atomic_ref') then
            call unsupported_feature_error(upper(name)//' of a logical atom', &
                line, column, 'direct LIRIC session supports integer atoms '// &
                'here', error_msg)
            return
        end if
    case default
        error_msg = upper(name)//': ATOM must be integer(atomic_int_kind) '// &
            'or logical(atomic_logical_kind)'
        return
    end select

    select case (name)
    case ('atomic_define')
        copy%target_index = atom
        copy%value_index = value
        call lower_assignment(arena, copy, context, error_msg)
    case ('atomic_ref')
        copy%target_index = value
        copy%value_index = atom
        call lower_assignment(arena, copy, context, error_msg)
    case ('atomic_cas')
        call atomic_compare_and_swap(arena, atom, old, compare, new, context, &
                                     error_msg)
    case default
        call atomic_update(arena, name, atom, value, old, context, error_msg)
    end select
    if (len_trim(error_msg) > 0) return
    call define_success_status(arena, stat_index, upper(name), line, column, &
        context, error_msg)

contains

    integer function argument_index(keyword) result(index)
        character(len=*), intent(in) :: keyword

        select case (keyword)
        case ('atom')
            index = atom
        case ('value')
            index = value
        case ('old')
            index = old
        case ('compare')
            index = compare
        case default
            index = new
        end select
    end function argument_index

    end procedure lower_atomic_call

    subroutine atomic_update(arena, name, atom, value, old, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: name
        integer, intent(in) :: atom, value, old
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback(:)
        type(lr_operand_desc_t) :: before, operand, after
        integer(c_int) :: opcode

        select case (name)
        case ('atomic_add', 'atomic_fetch_add')
            opcode = LR_OP_ADD
        case ('atomic_and', 'atomic_fetch_and')
            opcode = LR_OP_AND
        case ('atomic_or', 'atomic_fetch_or')
            opcode = LR_OP_OR
        case default
            opcode = LR_OP_XOR
        end select
        call lower_i32_expression(arena, value, context, operand, error_msg)
        if (len_trim(error_msg) > 0) return
        call atom_reference(arena, atom, context, args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_load(context%session, args(1), before, error_msg)) return
        if (.not. emit_i32_binary(context%session, opcode, before, operand, after, &
                                  error_msg)) return
        if (.not. emit_i32_store(context%session, after, args(1), error_msg)) return
        call copy_back_reference_args(context, args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        if (old > 0) call store_old_value(arena, old, before, context, error_msg)
    end subroutine atomic_update

    subroutine atomic_compare_and_swap(arena, atom, old, compare, new, context, &
                                       error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: atom, old, compare, new
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback(:)
        type(lr_operand_desc_t) :: before, expected, replacement, equal
        integer(c_int32_t) :: swap_block, done_block

        call lower_i32_expression(arena, compare, context, expected, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, new, context, replacement, error_msg)
        if (len_trim(error_msg) > 0) return
        call atom_reference(arena, atom, context, args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_load(context%session, args(1), before, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, before, expected, &
                                      equal, error_msg)) return
        swap_block = create_liric_block(context%session)
        done_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, equal, swap_block, done_block, &
                                    error_msg)) return
        if (.not. set_liric_block(context%session, swap_block, error_msg)) return
        context%current_block_id = swap_block
        if (.not. emit_i32_store(context%session, replacement, args(1), error_msg)) &
            return
        if (.not. emit_liric_br(context%session, done_block, error_msg)) return
        if (.not. set_liric_block(context%session, done_block, error_msg)) return
        context%current_block_id = done_block
        call copy_back_reference_args(context, args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        call store_old_value(arena, old, before, context, error_msg)
    end subroutine atomic_compare_and_swap

    ! The address of ATOM, materialized like an actual argument passed by
    ! reference.
    subroutine atom_reference(arena, atom, context, args, copyback, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: atom
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), allocatable, intent(out) :: args(:)
        integer, allocatable, intent(out) :: copyback(:)
        character(len=:), allocatable, intent(out) :: error_msg

        call prepare_reference_args(arena, [atom], context, VALUE_I32, &
                                    'atomic', args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        if (size(args) /= 1) error_msg = 'ATOM must be a scalar variable'
    end subroutine atom_reference

    subroutine store_old_value(arena, old, value, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: old
        type(lr_operand_desc_t), intent(in) :: value
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback(:)

        if (expression_value_kind(arena, old, context, VALUE_I32) /= VALUE_I32) then
            call unsupported_feature_error('OLD of a kind other than '// &
                'atomic_int_kind', get_node_line(arena, old), &
                get_node_column(arena, old), 'direct LIRIC session supports a '// &
                'default integer OLD', error_msg)
            return
        end if
        call prepare_reference_args(arena, [old], context, VALUE_I32, 'atomic', &
                                    args, copyback, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_store(context%session, value, args(1), error_msg)) return
        call copy_back_reference_args(context, args, copyback, error_msg)
    end subroutine store_old_value

    module procedure define_image_selector_stats
    ! A coindexed reference on the single image designates a local object,
    ! so the STAT= of its image selector is 0 (F2023 9.6). Only the
    ! expressions of this statement are searched, not nested statements.
    integer, allocatable :: children(:)
    integer :: i

    call set_empty(error_msg)
    if (.not. node_exists(arena, node_index)) return
    children = arena%get_children(node_index)
    do i = 1, size(children)
        call define_in_expression(children(i))
        if (len_trim(error_msg) > 0) return
    end do

contains

    recursive subroutine define_in_expression(index)
        integer, intent(in) :: index
        integer, allocatable :: nested(:)
        integer :: j

        if (.not. node_exists(arena, index)) return
        select type (expr => arena%entries(index)%node)
        type is (image_selector_node)
            if (expr%stat_index > 0) then
                call define_success_status(arena, expr%stat_index, &
                                           'image selector', expr%line, &
                                           expr%column, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
        type is (identifier_node)
        type is (call_or_subscript_node)
        type is (component_access_node)
        type is (binary_op_node)
        type is (array_slice_node)
        type is (range_expression_node)
        type is (array_literal_node)
        class default
            return
        end select
        nested = arena%get_children(index)
        do j = 1, size(nested)
            call define_in_expression(nested(j))
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine define_in_expression

    end procedure define_image_selector_stats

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
    ! NUM_IMAGES() and THIS_IMAGE() of the initial team are both 1. Image 1
    ! has the lower cobounds as its cosubscripts.
    type(lr_operand_desc_t), allocatable :: lowers(:), uppers(:)
    character(len=:), allocatable :: inquiry
    integer :: nargs, dim

    call set_empty(error_msg)
    inquiry = lowercase_text(trim(node%name))
    nargs = 0
    if (allocated(node%arg_indices)) nargs = size(node%arg_indices)
    if (nargs == 0) then
        if (inquiry == 'this_image' .or. inquiry == 'num_images') then
            value = i32_immediate(context%session, 1_c_int64_t)
            return
        end if
    end if
    if (inquiry == 'image_status') then
        ! Image 1 is executing, so its status is 0 (F2023 16.9.98). A TEAM
        ! argument names the initial team or a team containing only image 1.
        call lower_i32_expression(arena, node%arg_indices(1), context, value, &
                                  error_msg)
        if (len_trim(error_msg) > 0) return
        value = i32_immediate(context%session, 0_c_int64_t)
        return
    end if
    if (inquiry == 'num_images' .or. nargs == 0 .or. nargs > 2) then
        call unsupported_feature_error(trim(node%name)//' argument', &
            node%line, node%column, 'direct LIRIC session supports '// &
            'NUM_IMAGES() and the COARRAY and DIM forms of the coarray '// &
            'inquiries only', error_msg)
        return
    end if
    call coarray_cobounds(arena, node%arg_indices(1), context, lowers, uppers, &
                          error_msg)
    if (len_trim(error_msg) > 0) return
    if (inquiry == 'image_index') then
        if (nargs /= 2) then
            error_msg = 'IMAGE_INDEX requires the arguments COARRAY and SUB'
            return
        end if
        call single_image_index(arena, node%arg_indices(2), lowers, context, &
                                value, error_msg)
        return
    end if
    if (nargs /= 2) then
        call unsupported_feature_error(upper(inquiry)//' without DIM', &
            node%line, node%column, 'direct LIRIC session lowers the array '// &
            'result only as a whole PRINT item', error_msg)
        return
    end if
    call constant_dim(arena, node%arg_indices(2), size(lowers), dim, error_msg)
    if (len_trim(error_msg) > 0) return
    select case (inquiry)
    case ('ucobound')
        value = uppers(dim)
    case default
        value = lowers(dim)
    end select
    end procedure lower_single_image_inquiry

    module procedure emit_cobound_print_items
    ! LCOBOUND, UCOBOUND, COSHAPE and THIS_IMAGE of a coarray without DIM are
    ! rank-one arrays of corank elements. FAILED_IMAGES and STOPPED_IMAGES
    ! are empty.
    type(lr_operand_desc_t), allocatable :: lowers(:), uppers(:)
    type(lr_operand_desc_t) :: element, extent
    character(len=:), allocatable :: inquiry
    integer :: i

    handled = .false.
    empty = .false.
    call set_empty(error_msg)
    if (.not. node_exists(arena, expr_index)) return
    select type (call_node => arena%entries(expr_index)%node)
    type is (call_or_subscript_node)
        if (.not. allocated(call_node%name)) return
        inquiry = lowercase_text(trim(call_node%name))
        if (is_contained_i32_function(context, inquiry)) return
        if (external_procedure_index(context, inquiry) > 0) return
        select case (inquiry)
        case ('failed_images', 'stopped_images')
            ! No image fails or stops while image 1 executes, so both lists
            ! are empty and print nothing.
            handled = .true.
            empty = .true.
            return
        case ('lcobound', 'ucobound', 'coshape', 'this_image')
        case default
            return
        end select
        if (.not. allocated(call_node%arg_indices)) return
        if (size(call_node%arg_indices) /= 1) return
        handled = .true.
        call coarray_cobounds(arena, call_node%arg_indices(1), context, lowers, &
                              uppers, error_msg)
        if (len_trim(error_msg) > 0) return
        do i = 1, size(lowers)
            select case (inquiry)
            case ('ucobound')
                element = uppers(i)
            case ('coshape')
                if (.not. emit_i32_binary(context%session, LR_OP_SUB, uppers(i), &
                                          lowers(i), extent, error_msg)) return
                if (.not. emit_i32_binary(context%session, LR_OP_ADD, extent, &
                    i32_immediate(context%session, 1_c_int64_t), element, &
                    error_msg)) return
            case default
                element = lowers(i)
            end select
            if (.not. emit_liric_print_space(context%session, error_msg)) return
            call emit_typed_array_print_value(context, VALUE_I32, element, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end select
    end procedure emit_cobound_print_items

    ! The cobounds of the single image's coarray. The last upper cobound is
    ! the last lower cobound, because one image fills only the first coindex
    ! position (F2023 16.9.200).
    subroutine coarray_cobounds(arena, coarray, context, lowers, uppers, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: coarray
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), allocatable, intent(out) :: lowers(:), uppers(:)
        character(len=:), allocatable, intent(out) :: error_msg
        integer, allocatable :: cobounds(:)
        character(len=:), allocatable :: name
        integer :: sym, i, n, lower_index, upper_index

        call set_empty(error_msg)
        if (.not. is_identifier(arena, coarray)) then
            error_msg = 'coarray inquiry: COARRAY must be a coarray name'
            return
        end if
        call get_identifier_name(arena, coarray, name, error_msg)
        if (len_trim(error_msg) > 0) return
        sym = find_symbol_compat(context, name)
        if (sym > 0) then
            if (node_exists(arena, context%symbols(sym)%binding_declaration_index)) then
                select type (decl => arena%entries( &
                             context%symbols(sym)%binding_declaration_index)%node)
                type is (declaration_node)
                    if (allocated(decl%codimension_indices)) &
                        cobounds = decl%codimension_indices
                end select
            end if
        end if
        if (.not. allocated(cobounds)) then
            error_msg = 'coarray inquiry: '//trim(name)//' is not a coarray'
            return
        end if
        n = size(cobounds)
        allocate (lowers(n), uppers(n))
        do i = 1, n
            lower_index = 0
            upper_index = 0
            select type (bound => arena%entries(cobounds(i))%node)
            type is (range_expression_node)
                lower_index = max(bound%start_index, 0)
                upper_index = max(bound%end_index, 0)
                if (lower_index == 0 .and. upper_index == 0) then
                    call unsupported_feature_error('cobounds of an allocatable '// &
                        'coarray', get_node_line(arena, coarray), &
                        get_node_column(arena, coarray), 'direct LIRIC '// &
                        'session supports explicit cobounds only', error_msg)
                    return
                end if
            type is (array_bounds_node)
                continue
            class default
                upper_index = cobounds(i)
            end select
            if (lower_index > 0) then
                call lower_i32_expression(arena, lower_index, context, lowers(i), &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
            else
                lowers(i) = i32_immediate(context%session, 1_c_int64_t)
            end if
            if (i == n) then
                uppers(i) = lowers(i)
            else if (upper_index > 0) then
                call lower_i32_expression(arena, upper_index, context, uppers(i), &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
            else
                error_msg = 'coarray inquiry: only the last upper cobound may be *'
                return
            end if
        end do
    end subroutine coarray_cobounds

    ! IMAGE_INDEX is 1 when SUB names the cosubscripts of image 1, the lower
    ! cobounds, and 0 for any other valid cosubscript list.
    subroutine single_image_index(arena, sub, lowers, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: sub
        type(lr_operand_desc_t), intent(in) :: lowers(:)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: element, difference, mismatch

        call set_empty(error_msg)
        mismatch = i32_immediate(context%session, 0_c_int64_t)
        select type (list => arena%entries(sub)%node)
        type is (array_literal_node)
            if (.not. allocated(list%element_indices)) then
                error_msg = 'IMAGE_INDEX: SUB must have corank elements'
                return
            end if
            if (size(list%element_indices) /= size(lowers)) then
                error_msg = 'IMAGE_INDEX: SUB must have corank elements'
                return
            end if
            block
                integer :: i
                do i = 1, size(lowers)
                    call lower_i32_expression(arena, list%element_indices(i), &
                                              context, element, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_i32_binary(context%session, LR_OP_XOR, &
                        element, lowers(i), difference, error_msg)) return
                    if (.not. emit_i32_binary(context%session, LR_OP_OR, &
                        mismatch, difference, element, error_msg)) return
                    mismatch = element
                end do
            end block
        class default
            call unsupported_feature_error('IMAGE_INDEX SUB argument', &
                get_node_line(arena, sub), get_node_column(arena, sub), &
                'direct LIRIC session supports an array constructor SUB', &
                error_msg)
            return
        end select
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, mismatch, &
            i32_immediate(context%session, 0_c_int64_t), element, error_msg)) return
        if (.not. emit_liric_i1_to_i32(context%session, element, value, &
                                       error_msg)) return
    end subroutine single_image_index

    subroutine constant_dim(arena, dim_index, corank, dim, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: dim_index, corank
        integer, intent(out) :: dim
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: value
        logical :: ok
        character(len=:), allocatable :: keyword
        integer :: value_index

        call set_empty(error_msg)
        call reshape_keyword_arg(arena, dim_index, keyword, value_index)
        call try_const_int64(arena, value_index, value, ok)
        if (.not. ok) then
            call unsupported_feature_error('nonconstant DIM argument', &
                get_node_line(arena, dim_index), get_node_column(arena, dim_index), &
                'direct LIRIC session supports a constant DIM', error_msg)
            return
        end if
        if (value < 1 .or. value > corank) then
            error_msg = 'DIM argument is not a valid codimension'
            return
        end if
        dim = int(value)
    end subroutine constant_dim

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
