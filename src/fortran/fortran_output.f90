! From the tree of a Fortran program with all names and types to the intermediate representation: procedures and statements.
module fortran_output
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: token
  use messages, only: reject
  use tree, only: node, e_name, e_literal, e_intrinsic
  use symbols, only: symbol, symbols_used, types, scope, entry, b_character, b_derived, s_variable, s_constant, intent_out
  use intrinsics, only: i_achar, i_move_alloc
  use constant_values, only: find_value, get_character
  use array_sizes, only: part
  use rule_numbers, only: r_main_program, r_execution_part, r_module_subprogram_part, r_internal_subprogram_part, &
                          r_function_subprogram, r_subroutine_subprogram, r_block, r_if_stmt, r_if_construct, r_if_then_stmt, &
                          r_else_if_stmt, r_else_stmt, r_do_construct, r_case_construct, r_assignment_stmt, r_call_stmt, &
                          r_allocate_stmt, r_deallocate_stmt, r_return_stmt, r_stop_stmt, r_cycle_stmt, r_exit_stmt, &
                          r_case_stmt, r_case_value
  use ir, only: t_none, t_i32, t_i64, t_u8, t_u64, o_data, o_end_data, o_zeros, o_constant, o_address, o_local, o_parameter, &
                o_load, o_store, o_add, o_subtract, o_multiply, o_divide, o_and, o_equal, o_not_equal, o_less_equal, &
                o_greater_equal, o_convert, o_call, o_return, o_block, o_loop, o_if, o_else, o_end, o_branch, o_branch_if, &
                o_label, o_jump, o_switch, o_case, o_copy_memory, add_operation
  use ir_writer, only: local_top, add, add_plain, add_number, open_procedure, close_procedure, reserve_local, load_local
  use data_image, only: constants
  use assembly_calls, only: open_assembly_calls, note_procedure
  use fortran_layout, only: lay_out_types, name_symbols, bytes_of, ir_type, variable_bytes, parameter_count, has_allocatable, &
                            has_start, write_start, write_template, write_message, d_address, d_origin, d_lower, d_extent, &
                                d_stride, &
                            descriptor_bytes
  use fortran_values, only: write_value, write_as, write_address, write_text, write_text_address, write_character, write_length, &
                            write_call, is_one_character, load_descriptor, n_assign, n_compare, n_fail, n_allocate, &
                            n_free, n_stop, n_start, n_memory
  implicit none
  private
  public :: write_program

  integer :: depth                                   ! open blocks in the output
  integer :: labels                                  ! used in this unit

  ! Constructs that exit and cycle can leave
  integer, parameter :: loop_limit = 200
  integer :: loops
  integer :: loop_name(loop_limit), loop_exit(loop_limit), &
             loop_cycle(loop_limit)    ! depth of the block. cycle: 0 if it is no loop

  integer, parameter :: case_limit = 4000, range_limit = 256     ! a longer range is compared, not listed
  integer(int64) :: case_number(case_limit)          ! of all open select case constructs, each in the order of the numbers
  integer :: case_label(case_limit), cases

contains

  subroutine write_program(program)
    integer, intent(in) :: program
    integer :: n, s
    call lay_out_types()
    call name_symbols()
    call open_assembly_calls()
    labels = 0
    cases = 0
    do s = 1, symbols_used
      if (symbol(s)%token == 0 .or. symbol(s)%argument > 0 .or. symbol(s)%place == 0) cycle
      if (symbol(s)%kind == s_variable .and. symbol(s)%is_saved) call write_start(s)
      if (symbol(s)%kind == s_constant) call write_start(s)
    end do
    n = node(program)%child
    do while (n > 0)
      call write_unit(n)
      n = node(n)%next
    end do
  end subroutine write_program

  recursive subroutine write_unit(n)
    integer, intent(in) :: n
    integer :: child
    if (node(n)%kind == r_main_program) call write_procedure(n, n_start)
    if (node(n)%kind == r_function_subprogram .or. node(n)%kind == r_subroutine_subprogram) &
      call write_procedure(n, int(symbol(node(n)%symbol)%place))
    child = node(n)%child
    do while (child > 0)
      select case (node(child)%kind)
      case (r_module_subprogram_part, r_internal_subprogram_part, r_function_subprogram, r_subroutine_subprogram)
        call write_unit(child)
      end select
      child = node(child)%next
    end do
  end subroutine write_unit

  ! ------ Procedures

  subroutine write_procedure(n, name)
    integer, intent(in) :: n, name
    integer :: s, child, result
    s = node(n)%symbol
    call open_procedure(name)
    call note_procedure(s)
    if (name == n_start) then                        ! the memory of allocatable arrays, see library/memory.a2
      call add_operation(constants, o_data, t_none, n_memory, 8_int64)
      call add_operation(constants, o_zeros, t_none, 0, 512_int64)
      call add_operation(constants, o_end_data, t_none, 0, 0_int64)
    end if
    depth = 0
    loops = 0
    call open_variables(symbol(s)%inner)
    call open_block(o_block)
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == r_execution_part) call write_statements(child)
      child = node(child)%next
    end do
    call close_block()
    call free_variables(symbol(s)%inner)
    result = symbol(s)%result
    if (result > 0) then
      call add(o_local, t_none, 0, symbol(result)%place)
      call add_plain(o_load, ir_type(symbol(result)%type))
      call add_plain(o_return, ir_type(symbol(result)%type))
    else
      call add_plain(o_return, t_none)
    end if
    call close_procedure()
  end subroutine write_procedure

  function is_local(s) result(answer)                ! declared here and not saved
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_variable .and. symbol(s)%argument == 0 .and. .not. symbol(s)%is_saved
  end function is_local

  subroutine open_variables(place)                   ! of a scope
    integer, intent(in) :: place
    integer :: e, s, slot
    slot = 0
    e = scope(place)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%scope == place .and. symbol(s)%kind == s_variable) then
        if (symbol(s)%argument > 0) then
          symbol(s)%place = slot
          slot = slot + parameter_count(s)
        else if (is_local(s)) then
          call reserve_local(variable_bytes(s), 8, symbol(s)%place)
        end if
        call open_variable(s)
      end if
      e = entry(e)%next
    end do
  end subroutine open_variables

  subroutine open_variable(s)                        ! allocatable arrays are not allocated, components have their initial values
    integer, intent(in) :: s
    integer(int64) :: target, rest
    logical :: is_new
    is_new = symbol(s)%argument > 0 .and. symbol(s)%intent == intent_out .and. &
             .not. (symbol(s)%rank > 0 .and. .not. symbol(s)%is_allocatable)
    if (symbol(s)%is_allocatable) then
      if (is_local(s)) then
        call add(o_local, t_none, 0, symbol(s)%place + d_address)
        call add(o_constant, t_u64, 0, 0_int64)
        call add_plain(o_store, t_u64)
      else if (is_new) then
        call open_address(target)
        call load_parameter(symbol(s)%place)
        call add_plain(o_store, t_u64)
        call write_free(symbol(s)%type, target, .false.)
      end if
    else if (has_start(symbol(s)%type)) then
      if (is_local(s) .and. symbol(s)%elements == 1) then
        call add(o_local, t_none, 0, symbol(s)%place)
        call write_new_value(symbol(s)%type)
      else if (is_local(s)) then
        call reserve_local(8_int64, 8, target)
        call reserve_local(8_int64, 8, rest)
        call add(o_local, t_none, 0, target)
        call add(o_local, t_none, 0, symbol(s)%place)
        call add_plain(o_store, t_u64)
        call set_local(rest, t_i64, symbol(s)%elements)
        call write_new_values(symbol(s)%type, target, rest)
      else if (is_new) then
        if (has_allocatable(symbol(s)%type)) then
          call open_address(target)
          call load_parameter(symbol(s)%place)
          call add_plain(o_store, t_u64)
          call free_components(symbol(s)%type, target)
        end if
        call load_parameter(symbol(s)%place)
        call write_new_value(symbol(s)%type)
      end if
    end if
  end subroutine open_variable

  subroutine free_variables(place)                   ! local allocatable arrays
    integer, intent(in) :: place
    integer(int64) :: address
    integer :: e, s
    e = scope(place)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%scope == place .and. symbol(s)%is_allocatable .and. is_local(s)) then
        call open_address(address)
        call add(o_local, t_none, 0, symbol(s)%place)
        call add_plain(o_store, t_u64)
        call write_free(symbol(s)%type, address, .false.)
      end if
      e = entry(e)%next
    end do
  end subroutine free_variables

  subroutine load_parameter(slot)                    ! an address
    integer(int64), intent(in) :: slot
    call add(o_parameter, t_none, 0, slot)
    call add_plain(o_load, t_u64)
  end subroutine load_parameter

  ! ------ New variables of derived types

  subroutine write_new_value(type)                   ! into the variable whose address stands on the stack
    integer, intent(in) :: type
    integer :: name
    call write_template(type, name)
    call copy_new_value(type, name)
  end subroutine write_new_value

  subroutine copy_new_value(type, name)
    integer, intent(in) :: type, name
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call add_plain(o_copy_memory, t_none)
  end subroutine copy_new_value

  subroutine write_new_values(type, target, rest)    ! address of the first variable and their number, both are used up
    integer, intent(in) :: type
    integer(int64), intent(in) :: target, rest
    integer :: name
    call write_template(type, name)
    call open_counted_loop(rest)
    call load_local(target, t_u64)
    call copy_new_value(type, name)
    call change_local(target, t_u64, o_add, bytes_of(type))
    call close_counted_loop(rest)
  end subroutine write_new_values

  ! ------ Memory of allocatable arrays

  subroutine write_allocation(n)                     ! allocate (a(size))
    integer, intent(in) :: n
    integer(int64) :: place, target, rest, bytes
    integer :: object, type
    object = node(node(n)%child)%child
    type = node(object)%type
    bytes = bytes_of(type)
    if (bytes < 0) call reject(node(n)%token, 'length not supported here')
    call open_address(place)
    call write_address(object)
    call add_plain(o_store, t_u64)
    call load_local(place, t_u64)
    call load_descriptor(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call fail_if('allocate: the array is already allocated')
    call reserve_local(8_int64, 8, rest)
    call add(o_local, t_none, 0, rest)
    call write_as(node(object)%next, t_i64)
    call add_plain(o_store, t_i64)
    call load_local(rest, t_i64)
    call add_number(o_less_equal, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(rest, t_i64, 0_int64)
    call close_block()
    call open_field(place, d_extent)
    call load_local(rest, t_i64)
    call add_plain(o_store, t_i64)
    call open_field(place, d_lower)
    call add(o_constant, t_i64, 0, 1_int64)
    call add_plain(o_store, t_i64)
    call open_field(place, d_stride)
    call add(o_constant, t_i64, 0, bytes)
    call add_plain(o_store, t_i64)
    call open_address(target)
    call load_local(rest, t_i64)
    call add_number(o_multiply, t_i64, bytes)
    call add(o_call, t_u64, n_allocate, 1_int64)
    call add_plain(o_store, t_u64)
    call open_field(place, d_address)
    call load_local(target, t_u64)
    call add_plain(o_store, t_u64)
    call open_field(place, d_origin)
    call load_local(target, t_u64)
    call add_number(o_subtract, t_u64, bytes)
    call add_plain(o_store, t_u64)
    if (has_start(type)) call write_new_values(type, target, rest)
  end subroutine write_allocation

  subroutine open_field(place, field)                ! its address in the descriptor whose address is in a local variable
    integer(int64), intent(in) :: place
    integer, intent(in) :: field
    call load_local(place, t_u64)
    if (field > 0) call add_number(o_add, t_u64, int(field, int64))
  end subroutine open_field

  subroutine fail_if(message)                        ! if the value on the stack is 1
    character(len=*), intent(in) :: message
    integer :: name
    call write_message(message, name)
    call open_block(o_if)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i32, 0, int(len(message), int64))
    call add(o_call, t_none, n_fail, 2_int64)
    call close_block()
  end subroutine fail_if

  subroutine open_address(place)                     ! a local variable for the address that the caller writes and stores
    integer(int64), intent(out) :: place
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
  end subroutine open_address

  recursive subroutine write_free(type, place, is_needed)        ! an array. The address of its descriptor is in a local variable
    integer, intent(in) :: type
    integer(int64), intent(in) :: place
    logical, intent(in) :: is_needed                 ! an error if there is none
    integer(int64) :: target, rest
    call load_local(place, t_u64)
    call load_descriptor(d_address, t_u64)
    if (is_needed) then
      call add_number(o_equal, t_u64, 0_int64)
      call fail_if('deallocate: the array is not allocated')
      call open_block(o_block)
    else
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
    end if
    if (has_allocatable(type)) then
      call reserve_local(8_int64, 8, rest)
      call open_address(target)
      call load_local(place, t_u64)
      call load_descriptor(d_address, t_u64)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, rest)
      call load_local(place, t_u64)
      call load_descriptor(d_extent, t_i64)
      call add_plain(o_store, t_i64)
      call open_counted_loop(rest)
      call free_components(type, target)
      call change_local(target, t_u64, o_add, bytes_of(type))
      call close_counted_loop(rest)
    end if
    call load_local(place, t_u64)                    ! number of bytes, address
    call load_descriptor(d_extent, t_i64)
    call add_number(o_multiply, t_i64, bytes_of(type))
    call load_local(place, t_u64)
    call load_descriptor(d_address, t_u64)
    call add(o_call, t_none, n_free, 2_int64)
    call open_field(place, d_address)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
    call close_block()
  end subroutine write_free

  recursive subroutine free_components(type, place)  ! of the value whose address is in a local variable
    integer, intent(in) :: type
    integer(int64), intent(in) :: place
    integer(int64) :: inner
    integer :: e, s
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%is_allocatable) then
        call open_address(inner)
        call open_field(place, int(symbol(s)%place))
        call add_plain(o_store, t_u64)
        call write_free(symbol(s)%type, inner, .false.)
      else if (has_allocatable(symbol(s)%type)) then
        if (symbol(s)%rank > 0) call reject(symbol(s)%token, 'array of a type with allocatable components not supported here')
        call open_address(inner)
        call open_field(place, int(symbol(s)%place))
        call add_plain(o_store, t_u64)
        call free_components(symbol(s)%type, inner)
      end if
      e = entry(e)%next
    end do
  end subroutine free_components

  subroutine write_move(from, to)                    ! move_alloc
    integer, intent(in) :: from, to
    integer(int64) :: place
    call open_address(place)
    call write_address(to)
    call add_plain(o_store, t_u64)
    call write_free(node(to)%type, place, .false.)
    call write_address(to)
    call write_address(from)
    call add(o_constant, t_u64, 0, int(descriptor_bytes, int64))
    call add_plain(o_copy_memory, t_none)
    call write_address(from)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
  end subroutine write_move

  ! ------ Blocks and local variables of the compiler

  subroutine open_block(operation)                   ! block, loop or if
    integer, intent(in) :: operation
    call add_plain(operation, t_none)
    depth = depth + 1
  end subroutine open_block

  subroutine close_block()
    call add_plain(o_end, t_none)
    depth = depth - 1
  end subroutine close_block

  subroutine branch(target, is_conditional)          ! to the block with this depth
    integer, intent(in) :: target
    logical, intent(in) :: is_conditional
    if (is_conditional) call add(o_branch_if, t_none, 0, int(depth - target, int64))
    if (.not. is_conditional) call add(o_branch, t_none, 0, int(depth - target, int64))
  end subroutine branch

  subroutine set_local(place, type, n)
    integer(int64), intent(in) :: place, n
    integer, intent(in) :: type
    call add(o_local, t_none, 0, place)
    call add(o_constant, type, 0, n)
    call add_plain(o_store, type)
  end subroutine set_local

  subroutine change_local(place, type, operation, n)
    integer(int64), intent(in) :: place, n
    integer, intent(in) :: type, operation
    call add(o_local, t_none, 0, place)
    call load_local(place, type)
    call add_number(operation, type, n)
    call add_plain(o_store, type)
  end subroutine change_local

  subroutine open_counted_loop(rest)                 ! as often as the local variable says
    integer(int64), intent(in) :: rest
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(rest, t_i64)
    call add_number(o_less_equal, t_i64, 0_int64)
    call branch(depth - 1, .true.)
  end subroutine open_counted_loop

  subroutine close_counted_loop(rest)
    integer(int64), intent(in) :: rest
    call change_local(rest, t_i64, o_subtract, 1_int64)
    call branch(depth, .false.)
    call close_block()
    call close_block()
  end subroutine close_counted_loop

  ! ------ Statements

  recursive subroutine write_statements(n)           ! all in a block
    integer, intent(in) :: n
    integer :: child
    integer(int64) :: top
    child = node(n)%child
    do while (child > 0)
      top = local_top                                ! what a statement needs for its values is free behind it
      call write_statement(child)
      local_top = top
      child = node(child)%next
    end do
  end subroutine write_statements

  recursive subroutine write_statement(n)
    integer, intent(in) :: n
    integer :: child
    integer(int64) :: place
    child = node(n)%child
    select case (node(n)%kind)
    case (r_assignment_stmt)
      call write_assignment(child, node(child)%next)
    case (r_call_stmt)
      if (node(child)%kind == e_intrinsic) then
        if (node(child)%symbol /= i_move_alloc) call reject(node(n)%token, 'not supported here')
        call write_move(part(child, 2), part(child, 3))
      else
        call write_call(child)
      end if
    case (r_if_stmt)
      call write_value(child)
      call open_block(o_if)
      call write_statement(node(child)%next)
      call close_block()
    case (r_if_construct)
      call write_if(child)
    case (r_do_construct)
      call write_loop(child)
    case (r_case_construct)
      call write_selection(child)
    case (r_exit_stmt)
      call leave(n, .true.)
    case (r_cycle_stmt)
      call leave(n, .false.)
    case (r_return_stmt)
      call branch(1, .false.)
    case (r_stop_stmt)
      if (child > 0) call write_as(node(child)%child, t_i64)
      if (child == 0) call add(o_constant, t_i64, 0, 0_int64)
      call add(o_call, t_none, n_stop, 1_int64)
    case (r_allocate_stmt)
      do while (child > 0)
        call write_allocation(child)
        child = node(child)%next
      end do
    case (r_deallocate_stmt)
      do while (child > 0)
        call open_address(place)
        call write_address(node(child)%child)
        call add_plain(o_store, t_u64)
        call write_free(node(node(child)%child)%type, place, .true.)
        child = node(child)%next
      end do
    end select
  end subroutine write_statement

  subroutine write_assignment(a, b)
    integer, intent(in) :: a, b
    select case (types(node(a)%type)%base)
    case (b_character)
      if (is_one_character(a) .and. is_one_character(b)) then
        call write_text_address(a)
        call write_character(b)
        call add_plain(o_store, t_u8)
      else
        call write_direction(a, b)
        call write_text(b)
        call write_text(a)
        call add(o_call, t_none, n_assign, 5_int64)
      end if
    case (b_derived)
      if (has_allocatable(node(a)%type)) call reject(node(a)%token, 'assignment of allocatable components not supported')
      call write_address(a)
      call write_address(b)
      call add(o_constant, t_u64, 0, bytes_of(node(a)%type))
      call add_plain(o_copy_memory, t_none)
    case default
      call write_address(a)
      call write_as(b, ir_type(node(a)%type))
      call add_plain(o_store, ir_type(node(a)%type))
    end select
  end subroutine write_assignment

  subroutine write_direction(a, b)                   ! 1 if the text b can be copied to a from its beginning
    integer, intent(in) :: a, b
    if (variable_of(a) > 0 .and. variable_of(a) == variable_of(b)) then
      call write_text_address(a)
      call write_text_address(b)
      call add_plain(o_less_equal, t_u64)
    else
      call add(o_constant, t_i32, 0, 1_int64)
    end if
  end subroutine write_direction

  recursive function variable_of(n) result(s)        ! to which a part belongs, 0: none
    integer, intent(in) :: n
    integer :: s
    s = 0
    if (node(n)%kind == e_literal .or. node(n)%kind == e_intrinsic) return
    if (node(n)%kind == e_name) s = node(n)%symbol
    if (node(n)%kind /= e_name) s = variable_of(node(n)%child)
  end function variable_of

  recursive subroutine write_if(first)               ! if-then-stmt, block, else-if-stmt, block, ...
    integer, intent(in) :: first
    integer :: n, open_ifs, name
    integer(int64) :: top
    open_ifs = 0
    n = first
    do while (n > 0)
      select case (node(n)%kind)
      case (r_if_then_stmt, r_else_if_stmt)
        if (node(n)%kind == r_else_if_stmt) call add_plain(o_else, t_none)
        top = local_top
        name = construct_name(n)
        call write_value(behind_name(n))
        call open_block(o_if)
        local_top = top
        open_ifs = open_ifs + 1
        if (n == first) call open_construct(n, name, depth, 0)
      case (r_else_stmt)
        call add_plain(o_else, t_none)
      case (r_block)
        call write_statements(n)
      end select
      n = node(n)%next
    end do
    do while (open_ifs > 0)
      call close_block()
      open_ifs = open_ifs - 1
    end do
    loops = loops - 1
  end subroutine write_if

  ! ------ Loops

  recursive subroutine write_loop(first)             ! nonlabel-do-stmt, block, end-do-stmt
    integer, intent(in) :: first
    integer :: control, variable, type, outer, body
    integer(int64) :: step, rest
    logical :: is_known
    outer = depth
    control = behind_name(first)
    variable = 0
    step = 1
    if (control > 0) variable = node(control)%child
    if (variable > 0) then
      if (node(variable)%next == 0) variable = 0
    end if
    if (variable > 0) then
      type = ir_type(node(variable)%type)
      if (part(control, 4) > 0) then
        call find_value(part(control, 4), step, is_known)
        if (.not. is_known) call reject(node(part(control, 4))%token, 'the step has to be constant here')
        if (step == 0) call reject(node(part(control, 4))%token, 'the step is 0')
      end if
      call reserve_local(8_int64, 8, rest)
      call add(o_local, t_none, 0, rest)
      call write_as(part(control, 3), t_i64)
      call write_as(part(control, 2), t_i64)
      call add_plain(o_subtract, t_i64)
      call add_number(o_add, t_i64, step)
      if (step /= 1) call add_number(o_divide, t_i64, step)
      call add_plain(o_store, t_i64)
      call write_address(variable)
      call write_as(part(control, 2), type)
      call add_plain(o_store, type)
      call open_counted_loop(rest)
    else
      call open_block(o_block)
      call open_block(o_loop)
      if (control > 0) then
        call write_value(node(control)%child)
        call add_number(o_equal, t_i32, 0_int64)
        call branch(outer + 1, .true.)
      end if
    end if
    call open_block(o_block)
    call open_construct(first, construct_name(first), outer + 1, depth)
    body = node(first)%next
    if (node(body)%kind == r_block) call write_statements(body)
    loops = loops - 1
    call close_block()
    if (variable > 0) then
      call write_address(variable)
      call write_address(variable)
      call add_plain(o_load, type)
      call add_number(o_add, type, step)
      call add_plain(o_store, type)
      call close_counted_loop(rest)
    else
      call branch(outer + 2, .false.)
      call close_block()
      call close_block()
    end if
  end subroutine write_loop

  function construct_name(n) result(name)            ! 0: none
    integer, intent(in) :: n
    integer :: name
    name = 0
    if (node(n)%child == 0) return
    if (node(node(n)%child)%kind == 0) name = token(node(node(n)%child)%token)%value
  end function construct_name

  function behind_name(n) result(child)              ! the first part of a statement that is not the name of the construct
    integer, intent(in) :: n
    integer :: child
    child = node(n)%child
    if (child == 0) return
    if (node(child)%kind == 0) child = node(child)%next
  end function behind_name

  subroutine open_construct(n, name, exit_depth, cycle_depth)
    integer, intent(in) :: n, name, exit_depth, cycle_depth
    if (loops == loop_limit) call reject(node(n)%token, 'too many constructs inside each other')
    loops = loops + 1
    loop_name(loops) = name
    loop_exit(loops) = exit_depth
    loop_cycle(loops) = cycle_depth
  end subroutine open_construct

  subroutine leave(n, is_exit)                       ! exit or cycle, without a name the innermost loop
    integer, intent(in) :: n
    logical, intent(in) :: is_exit
    integer :: i, name
    name = construct_name(n)
    do i = loops, 1, -1
      if (name == 0 .and. loop_cycle(i) > 0 .or. name > 0 .and. loop_name(i) == name) exit
    end do
    if (i == 0) call reject(node(n)%token, 'not inside of such a construct')
    if (is_exit) then
      call branch(loop_exit(i), .false.)
    else
      if (loop_cycle(i) == 0) call reject(node(n)%token, 'no loop')
      call branch(loop_cycle(i), .false.)
    end if
  end subroutine leave

  ! ------ select case. The value is stored, for a text its address and length. Single numbers and short ranges go into a
  ! switch, everything else is compared one after the other

  recursive subroutine write_selection(first)        ! select-case-stmt, case-stmt, block, case-stmt, block, ...
    integer, intent(in) :: first
    integer :: n, value, first_case, first_label, label, default
    integer(int64) :: place
    logical :: is_text
    value = behind_name(first)
    is_text = types(node(value)%type)%base == b_character .and. .not. is_one_character(value)
    call reserve_local(16_int64, 8, place)
    call store_selector(value, is_text, place)
    call open_block(o_block)
    call open_construct(first, construct_name(first), depth, 0)
    first_case = cases + 1
    first_label = labels + 1
    default = 0
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        labels = labels + 1
        if (node(node(n)%child)%child == 0) default = labels
        if (.not. is_text) call list_cases(node(node(n)%child)%child, first_case, labels)
      end if
      n = node(n)%next
    end do
    if (cases >= first_case) call write_switch(first_case, place)
    label = first_label - 1
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        label = label + 1
        call compare_cases(node(node(n)%child)%child, is_text, place, label)
      end if
      n = node(n)%next
    end do
    if (default > 0) call add(o_jump, t_none, default, 0_int64)
    if (default == 0) call branch(depth, .false.)
    label = first_label - 1
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        if (label >= first_label) call branch(depth, .false.)
        label = label + 1
        call add(o_label, t_none, label, 0_int64)
      else if (node(n)%kind == r_block) then
        call write_statements(n)
      end if
      n = node(n)%next
    end do
    call close_block()
    loops = loops - 1
  end subroutine write_selection

  subroutine store_selector(value, is_text, place)
    integer, intent(in) :: value
    logical, intent(in) :: is_text
    integer(int64), intent(in) :: place
    call add(o_local, t_none, 0, place)
    if (is_text) then
      call write_text_address(value)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, place + 8)
      call write_length(value)
      call add_plain(o_store, t_i32)
    else
      if (types(node(value)%type)%base == b_character) then
        call write_character(value)
        call add(o_convert, t_i64, t_u8, 0_int64)
      else
        call write_as(value, t_i64)
      end if
      call add_plain(o_store, t_i64)
    end if
  end subroutine store_selector

  subroutine write_switch(first_case, place)
    integer, intent(in) :: first_case
    integer(int64), intent(in) :: place
    integer :: i
    call load_local(place, t_i64)
    call add(o_switch, t_none, 0, int(cases - first_case + 1, int64))
    do i = first_case, cases
      call add(o_case, t_none, case_label(i), case_number(i))
    end do
    cases = first_case - 1
  end subroutine write_switch

  subroutine find_bounds(range, low, high, has_low, has_high)    ! of a case that is no longer text
    integer, intent(in) :: range
    integer(int64), intent(out) :: low, high
    logical, intent(out) :: has_low, has_high
    integer :: a, b
    call find_limits(range, a, b)
    low = 0
    high = 0
    has_low = a > 0
    has_high = b > 0
    if (has_low) call find_case_number(a, low)
    if (has_high) call find_case_number(b, high)
  end subroutine find_bounds

  subroutine find_limits(range, a, b)                ! 0: open at this end. One value alone is both
    integer, intent(in) :: range
    integer, intent(out) :: a, b
    a = node(range)%child
    b = a
    if (node(range)%kind == r_case_value) return
    if (node(a)%next > 0) then
      b = node(a)%next
    else if (node(range)%token == node(a)%token) then            ! a:
      b = 0
    else                                             ! :b
      a = 0
    end if
    if (a > 0) a = node(a)%child
    if (b > 0) b = node(b)%child
  end subroutine find_limits

  recursive subroutine find_case_number(n, value)
    integer, intent(in) :: n
    integer(int64), intent(out) :: value
    logical :: is_known
    integer :: at, byte
    is_known = .true.
    value = 0
    if (types(node(n)%type)%base /= b_character) then
      call find_value(n, value, is_known)
    else if (types(node(n)%type)%length == 0) then   ! filled with a space
      value = 32
    else if (.not. is_one_character(n)) then
      call reject(node(n)%token, 'needs one character')
    else if (node(n)%kind == e_literal) then
      at = 0
      call get_character(node(n)%token, at, byte)
      value = byte
    else if (node(n)%kind == e_name) then
      call find_case_number(symbol(node(n)%symbol)%start, value)
    else if (node(n)%kind == e_intrinsic .and. node(n)%symbol == i_achar) then
      call find_value(part(n, 2), value, is_known)
    else
      is_known = .false.
    end if
    if (.not. is_known) call reject(node(n)%token, 'has to be constant')
  end subroutine find_case_number

  subroutine list_cases(first, first_case, label)    ! in the order of the numbers
    integer, intent(in) :: first, first_case, label
    integer(int64) :: low, high, number
    logical :: has_low, has_high
    integer :: range, i
    range = first
    do while (range > 0)
      call find_bounds(range, low, high, has_low, has_high)
      if (has_low .and. has_high .and. high - low < range_limit) then
        do number = low, high
          if (cases == case_limit) call reject(node(range)%token, 'too many cases')
          i = cases
          do while (i >= first_case)
            if (case_number(i) < number) exit
            if (case_number(i) == number) call reject(node(range)%token, 'this case occurs twice')
            case_number(i + 1) = case_number(i)
            case_label(i + 1) = case_label(i)
            i = i - 1
          end do
          cases = cases + 1
          case_number(i + 1) = number
          case_label(i + 1) = label
        end do
      end if
      range = node(range)%next
    end do
  end subroutine list_cases

  subroutine compare_cases(first, is_text, place, label)
    integer, intent(in) :: first, label
    logical, intent(in) :: is_text
    integer(int64), intent(in) :: place
    integer(int64) :: low, high
    logical :: has_low, has_high
    integer :: range
    range = first
    do while (range > 0)
      if (is_text) then
        call compare_text_case(range, place)
      else
        call find_bounds(range, low, high, has_low, has_high)
        if (has_low .and. has_high .and. high - low < range_limit) then
          range = node(range)%next
          cycle
        end if
        call add(o_constant, t_i32, 0, 1_int64)
        if (has_low) call compare_number(place, o_greater_equal, low)
        if (has_high) call compare_number(place, o_less_equal, high)
      end if
      call open_block(o_if)
      call add(o_jump, t_none, label, 0_int64)
      call close_block()
      range = node(range)%next
    end do
  end subroutine compare_cases

  subroutine compare_number(place, operation, bound)             ! and with the condition before it
    integer(int64), intent(in) :: place, bound
    integer, intent(in) :: operation
    call load_local(place, t_i64)
    call add_number(operation, t_i64, bound)
    call add_plain(o_and, t_i32)
  end subroutine compare_number

  subroutine compare_text_case(range, place)
    integer, intent(in) :: range
    integer(int64), intent(in) :: place
    integer :: a, b
    call find_limits(range, a, b)
    if (a == b) then
      call compare_text(a, place, o_equal)
      return
    end if
    call add(o_constant, t_i32, 0, 1_int64)
    if (a > 0) then
      call compare_text(a, place, o_greater_equal)
      call add_plain(o_and, t_i32)
    end if
    if (b > 0) then
      call compare_text(b, place, o_less_equal)
      call add_plain(o_and, t_i32)
    end if
  end subroutine compare_text_case

  subroutine compare_text(n, place, operation)
    integer, intent(in) :: n, operation
    integer(int64), intent(in) :: place
    call write_text(n)
    call load_local(place, t_u64)
    call load_local(place + 8, t_i32)
    call add(o_call, t_i32, n_compare, 4_int64)
    call add_number(operation, t_i32, 0_int64)
  end subroutine compare_text
end module fortran_output
