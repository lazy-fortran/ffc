! From the tree of an expression to the intermediate representation.
!
! The value of a struct is its address. A struct as argument is copied, and the procedure gets the address of the copy. A function with a
! struct as result gets the address for it as its first parameter. Only code translated by ffc calls each other, so this need not
! follow the conventions of other compilers.
module c_output
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: operation, code_list, add_operation, type_bytes, type_is_signed, type_is_real, t_none, t_i8, t_i32, t_i64, &
                t_u8, t_u64, o_procedure, o_end_procedure, o_constant, o_address, o_procedure_address, o_local, o_parameter, &
                o_load, o_store, o_assign, o_duplicate, o_add, o_subtract, o_and, o_or, o_xor, o_shift_left, o_shift_right, &
                o_negate, o_equal, o_not_equal, o_greater_equal, o_convert, o_call, o_call_address, o_if, o_else, o_end, &
                o_copy_memory
  use c_types, only: types, member, is_scalar, is_record, stack_type, c_bool
  use c_tree, only: node, wrapped, n_constant, n_local, n_parameter, n_data, n_procedure, n_load, n_bits, n_unary, n_binary, &
                    n_both, n_either, n_choice, n_assign, n_update, n_convert, n_pair, n_call
  use c_tokens, only: stop_with
  implicit none
  private
  public :: code, open_procedure, close_procedure, reserve_local, local_top, add, add_plain, write_value, write_effect, &
            write_condition, write_address, write_store

  type(code_list) :: code                            ! of the present unit
  integer(int64) :: local_top, local_most            ! bytes of local memory in use, and the most so far
  integer :: procedure_place                         ! operation that begins the present procedure

contains

  subroutine add(operation, type, a, n)
    integer, intent(in) :: operation, type, a
    integer(int64), intent(in) :: n
    call add_operation(code, operation, type, a, n)
  end subroutine add

  subroutine add_plain(operation, type)
    integer, intent(in) :: operation, type
    call add_operation(code, operation, type, 0, 0_int64)
  end subroutine add_plain

  subroutine open_procedure(name)
    integer, intent(in) :: name
    call add(o_procedure, t_none, name, 0_int64)
    procedure_place = code%count
    local_top = 0
    local_most = 0
  end subroutine open_procedure

  subroutine close_procedure()
    call add_plain(o_end_procedure, t_none)
    code%op(procedure_place)%n = local_most
  end subroutine close_procedure

  subroutine reserve_local(bytes, alignment, offset)
    integer(int64), intent(in) :: bytes
    integer, intent(in) :: alignment
    integer(int64), intent(out) :: offset
    offset = alignment*((local_top + alignment - 1)/alignment)
    local_top = offset + bytes
    local_most = max(local_most, local_top)
  end subroutine reserve_local

  subroutine load_local(offset, type)
    integer(int64), intent(in) :: offset
    integer, intent(in) :: type
    call add(o_local, t_none, 0, offset)
    call add_plain(o_load, type)
  end subroutine load_local

  subroutine add_number(operation, type, n)          ! operation with a constant as second operand
    integer, intent(in) :: operation, type
    integer(int64), intent(in) :: n
    call add(o_constant, type, 0, n)
    call add_plain(operation, type)
  end subroutine add_number

  ! ------ Values

  recursive subroutine write_value(n)
    integer, intent(in) :: n
    integer :: type
    type = stack_type(node(n)%type)
    select case (node(n)%kind)
    case (n_constant)
      call add(o_constant, type, 0, node(n)%value)
    case (n_local)
      call add(o_local, t_none, 0, node(n)%value)
    case (n_parameter)
      call add(o_parameter, t_none, 0, node(n)%value)
    case (n_data)
      call add(o_address, t_none, node(n)%name, node(n)%value)
    case (n_procedure)
      call add(o_procedure_address, t_none, node(n)%name, 0_int64)
    case (n_load)
      call write_value(node(n)%a)
      if (is_scalar(node(n)%type)) call add_plain(o_load, type)
    case (n_bits)
      call write_value(node(n)%a)
      call read_bits(int(node(n)%value))
    case (n_unary)
      call write_value(node(n)%a)
      if (node(n)%code == o_xor) then
        call add_number(o_xor, type, wrapped(-1_int64, type))
      else
        call add_plain(o_negate, type)
      end if
    case (n_binary)
      call write_value(node(n)%a)
      call write_value(node(n)%b)
      call add_plain(node(n)%code, stack_type(node(node(n)%a)%type))
    case (n_both, n_either)
      call write_condition(node(n)%a)
      call add_plain(o_if, t_i32)
      if (node(n)%kind == n_either) then
        call add(o_constant, t_i32, 0, 1_int64)
        call add_plain(o_else, t_none)
      end if
      call write_condition(node(n)%b)
      if (node(n)%kind == n_both) then
        call add_plain(o_else, t_none)
        call add(o_constant, t_i32, 0, 0_int64)
      end if
      call add_plain(o_end, t_none)
    case (n_choice)
      call write_condition(node(n)%a)
      call add_plain(o_if, type)                     ! none for void
      call write_value(node(n)%b)
      call add_plain(o_else, t_none)
      call write_value(node(n)%c)
      call add_plain(o_end, t_none)
    case (n_assign)
      call write_assignment(n, .true.)
    case (n_update)
      call write_update(n, .true.)
    case (n_convert)
      if (type == t_none) then
        call write_effect(node(n)%a)
      else
        call write_value(node(n)%a)
        if (stack_type(node(node(n)%a)%type) /= type) call add(o_convert, type, stack_type(node(node(n)%a)%type), 0_int64)
      end if
    case (n_pair)
      call write_effect(node(n)%a)
      call write_value(node(n)%b)
    case (n_call)
      call write_call(n, .true.)
    end select
  end subroutine write_value

  recursive subroutine write_effect(n)               ! without the value
    integer, intent(in) :: n
    select case (node(n)%kind)
    case (n_constant, n_local, n_parameter, n_data, n_procedure)
    case (n_load, n_bits, n_unary)
      call write_effect(node(n)%a)
    case (n_convert)
      call write_effect(node(n)%a)
    case (n_binary, n_pair)
      call write_effect(node(n)%a)
      call write_effect(node(n)%b)
    case (n_both, n_either)
      call write_condition(node(n)%a)
      if (node(n)%kind == n_either) call add_number(o_equal, t_i32, 0_int64)
      call add_plain(o_if, t_none)
      call write_effect(node(n)%b)
      call add_plain(o_end, t_none)
    case (n_choice)
      call write_condition(node(n)%a)
      call add_plain(o_if, t_none)
      call write_effect(node(n)%b)
      call add_plain(o_else, t_none)
      call write_effect(node(n)%c)
      call add_plain(o_end, t_none)
    case (n_assign)
      call write_assignment(n, .false.)
    case (n_update)
      call write_update(n, .false.)
    case (n_call)
      call write_call(n, .false.)
    end select
  end subroutine write_effect

  ! Leaves an i32 that is not 0 if the value is true
  recursive subroutine write_condition(n)
    integer, intent(in) :: n
    integer :: type
    call write_value(n)
    if (node(n)%kind == n_both .or. node(n)%kind == n_either) return
    if (node(n)%kind == n_binary .and. node(n)%code >= o_equal .and. node(n)%code <= o_greater_equal) return
    type = stack_type(node(n)%type)
    if (type == t_none .or. .not. is_scalar(node(n)%type)) call stop_with('condition without a number')
    call add_number(o_not_equal, type, 0_int64)
  end subroutine write_condition

  recursive subroutine write_address(n)              ! of an object
    integer, intent(in) :: n
    call write_value(node(n)%a)
  end subroutine write_address

  ! ------ Assignments

  recursive subroutine write_assignment(n, needed)
    integer, intent(in) :: n
    logical, intent(in) :: needed
    integer :: a, b
    integer(int64) :: place
    a = node(n)%a
    b = node(n)%b
    if (node(a)%kind == n_bits) then
      call write_bits(n, needed)
    else if (is_scalar(node(n)%type)) then
      call write_value(node(a)%a)
      call write_value(b)
      if (needed) call add_plain(o_assign, stack_type(node(n)%type))
      if (.not. needed) call add_plain(o_store, stack_type(node(n)%type))
    else
      place = 0
      if (needed) then
        call reserve_local(8_int64, 8, place)
        call add(o_local, t_none, 0, place)
      end if
      call write_value(node(a)%a)
      if (needed) call add_plain(o_assign, t_u64)
      call write_value(b)
      call add(o_constant, t_u64, 0, types(node(n)%type)%bytes)
      call add_plain(o_copy_memory, t_none)
      if (needed) call load_local(place, t_u64)
    end if
  end subroutine write_assignment

  subroutine write_store(type)                       ! address and value stand on the stack, for a struct two addresses
    integer, intent(in) :: type
    if (is_scalar(type)) then
      call add_plain(o_store, stack_type(type))
    else
      call add(o_constant, t_u64, 0, types(type)%bytes)
      call add_plain(o_copy_memory, t_none)
    end if
  end subroutine write_store

  recursive subroutine write_update(n, needed)
    integer, intent(in) :: n
    logical, intent(in) :: needed
    integer :: a, type, inverse
    a = node(n)%a
    if (node(a)%kind == n_bits) then
      call write_bits(n, needed)
      return
    end if
    type = stack_type(node(n)%type)
    call write_value(node(a)%a)
    call add_plain(o_duplicate, t_none)
    call add_plain(o_load, type)
    call write_new_value(n, type)
    if (.not. needed) then
      call add_plain(o_store, type)
      return
    end if
    call add_plain(o_assign, type)
    if (node(n)%value == 1) then                     ! x++: the old value is the new one minus 1
      inverse = o_subtract
      if (node(n)%code == o_subtract) inverse = o_add
      if (type_is_real(type)) then
        call write_value(node(n)%b)
        if (stack_type(node(n)%c) /= type) call add(o_convert, type, stack_type(node(n)%c), 0_int64)
        call add_plain(inverse, type)
      else
        call add_number(inverse, type, node(node(n)%b)%value)
      end if
    end if
  end subroutine write_update

  recursive subroutine write_new_value(n, type)      ! the old value of an update stands on the stack
    integer, intent(in) :: n, type
    integer :: middle
    middle = stack_type(node(n)%c)
    if (middle /= type) call add(o_convert, middle, type, 0_int64)
    call write_value(node(n)%b)
    call add_plain(node(n)%code, middle)
    if (node(n)%type == c_bool) then
      call add_number(o_not_equal, middle, 0_int64)
      return
    end if
    if (middle /= type) call add(o_convert, type, middle, 0_int64)
  end subroutine write_new_value

  ! ------ Bit-fields

  subroutine read_bits(m)                            ! the address of the unit stands on the stack
    integer, intent(in) :: m
    integer :: type, wide, unit
    type = stack_type(member(m)%type)
    unit = 8*type_bytes(type)
    call add_plain(o_load, type)
    if (type_is_signed(type)) then
      wide = t_i64
      call add(o_convert, wide, type, 0_int64)
      call add_shift(o_shift_left, wide, 64 - member(m)%bit - member(m)%width)
      call add_shift(o_shift_right, wide, 64 - member(m)%width)
      call add(o_convert, type, wide, 0_int64)
    else
      call add_shift(o_shift_right, type, member(m)%bit)
      if (member(m)%bit + member(m)%width < unit) call add_number(o_and, type, mask_of(m))
    end if
  end subroutine read_bits

  subroutine add_shift(operation, type, count)
    integer, intent(in) :: operation, type, count
    if (count == 0) return
    call add(o_constant, t_i32, 0, int(count, int64))
    call add_plain(operation, type)
  end subroutine add_shift

  function mask_of(m) result(mask)
    integer, intent(in) :: m
    integer(int64) :: mask
    mask = -1
    if (member(m)%width < 64) mask = ishft(1_int64, member(m)%width) - 1
  end function mask_of

  ! Assignment or update of a bit-field. The new value is calculated before the unit is read, because it can change the unit
  recursive subroutine write_bits(n, needed)
    integer, intent(in) :: n
    logical, intent(in) :: needed
    integer :: a, m, type, unsigned
    integer(int64) :: address, new, old, mask
    a = node(n)%a
    m = int(node(a)%value)
    type = stack_type(member(m)%type)
    unsigned = type
    if (type_is_signed(type)) unsigned = type + t_u8 - t_i8
    call reserve_local(8_int64, 8, address)
    call reserve_local(8_int64, 8, new)
    call reserve_local(8_int64, 8, old)
    call add(o_local, t_none, 0, address)
    call write_value(node(a)%a)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, new)
    if (node(n)%kind == n_assign) then
      call write_value(node(n)%b)
    else
      if (needed .and. node(n)%value == 1) call add(o_local, t_none, 0, old)
      call load_local(address, t_u64)
      call read_bits(m)
      if (needed .and. node(n)%value == 1) call add_plain(o_assign, type)
      call write_new_value(n, type)
    end if
    call add_plain(o_store, type)
    mask = mask_of(m)
    call load_local(address, t_u64)
    call load_local(address, t_u64)
    call add_plain(o_load, unsigned)
    call add_number(o_and, unsigned, wrapped(-1 - ishft(mask, member(m)%bit), unsigned))
    call load_local(new, unsigned)
    call add_number(o_and, unsigned, wrapped(mask, unsigned))
    call add_shift(o_shift_left, unsigned, member(m)%bit)
    call add_plain(o_or, unsigned)
    call add_plain(o_store, unsigned)
    if (.not. needed) return
    if (node(n)%value == 1 .and. node(n)%kind == n_update) then
      call load_local(old, type)
    else
      call load_local(address, t_u64)
      call read_bits(m)
    end if
  end subroutine write_bits

  ! ------ Calls

  recursive subroutine write_call(n, needed)
    integer, intent(in) :: n
    logical, intent(in) :: needed
    integer :: count, type
    integer(int64) :: place
    count = 0
    call write_arguments(node(n)%b, count)
    type = stack_type(node(n)%type)
    place = 0
    if (is_record(node(n)%type)) then
      call reserve_local(types(node(n)%type)%bytes, 8, place)
      call add(o_local, t_none, 0, place)
      count = count + 1
      type = t_none
    end if
    if (.not. needed) type = t_none
    if (node(node(n)%a)%kind == n_procedure) then
      call add(o_call, type, node(node(n)%a)%name, int(count, int64))
    else
      call write_value(node(n)%a)
      call add(o_call_address, type, 0, int(count, int64))
    end if
    if (needed .and. is_record(node(n)%type)) call add(o_local, t_none, 0, place)
  end subroutine write_call

  recursive subroutine write_arguments(first, count) ! the last one first
    integer, intent(in) :: first
    integer, intent(inout) :: count
    integer(int64) :: place
    integer :: type
    if (first == 0) return
    call write_arguments(node(first)%next, count)
    type = node(first)%type
    if (is_record(type)) then
      call reserve_local(types(type)%bytes, 8, place)
      call add(o_local, t_none, 0, place)
      call write_value(first)
      call write_store(type)
      call add(o_local, t_none, 0, place)
    else
      call write_value(first)
    end if
    count = count + 1
  end subroutine write_arguments

end module c_output
