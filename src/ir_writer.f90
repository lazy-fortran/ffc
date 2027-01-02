! Writes the operations of a procedure one behind the other. Fortran and C use it.
module ir_writer
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: code_list, operation, add_operation, o_constant, o_end_procedure, o_load, o_store, o_local, o_procedure, &
                o_vectors, o_elsewhere, t_none, t_i64, o_end, o_variable, o_branch, o_branch_if, o_block, o_loop, &
                o_less_equal, o_add, o_subtract, o_multiply, &
                o_negate, o_square_root, o_equal, o_greater_equal, o_convert, o_call, o_call_address, o_return, o_copy_memory, &
                o_shift_left, &
                o_shift_right, o_if, t_i32, t_u16, t_u64, t_f16, t_f32, t_f64, t_x10, t_x16, t_i128, t_u128
  use wide_numbers, only: wide_number, unpack_short, pack_wide
  implicit none
  private
  public :: code, local_top, add, add_plain, add_number, open_procedure, vector_name, stands_elsewhere, close_procedure
  public :: reserve_local, latest_variable, drop_variable, load_local
  public :: depth, open_block, close_block, branch, set_local, change_local, open_counted_loop, close_counted_loop, make_room

  ! Names of the procedures for numbers with 16 bytes, see ffc_rt_wide
  integer, parameter :: wide_names = 25
  integer, parameter :: w_operate = 1, w_compare = 2, w_negate = 3, w_root = 4, w_from_real = 5, w_to_real = 6, &
                        w_from_integer = 7, w_to_integer = 8, w_change_kind = 9, w_operate_long = 10, w_negate_long = 11, &
                        w_shift_long = 12, w_compare_long = 13, w_long_from_real = 14, w_long_to_real = 15, &
                        w_long_from_wide = 16, w_long_to_wide = 17, w_long_from_integer = 18, &
                        w_half_bits = 19, w_half_number = 20, w_round_to_half = 21, w_half_of_double = 22, &
                        w_add = 23, w_multiply = 24, w_divide = 25             ! of kind 16
  integer :: wide_name(wide_names)
  public :: wide_name

  type(code_list) :: code                            ! of the present unit
  integer(int64) :: local_top, local_most            ! bytes of local memory in use, and the most so far
  integer :: procedure_place                         ! operation that begins the present procedure
  integer :: depth                                   ! open blocks, if they are opened here

  ! Each reserved memory is a variable: the operation behind which it begins to exist, its place and bytes
  integer, allocatable :: variable_behind(:)
  integer(int64), allocatable :: variable_offset(:), variable_bytes(:)
  integer :: variables
  logical :: stands_elsewhere = .false.              ! the procedure has its code in another object file
  integer :: vector_name = 0                         ! the procedure that tells if the processor has AVX2, 0: not to be used

contains

  recursive subroutine add(operation, type, a, n)
    integer, intent(in) :: operation, type, a
    integer(int64), intent(in) :: n
    if (type == t_f16) then
      call add_half(operation, a, n)
    else if (type > t_f64 .or. (operation == o_convert .and. a > t_f64)) then
      call add_wide(operation, type, a, n)
    else
      call add_operation(code, operation, type, a, n)
    end if
  end subroutine add

  recursive subroutine add_plain(operation, type)
    integer, intent(in) :: operation, type
    call add(operation, type, 0, 0_int64)
  end subroutine add_plain

  ! ------ Real numbers with 2 bytes. On the stack stands the same number with 4 bytes

  recursive subroutine add_half(operation, a, n)
    integer, intent(in) :: operation, a
    integer(int64), intent(in) :: n
    select case (operation)
    case (o_load)
      call add_operation(code, o_load, t_u16, 0, 0_int64)
      call add_operation(code, o_convert, t_i32, t_u16, 0_int64)
      call call_wide(w_half_number, t_f32, 1)
    case (o_store)
      call call_wide(w_half_bits, t_i32, 1)
      call add_operation(code, o_convert, t_u16, t_i32, 0_int64)
      call add_operation(code, o_store, t_u16, 0, 0_int64)
    case (o_constant)                                ! n: the bits of a number of kind 8
      call add_operation(code, o_constant, t_f64, 0, n)
      call add_operation(code, o_convert, t_f32, t_f64, 0_int64)
    case (o_convert)
      if (a == t_f16) return
      if (a == t_f32) then
        call call_wide(w_round_to_half, t_f32, 1)
      else
        if (a /= t_f64) call add(o_convert, t_f64, a, 0_int64)
        call call_wide(w_half_of_double, t_f32, 1)
      end if
    case (o_negate, o_if, o_call, o_call_address, o_return)
      call add_operation(code, operation, t_f32, a, n)
    case default
      call add_operation(code, operation, t_f32, a, n)
      if (operation < o_equal .or. operation > o_greater_equal) call call_wide(w_round_to_half, t_f32, 1)
    end select
  end subroutine add_half

  ! ------ Numbers with 16 bytes. The stack has their addresses, and each operation writes its result to a new place

  recursive subroutine add_wide(operation, type, a, n)
    integer, intent(in) :: operation, type, a
    integer(int64), intent(in) :: n
    integer(int64) :: place
    if (operation == o_load) return                  ! nobody changes the number before the operation that uses it
    if (operation == o_if) then
      call add_operation(code, o_if, t_u64, a, n)
    else if (operation == o_store) then
      call add_operation(code, o_constant, t_u64, 0, 16_int64)
      call add_operation(code, o_copy_memory, t_none, 0, 0_int64)
    else if (operation == o_constant) then
      call push_wide_constant(type, n)
    else if (operation == o_convert) then
      call convert_wide(a, type)
    else if (operation >= o_equal .and. operation <= o_greater_equal) then
      if (type < t_i128) call push_number(kind_of(type))
      if (type == t_u128) call push_number(-operation)         ! less than 0: without sign
      if (type /= t_u128) call push_number(operation)
      if (type < t_i128) call call_wide(w_compare, t_i32, 4)
      if (type >= t_i128) call call_wide(w_compare_long, t_i32, 3)
    else
      call push_new_place(place)
      if (operation == o_shift_left .or. operation == o_shift_right) then
        if (type == t_i128) call push_number(1)
        if (type == t_u128) call push_number(0)
        call push_number(operation)
        call call_wide(w_shift_long, t_none, 5)
      else if (operation == o_negate) then
        if (type < t_i128) call push_number(kind_of(type))
        if (type < t_i128) call call_wide(w_negate, t_none, 3)
        if (type >= t_i128) call call_wide(w_negate_long, t_none, 2)
      else if (operation == o_square_root) then
        call push_number(kind_of(type))
        call call_wide(w_root, t_none, 3)
      else if (type == t_x16 .and. (operation == o_add .or. operation == o_subtract)) then
        if (operation == o_add) call push_number(0)
        if (operation == o_subtract) call push_number(1)
        call call_wide(w_add, t_none, 4)
      else if (type == t_x16 .and. operation == o_multiply) then
        call call_wide(w_multiply, t_none, 3)
      else if (type == t_x16) then
        call call_wide(w_divide, t_none, 3)
      else if (type < t_i128) then
        call push_number(kind_of(type))
        call push_number(operation)
        call call_wide(w_operate, t_none, 5)
      else
        if (type == t_u128) call push_number(-operation)
        if (type /= t_u128) call push_number(operation)
        call call_wide(w_operate_long, t_none, 4)
      end if
      call add_operation(code, o_local, t_none, 0, place)
    end if
  end subroutine add_wide

  function kind_of(type) result(kind)
    integer, intent(in) :: type
    integer :: kind
    kind = 16
    if (type == t_x10) kind = 10
    if (type == t_f64) kind = 8
    if (type == t_f32) kind = 4
  end function kind_of

  subroutine push_number(n)
    integer, intent(in) :: n
    call add_operation(code, o_constant, t_i32, 0, int(n, int64))
  end subroutine push_number

  subroutine push_new_place(place)
    integer(int64), intent(out) :: place
    call reserve_local(16_int64, 8, place)
    call add_operation(code, o_local, t_none, 0, place)
  end subroutine push_new_place

  subroutine call_wide(which, type, count)
    integer, intent(in) :: which, type, count
    call add_operation(code, o_call, type, wide_name(which), int(count, int64))
  end subroutine call_wide

  recursive subroutine push_wide_constant(type, n)             ! n: an integer, or the bits of a real number of kind 8
    integer, intent(in) :: type
    integer(int64), intent(in) :: n
    type(wide_number) :: x
    integer(int64) :: first, second, place
    first = n
    second = 0
    if (n < 0) second = -1
    if (type < t_i128) then
      call unpack_short(8, n, x)
      call pack_wide(kind_of(type), x, first, second)
    end if
    call reserve_local(16_int64, 8, place)
    call set_local(place, t_i64, first)
    call set_local(place + 8, t_i64, second)
    call add_operation(code, o_local, t_none, 0, place)
  end subroutine push_wide_constant

  recursive subroutine convert_wide(from, to)
    integer, intent(in) :: from, to
    integer(int64) :: place
    if (from == t_f16) then
      call add(o_convert, to, t_f32, 0_int64)
      return
    end if
    if (to == t_i128 .and. from == t_u128 .or. to == t_u128 .and. from == t_i128) return
    if (to >= t_i128 .and. from >= t_x10) then
      call push_new_place(place)
      if (to == t_u128) call push_number(-kind_of(from))       ! without sign
      if (to /= t_u128) call push_number(kind_of(from))
      call call_wide(w_long_from_wide, t_none, 3)
    else if (to == t_u128 .and. from >= t_f32) then
      call convert_wide(from, t_x16)
      call convert_wide(t_x16, to)
      return
    else if (to >= t_i128 .and. from >= t_f32) then
      if (from == t_f32) call add_operation(code, o_convert, t_f64, from, 0_int64)
      call push_new_place(place)
      call call_wide(w_long_from_real, t_none, 2)
    else if (to >= t_i128) then
      if (from /= t_i64) call add_operation(code, o_convert, t_i64, from, 0_int64)
      call push_new_place(place)
      call call_wide(w_long_from_integer, t_none, 2)
      if (from == t_u64) call set_local(place + 8, t_i64, 0_int64)
    else if (to >= t_x10 .and. from >= t_i128) then
      call push_new_place(place)
      if (from == t_u128) call push_number(-kind_of(to))       ! without sign
      if (from /= t_u128) call push_number(kind_of(to))
      call call_wide(w_long_to_wide, t_none, 3)
    else if (to >= t_x10 .and. from >= t_x10) then
      call push_new_place(place)
      call push_number(kind_of(to))
      call push_number(kind_of(from))
      call call_wide(w_change_kind, t_none, 4)
    else if (to >= t_x10 .and. from == t_u64) then
      call convert_wide(from, t_u128)
      call convert_wide(t_u128, to)
      return
    else if (to >= t_x10) then
      if (from == t_f32) call add_operation(code, o_convert, t_f64, from, 0_int64)
      if (from < t_f32 .and. from /= t_i64) call add_operation(code, o_convert, t_i64, from, 0_int64)
      call push_new_place(place)
      call push_number(kind_of(to))
      if (from >= t_f32) call call_wide(w_from_real, t_none, 3)
      if (from < t_f32) call call_wide(w_from_integer, t_none, 3)
    else if (to >= t_f32) then
      call push_new_place(place)
      if (from == t_u128) call push_number(-kind_of(to))
      if (from /= t_u128) call push_number(kind_of(to))
      if (from < t_i128) call push_number(kind_of(from))
      if (from < t_i128) call call_wide(w_to_real, t_none, 4)
      if (from >= t_i128) call call_wide(w_long_to_real, t_none, 3)
      call load_local(place, to)
      return
    else
      if (from >= t_i128) then                       ! the lower bytes
        call add_operation(code, o_load, t_i64, 0, 0_int64)
      else
        if (from == t_x16 .and. to /= t_i64 .and. to /= t_u64) then
          call push_number(-16)                      ! at most the numbers with 32 bits
        else
          call push_number(kind_of(from))
        end if
        call call_wide(w_to_integer, t_i64, 2)
      end if
      if (to /= t_i64) call add_operation(code, o_convert, to, t_i64, 0_int64)
      return
    end if
    call add_operation(code, o_local, t_none, 0, place)
  end subroutine convert_wide

  subroutine open_procedure(name)
    integer, intent(in) :: name
    call add(o_procedure, t_none, name, 0_int64)
    procedure_place = code%count
    if (stands_elsewhere) call add_plain(o_elsewhere, t_none)
    if (vector_name > 0) call add(o_vectors, t_none, vector_name, 0_int64)
    local_top = 8                                    ! address 0 always means the whole local memory, as inner procedures get it
    local_most = 0
    depth = 0
    variables = 0
  end subroutine open_procedure

  subroutine close_procedure()
    call add_plain(o_end_procedure, t_none)
    code%op(procedure_place)%n = local_most
    call insert_variables()
  end subroutine close_procedure

  subroutine insert_variables()                      ! as operations at their places
    type(operation) :: moved
    integer :: i, k, from
    k = 0                                            ! without the ones that no statement has needed
    do i = 1, variables
      if (variable_bytes(i) < 0) cycle
      k = k + 1
      variable_behind(k) = variable_behind(i)
      variable_offset(k) = variable_offset(i)
      variable_bytes(k) = variable_bytes(i)
    end do
    variables = k
    from = code%count
    do i = 1, variables
      call add_plain(o_variable, t_none)
    end do
    k = code%count
    i = variables
    do while (i > 0)
      do while (from > variable_behind(i))
        moved = code%op(from)
        code%op(k) = moved
        from = from - 1
        k = k - 1
      end do
      code%op(k)%code = o_variable
      code%op(k)%type = t_none
      code%op(k)%a = int(variable_bytes(i))
      code%op(k)%n = variable_offset(i)
      k = k - 1
      i = i - 1
    end do
  end subroutine insert_variables

  function latest_variable() result(i)
    integer :: i
    i = variables
  end function latest_variable

  subroutine drop_variable(i)                        ! no operation uses it
    integer, intent(in) :: i
    variable_bytes(i) = -1
  end subroutine drop_variable

  subroutine note_variable(offset, bytes)
    integer(int64), intent(in) :: offset, bytes
    integer, allocatable :: more_behind(:)
    integer(int64), allocatable :: more_offset(:), more_bytes(:)
    integer :: i
    if (.not. allocated(variable_behind)) allocate (variable_behind(1000), variable_offset(1000), variable_bytes(1000))
    if (variables == size(variable_behind)) then
      allocate (more_behind(2*variables), more_offset(2*variables), more_bytes(2*variables))
      do i = 1, variables
        more_behind(i) = variable_behind(i)
        more_offset(i) = variable_offset(i)
        more_bytes(i) = variable_bytes(i)
      end do
      call move_alloc(more_behind, variable_behind)
      call move_alloc(more_offset, variable_offset)
      call move_alloc(more_bytes, variable_bytes)
    end if
    variables = variables + 1
    variable_behind(variables) = code%count
    variable_offset(variables) = offset
    variable_bytes(variables) = min(bytes, 2147483647_int64)
  end subroutine note_variable

  subroutine reserve_local(bytes, alignment, offset)
    integer(int64), intent(in) :: bytes
    integer, intent(in) :: alignment
    integer(int64), intent(out) :: offset
    offset = alignment*((local_top + alignment - 1)/alignment)
    local_top = offset + bytes
    local_most = max(local_most, local_top)
    call note_variable(offset, bytes)
  end subroutine reserve_local

  recursive subroutine load_local(offset, type)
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

  recursive subroutine set_local(place, type, n)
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

  ! For operations that are only known to be needed when those behind them are written
  subroutine make_room(at, count)                    ! behind the operation at
    integer, intent(in) :: at, count
    type(operation) :: moved
    integer :: i
    do i = 1, count
      call add_plain(o_end, t_none)
    end do
    do i = code%count, at + count + 1, -1
      moved = code%op(i - count)
      code%op(i) = moved
    end do
    do i = 1, variables
      if (variable_behind(i) > at) variable_behind(i) = variable_behind(i) + count
    end do
  end subroutine make_room

end module ir_writer
