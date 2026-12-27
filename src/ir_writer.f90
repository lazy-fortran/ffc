! Writes the operations of a procedure one behind the other. Fortran and C use it.
module ir_writer
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: code_list, operation, add_operation, o_constant, o_end_procedure, o_load, o_store, o_local, o_procedure, t_none, &
                t_i64, o_end, o_branch, o_branch_if, o_block, o_loop, o_less_equal, o_subtract
  implicit none
  private
  public :: code, local_top, add, add_plain, add_number, open_procedure, close_procedure, reserve_local, load_local
  public :: depth, open_block, close_block, branch, set_local, change_local, open_counted_loop, close_counted_loop, make_room

  type(code_list) :: code                            ! of the present unit
  integer(int64) :: local_top, local_most            ! bytes of local memory in use, and the most so far
  integer :: procedure_place                         ! operation that begins the present procedure
  integer :: depth                                   ! open blocks, if they are opened here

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
    depth = 0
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
  end subroutine make_room

end module ir_writer
