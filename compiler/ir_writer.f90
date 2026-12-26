! Writes the operations of a procedure one behind the other. Fortran and C use it.
module ir_writer
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: code_list, add_operation, o_constant, o_end_procedure, o_load, o_local, o_procedure, t_none
  implicit none
  private
  public :: code, local_top, add, add_plain, add_number, open_procedure, close_procedure, reserve_local, load_local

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

end module ir_writer
