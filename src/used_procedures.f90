! Leaves out the procedures and data that the program does not need, so that a library can be large.
module used_procedures
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: operation, code_list, o_procedure, o_end_procedure, o_data, o_end_data, o_address, o_procedure_address, o_call
  use stored_library, only: mark_used_names, add_stored_data
  implicit none
  private
  public :: leave_out_unused

contains

  ! Everything that can be reached from the procedure start stays, in its order, and is added from the stored library
  subroutine leave_out_unused(code, data, names, start)
    type(code_list), intent(inout) :: code, data
    integer, intent(in) :: names, start              ! number of names, name of the first procedure
    integer, allocatable :: in_code(:), in_data(:)   ! operation that begins the procedure or data with a name, 0: none
    integer, allocatable :: waiting(:)
    logical, allocatable :: is_used(:)
    integer :: count, name, i
    allocate (in_code(names), in_data(names), waiting(names), is_used(names))
    do i = 1, names
      in_code(i) = 0
      in_data(i) = 0
      is_used(i) = .false.
    end do
    call list_units(code, o_procedure, in_code)
    call list_units(data, o_data, in_data)
    count = 1
    waiting(1) = start
    is_used(start) = .true.
    do while (count > 0)
      name = waiting(count)
      count = count - 1
      if (in_code(name) > 0) call add_names(code, in_code(name), is_used, waiting, count)
      if (in_data(name) > 0) call add_names(data, in_data(name), is_used, waiting, count)
      if (in_code(name) == 0 .and. in_data(name) == 0) call mark_used_names(name, is_used, waiting, count)
    end do
    call shorten(code, is_used)
    call shorten(data, is_used)
    call add_stored_data(data)
  end subroutine leave_out_unused

  subroutine list_units(list, kind, place)
    type(code_list), intent(in) :: list
    integer, intent(in) :: kind
    integer, intent(inout) :: place(:)
    integer :: i
    do i = 1, list%count
      if (list%op(i)%code == kind) place(list%op(i)%a) = i
    end do
  end subroutine list_units

  subroutine add_names(list, first, is_used, waiting, count)     ! that one unit mentions
    type(code_list), intent(in) :: list
    integer, intent(in) :: first
    logical, intent(inout) :: is_used(:)
    integer, intent(inout) :: waiting(:), count
    integer :: i, code
    do i = first + 1, list%count
      code = list%op(i)%code
      if (code == o_end_procedure .or. code == o_end_data) exit
      if (code /= o_call .and. code /= o_address .and. code /= o_procedure_address) cycle
      if (is_used(list%op(i)%a)) cycle
      is_used(list%op(i)%a) = .true.
      count = count + 1
      waiting(count) = list%op(i)%a
    end do
  end subroutine add_names

  subroutine shorten(list, is_used)
    type(code_list), intent(inout) :: list
    logical, intent(in) :: is_used(:)
    type(operation) :: kept
    integer :: i, count
    logical :: stays
    count = 0
    stays = .true.
    do i = 1, list%count
      if (list%op(i)%code == o_procedure .or. list%op(i)%code == o_data) stays = is_used(list%op(i)%a)
      if (.not. stays) cycle
      count = count + 1
      kept = list%op(i)
      list%op(count) = kept
    end do
    list%count = count
  end subroutine shorten

end module used_procedures
