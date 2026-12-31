! Leaves out the procedures and data that the program does not need, so that a library can be large.
module used_procedures
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: operation, code_list, o_procedure, o_end_procedure, o_data, o_end_data, o_address, o_procedure_address, o_call, &
                o_mark, o_release, o_elsewhere
  use stored_library, only: mark_used_names
  implicit none
  private
  public :: leave_out_unused, is_reachable, is_needed_by_start

  logical, allocatable :: was_used(:)                ! for each name
  logical, allocatable :: is_from_start(:)           ! also without the exported procedures

contains

  ! Everything that can be reached from the procedure start stays, in its order
  subroutine leave_out_unused(code, data, names, start, exported, exports, data_name, data_count)
    type(code_list), intent(inout) :: code, data
    integer, intent(in) :: names, start              ! number of names, name of the first procedure
    integer, intent(in) :: exported(:), exports      ! others that stay
    integer, intent(in) :: data_name(:), data_count
    integer, allocatable :: in_code(:), in_data(:)   ! operation that begins the procedure or data with a name, 0: none
    integer, allocatable :: waiting(:)
    logical, allocatable :: is_used(:)
    integer :: count, i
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
    call follow(code, data, in_code, in_data, is_used, waiting, count)
    allocate (is_from_start(names))
    do i = 1, names
      is_from_start(i) = is_used(i)
    end do
    do i = 1, exports
      if (is_used(exported(i))) cycle
      is_used(exported(i)) = .true.
      count = count + 1
      waiting(count) = exported(i)
    end do
    do i = 1, data_count
      if (is_used(data_name(i))) cycle
      is_used(data_name(i)) = .true.
      count = count + 1
      waiting(count) = data_name(i)
    end do
    call follow(code, data, in_code, in_data, is_used, waiting, count)
    call shorten(code, is_used)
    call shorten(data, is_used)
    call move_alloc(is_used, was_used)
  end subroutine leave_out_unused

  subroutine follow(code, data, in_code, in_data, is_used, waiting, count)       ! what the waiting ones mention
    type(code_list), intent(in) :: code, data
    integer, intent(in) :: in_code(:), in_data(:)
    logical, intent(inout) :: is_used(:)
    integer, intent(inout) :: waiting(:), count
    integer :: name
    do while (count > 0)
      name = waiting(count)
      count = count - 1
      if (in_code(name) > 0) call add_names(code, in_code(name), is_used, waiting, count)
      if (in_data(name) > 0) call add_names(data, in_data(name), is_used, waiting, count)
      if (in_data(name) > 0) cycle
      if (in_code(name) > 0) then
        if (code%op(in_code(name) + 1)%code /= o_elsewhere) cycle          ! otherwise it stands in the library, too
      end if
      call mark_used_names(name, is_used, waiting, count)
    end do
  end subroutine follow

  function is_needed_by_start(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (name <= size(is_from_start)) answer = is_from_start(name)
  end function is_needed_by_start

  function is_reachable(name) result(answer)         ! after leave_out_unused
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (name <= size(was_used)) answer = was_used(name)
  end function is_reachable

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
      if (code /= o_call .and. code /= o_address .and. code /= o_procedure_address .and. &
          (code < o_mark .or. code > o_release)) cycle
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
