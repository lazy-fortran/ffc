! Assignments whose right side has the same memory as the variable, and when results are finalized
module final_m
  implicit none
  integer :: finals = 0
  type :: owner_t
    integer, allocatable :: value
  contains
    final :: end_owner
  end type owner_t
  type :: plain_t
    integer :: value = 0
  contains
    final :: end_plain
  end type plain_t
contains
  subroutine end_owner(x)
    type(owner_t), intent(inout) :: x
    if (allocated(x%value)) finals = finals + 1
  end subroutine end_owner

  subroutine end_plain(x)
    type(plain_t), intent(inout) :: x
    finals = finals + x%value
  end subroutine end_plain

  function made(i) result(r)
    integer, intent(in) :: i
    type(plain_t) :: r
    r%value = i
  end function made

  subroutine keep_text(x, y)                         ! (b) is a value, so y cannot change with x
    character(*), intent(out) :: x
    character(*), intent(in) :: y
    x = 'zzz'
    x = y
  end subroutine keep_text
end module final_m

program overlapping_and_final
  use final_m
  implicit none
  type(owner_t) :: w(2)
  integer :: seen
  character(3) :: b = 'abc'
  character(:), allocatable :: c(:)

  allocate (w(1)%value, source=1)
  allocate (w(2)%value, source=2)
  w = w([2, 1])
  if (w(1)%value /= 2 .or. w(2)%value /= 1) error stop 1
  w = w(2:1:-1)
  if (w(1)%value /= 1 .or. w(2)%value /= 2) error stop 2

  finals = 0
  seen = -1
  if (value_of(made(5)) == 5) then
    seen = finals                                    ! the result lives until the end of the construct
  end if
  if (seen /= 0 .or. finals /= 5) error stop 3
  select case (value_of(made(7)))
  case (7)
    seen = finals
  end select
  if (seen /= 5 .or. finals /= 12) error stop 4

  call keep_text(b, (b))
  if (b /= 'abc') error stop 5

  allocate (character(5) :: c(2))
  c = 'ab'
  if (len(c) /= 2 .or. size(c) /= 2) error stop 6
  print '(a)', 'pass'
contains
  integer function value_of(x)
    type(plain_t), intent(in) :: x
    value_of = x%value
  end function value_of
end program overlapping_and_final
