!> The optimiser divides a block behind a sine into ways, and the cases at its end go along
program cases_behind_functions
  implicit none
  integer :: s
  real(8), volatile :: x(3)
  x = [1d0, 2d0, 3d0]
  do s = 0, 5
    print '(i2, 2f10.5)', s, chosen(s, x(2)), added(s, x)
  end do
contains
  function chosen(s, x) result(r)
    integer, intent(in) :: s
    real(8), intent(in) :: x
    real(8) :: r, a
    a = sin(x)
    select case (s)
    case (1)
      r = a + 1
    case (2)
      r = a*10
    case (3)
      r = a - x
    case (4)
      r = a/x
    case default
      r = a
    end select
  end function chosen

  function added(s, x) result(r)
    integer, intent(in) :: s
    real(8), intent(in) :: x(:)
    real(8) :: r
    integer :: i
    r = 0
    do i = 1, size(x)
      r = r + cos(x(i))*chosen(s + i - 1, x(i))
    end do
  end function added
end program cases_behind_functions
