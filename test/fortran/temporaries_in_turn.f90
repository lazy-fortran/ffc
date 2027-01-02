! Memory for the values of statements: small and large ones in turn, within each other and in procedures that a statement calls
program temporaries_in_turn
  implicit none
  integer, parameter :: sizes(6) = [3, 70, 3000, 5, 200000, 1]
  integer :: i, k, n
  real(8), allocatable :: a(:), b(:)
  real(8) :: total
  total = 0
  do k = 1, 3
    do i = 1, size(sizes)
      n = sizes(i)
      allocate (a(n), b(n))
      call fill(a, n)
      call turn(a, n)
      b = a(n:1:-1) + twice(a(n:1:-1) + 1, n)
      if (abs(b(1) - (3*a(n) + 2)) > 0) error stop 1
      if (abs(b(n) - (3*a(1) + 2)) > 0) error stop 2
      total = total + sum(b)/n
      deallocate (a, b)
    end do
  end do
  if (abs(total - expected()) > 1.0e-9_8*total) error stop 3

contains

  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = i
    end do
  end subroutine fill

  subroutine turn(x, n)                              ! each round takes and releases
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, 3
      x = x(n:1:-1)
    end do
    if (nint(x(1)) /= n .or. nint(x(n)) /= 1) error stop 4
  end subroutine turn

  recursive function twice(x, n) result(y)           ! the argument is a temporary of the caller, and there are more in here
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8) :: y(n)
    y = x
    if (n > 2 .and. n < 80) y(2:n - 1) = twice(x(n - 1:2:-1), n - 2)*0 + y(2:n - 1)
    y = y(n:1:-1)
    y = y(n:1:-1)*2
  end function twice

  function expected() result(y)
    real(8) :: y
    integer :: i
    y = 0
    do i = 1, size(sizes)
      y = y + 3*(3*(sizes(i) + 1)/2.0_8 + 2)
    end do
  end function expected

end program temporaries_in_turn
