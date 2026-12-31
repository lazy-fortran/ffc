! Values that both ways to a join compute, counters times a constant, and bounds of allocated arrays
program joined_values
  implicit none
  integer, parameter :: n = 37
  real(8), allocatable :: a(:,:), b(:)
  integer :: i, j, lower
  real(8) :: x, y

  lower = -3
  allocate (a(lower:n + lower - 1, 0:4), b(0))
  print *, lbound(a), ubound(a), size(a), size(b), allocated(b)
  do j = 0, 4
    do i = lower, n + lower - 1
      a(i, j) = 24*i + 1000*j
    end do
  end do
  print *, sum(a), a(lower, 0), a(n + lower - 1, 4), sum(a(lower::5, 3))
  do i = 1, 4
    x = i - 2.5d0
    y = twice(x, i > 2)
    print '(2f9.5)', y, twice(-x, i == 2)
  end do
  print *, spread_index(3), spread_index(40)

contains

  function twice(x, is_first) result(y)              ! the division behind the join was already done on one way
    real(8), intent(in) :: x
    logical, intent(in) :: is_first
    real(8) :: y
    y = 1
    if (is_first) y = 3/x + sqrt(abs(x))
    y = y - 3/x*2 + sqrt(abs(x))
  end function twice

  function spread_index(m) result(total)
    integer, intent(in) :: m
    integer :: total, k, table(0:999)
    table = [(k, k = 0, 999)]
    total = 0
    do k = 0, m - 1
      total = total + table(24*k) - table(24*k + 7)*table(12*k + 1)
    end do
  end function spread_index
end program joined_values
