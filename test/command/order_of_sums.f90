! 1e16 + 1 is 1e16, so the ones between 1e16 and -1e16 are lost. From the first element to the last, 15 remain. Four sums at once
! keep all of them, which makes 24
program order_of_sums
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), allocatable :: x(:), y(:, :)
  real(dp) :: added, subtracted
  integer :: i, n
  n = 32 + command_argument_count()
  allocate (x(n), y(n, 1))
  x = 1
  x(1::8) = 1e16_dp
  x(5::8) = -1e16_dp
  y(:, 1) = x
  added = 0
  subtracted = 0
  do i = 1, n
    added = added + x(i)
  end do
  do i = 1, n
    subtracted = subtracted - x(i)
  end do
  print '(6(1x, i0))', nint(sum(x)), nint(dot_product(x, 0*x + 1)), nint(sum(y)), nint(matmul(0*x + 1, y)), nint(added), &
    -nint(subtracted)
end program order_of_sums
