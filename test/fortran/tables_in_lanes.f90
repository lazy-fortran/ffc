! Numbers from a table in loops that take several rounds at once, each with an entry of its own, and the exact rest of a rounded sum
module tables
  implicit none
  integer, parameter :: dp = kind(1d0)
  integer :: i
  real(dp), parameter :: inverse(0:127) = [(1/(1 + i/128.0_dp), i = 0, 127)]
  real(dp), parameter :: pairs(2, 0:63) = reshape([(3*i - 7.5_dp, 1/(i + 0.3_dp), i = 0, 63)], [2, 64])
contains
  subroutine single_entries(x, y)
    real(dp), intent(in) :: x(:)
    real(dp), intent(out) :: y(:)
    integer :: k, j
    real(dp) :: r, c
    do k = 1, size(x)
      j = iand(int(x(k)), 127)
      c = inverse(j)
      r = x(k)*c - 1
      y(k) = c + r*(0.5_dp + r*(0.3_dp + r*(0.2_dp + r*(0.1_dp + r*0.05_dp))))
    end do
  end subroutine single_entries

  subroutine neighbours(x, y)                        ! two numbers from the same place
    real(dp), intent(in) :: x(:)
    real(dp), intent(out) :: y(:)
    integer :: k, j
    real(dp) :: r
    do k = 1, size(x)
      j = iand(int(x(k)), 63)
      r = x(k) - pairs(1, j)
      y(k) = pairs(2, j) + r*(0.5_dp + r*(0.3_dp + r*(0.2_dp + r*(0.1_dp + r*pairs(2, j)))))
    end do
  end subroutine neighbours

  subroutine by_index(x, a, p, y)
    real(dp), intent(in) :: x(:), a(1003)
    integer, intent(in) :: p(:)
    real(dp), intent(out) :: y(:)
    integer :: k
    do k = 1, size(x)
      y(k) = sqrt(x(k)*a(p(k)) + 1)/(x(k) + a(p(k))*a(p(k)))
    end do
  end subroutine by_index

  subroutine sums_with_rest(a, b, c, y, rest, product)         ! a is larger than b c
    real(dp), intent(in) :: a(:), b(:), c(:)
    real(dp), intent(out) :: y(:), rest(:), product(:)
    integer :: k
    real(dp) :: p
    do k = 1, size(a)
      p = b(k)*c(k)
      y(k) = a(k) + p
      rest(k) = (a(k) - y(k)) + p
      product(k) = p
    end do
  end subroutine sums_with_rest
end module tables

program tables_in_lanes
  use tables
  implicit none
  integer, parameter :: n = 1003
  real(dp) :: x(n), y(n), z(n), a(n), b(n), w(n), rest(n), product(n)
  integer :: p(n), k
  call random_number(x)
  call random_number(a)
  call random_number(b)
  do k = 1, n
    p(k) = 1 + mod(k*37, n)
  end do
  call sums_with_rest(1 + a, x, b, y, rest, product)
  do k = 1, n
    if (real(1 + a(k), 16) + product(k) /= real(y(k), 16) + rest(k)) error stop 'rest of a sum'
  end do
  x = x*200
  call single_entries(x, y)
  call by_index(x, a, p, z)
  do k = 1, n
    call single_entries(x(k:k), w(k:k))
    if (w(k) /= y(k)) error stop 'table'
    call by_index(x(k:k), a, p(k:k), w(k:k))
    if (w(k) /= z(k)) error stop 'index'
  end do
  call neighbours(x, y)
  do k = 1, n
    call neighbours(x(k:k), w(k:k))
    if (w(k) /= y(k)) error stop 'neighbours'
  end do
  if (abs(y(1)) > huge(1.0_dp)) error stop 'no number'
end program tables_in_lanes
