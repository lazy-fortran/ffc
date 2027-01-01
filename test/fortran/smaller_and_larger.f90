! Smaller and larger real numbers without a jump: every order of the operands, equal numbers, both zeros and what is no number
module choices
  use, intrinsic :: ieee_arithmetic
  implicit none
  integer, parameter :: dp = kind(1d0), sp = kind(1.0)
contains
  subroutine all_ways(a, b, r)
    real(dp), intent(in) :: a, b
    real(dp), intent(out) :: r(10)
    r(1) = b; if (a < b) r(1) = a
    r(2) = a; if (a < b) r(2) = b
    r(3) = b; if (a > b) r(3) = a
    r(4) = a; if (a > b) r(4) = b
    r(5) = b; if (a <= b) r(5) = a
    r(6) = a; if (a >= b) r(6) = b
    r(7) = b; if (a == b) r(7) = a
    r(8) = 1; if (a < b) r(8) = 2
    r(9) = min(a, b)
    r(10) = max(a, b)
  end subroutine all_ways
  subroutine short_ways(a, b, r)
    real(sp), intent(in) :: a, b
    real(sp), intent(out) :: r(4)
    r(1) = b; if (a < b) r(1) = a
    r(2) = a; if (a < b) r(2) = b
    r(3) = b; if (a > b) r(3) = a
    r(4) = a; if (a > b) r(4) = b
  end subroutine short_ways
  pure real(dp) function limited(a, b)
    real(dp), intent(in) :: a, b
    limited = 0
    if (a*b > 0) limited = sign(min(abs(a), abs(b)), a)
  end function limited
end module choices
program smaller_and_larger
  use choices
  implicit none
  real(dp) :: x(7), r(10), w(10)
  real(sp) :: s(4), q(4)
  integer :: i, j, k
  x = [1d0, -2d0, 0d0, -0d0, 3.5d0, ieee_value(1d0, ieee_quiet_nan), ieee_value(1d0, ieee_positive_inf)]
  do i = 1, 7
    do j = 1, 7
      call all_ways(x(i), x(j), r)
      w(1:8) = [x(j), x(i), x(j), x(i), x(j), x(i), x(j), 1d0]
      select case (merge(1, 0, x(i) < x(j)) + merge(2, 0, x(i) > x(j)) + merge(4, 0, x(i) == x(j)))
      case (1)
        w([1, 5]) = x(i); w(2) = x(j); w(8) = 2
      case (2)
        w(3) = x(i); w([4, 6]) = x(j)
      case (4)
        w([5, 7]) = x(i); w(6) = x(j)
      end select
      do k = 1, 8
        if (transfer(r(k), 1_8) /= transfer(w(k), 1_8)) then
          print *, 'wrong', k, x(i), x(j), r(k), w(k)
          error stop 1
        end if
      end do
      if (i /= 6 .and. j /= 6) then
        if (r(9) > x(i) .or. r(9) > x(j) .or. r(10) < x(i) .or. r(10) < x(j)) error stop 'min, max'
      end if
      call short_ways(real(x(i), sp), real(x(j), sp), s)
      q = real(w(1:4), sp)
      do k = 1, 4
        if (transfer(s(k), 1) /= transfer(q(k), 1)) error stop 'short'
      end do
    end do
  end do
  if (limited(2d0, 1d0) /= 1 .or. limited(-2d0, -3d0) /= -2 .or. limited(-1d0, 1d0) /= 0) error stop 'limited'
  print '(a)', 'fine'
end program smaller_and_larger
