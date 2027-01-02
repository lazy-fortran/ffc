program extremes
  use, intrinsic :: iso_fortran_env, only: int64, real32, real64
  use, intrinsic :: ieee_arithmetic
  implicit none
  real(real64) :: a(37), b(5, 6), nan, inf, m
  real(real32) :: c(23), nan4, inf4
  real(real64) :: big(9), tiny_ones(9), zeros(4)
  logical :: mask(37)
  integer :: i, n
  nan = ieee_value(nan, ieee_quiet_nan)
  inf = ieee_value(inf, ieee_positive_inf)
  nan4 = ieee_value(nan4, ieee_quiet_nan)
  inf4 = ieee_value(inf4, ieee_positive_inf)
  do n = 0, 37                                       ! the extreme at each place, for each length
    do i = 1, 37
      a(i) = -3 - i
    end do
    if (n > 0) a(n) = -2
    call check(maxval(a) == merge(-2, -4, n > 0), 1)
    call check(minval(-a) == merge(2, 4, n > 0), 2)
    if (n > 0) call check(maxval(a(:n)) == -2 .and. minval(-a(:n)) == 2, 3)
    if (n > 0) call check(maxval(abs(a(:n))) == merge(2, n + 2, n == 1), 4)
    call check(maxval(a(:n), mask=a(:n) < -2) == merge(real(-4, real64), -huge(a), n > 1), 5)
  end do
  call check(maxval(a(:0)) == -huge(a) .and. minval(a(:0)) == huge(a), 6)
  a = nan
  call check(ieee_is_nan(maxval(a)) .and. ieee_is_nan(minval(a)), 7)
  a(19) = -7
  call check(maxval(a) == -7 .and. minval(a) == -7, 8)
  a(19) = -inf
  call check(maxval(a) == -inf .and. minval(a) == -inf, 9)
  a(19) = inf
  call check(maxval(a) == inf .and. minval(a) == inf, 10)
  a = -inf
  call check(maxval(a) == -inf, 11)
  mask = .false.
  call check(maxval(a, mask) == -huge(a) .and. minval(a, mask) == huge(a), 12)
  do i = 1, 23
    c(i) = modulo(7*i, 23)
  end do
  call check(maxval(c) == 22 .and. minval(c) == 0 .and. maxval(c(::3)) == maxval(pack(c, [(mod(i, 3) == 1, i=1, 23)])), 13)
  c(4) = nan4
  call check(maxval(c) == 22 .and. minval(c) == 0, 14)
  c = inf4
  call check(minval(c) == inf4 .and. minval(c(:0)) == huge(c), 15)
  do i = 1, 30
    b(mod(i - 1, 5) + 1, (i - 1)/5 + 1) = modulo(11*i, 31)
  end do
  b(:, 3) = nan
  b(2, 4) = -inf
  do i = 1, 6
    m = maxval(b(:, i))
    call check(same(m, extreme(b(:, i), 1)) .and. same(minval(b(:, i)), extreme(b(:, i), -1)), 16)
  end do
  call check(all([(same(x_of(maxval(b, dim=1), i), extreme(b(:, i), 1)), i=1, 6)]), 17)
  call check(all([(same(x_of(minval(b, dim=2), i), extreme(b(i, :), -1)), i=1, 5)]), 18)
  big = 3e200_real64
  tiny_ones = 4e-200_real64
  zeros = 0
  call check(near(norm2(big), 9e200_real64) .and. near(norm2(tiny_ones), 12e-200_real64), 19)
  call check(norm2(zeros) == 0 .and. norm2(zeros(:0)) == 0 .and. ieee_is_nan(norm2([1.0_real64, nan])), 20)
  call check(near(norm2([3.0_real64, 4.0_real64]), 5.0_real64), 21)
  call check(near(norm2([3.0_real64, 4e-200_real64]), 3.0_real64) .and. near(norm2([3e200_real64, 1.0_real64]), 3e200_real64), 22)
  call check(norm2([1.0_real64, inf]) == inf .and. norm2([-3.0_real32, 4.0_real32]) == 5, 23)
  m = -1
  do i = 1, 30
    if (b(mod(i - 1, 5) + 1, (i - 1)/5 + 1) > m) m = b(mod(i - 1, 5) + 1, (i - 1)/5 + 1)
  end do
  call check(m == extreme(reshape(b, [30]), 1), 24)
  n = 0
  call check(maxval(counted([1.0_real64, 5.0_real64, 2.0_real64])) == 5 .and. n == 1, 25)
  print '(a)', 'fine'

contains

  subroutine check(is_right, number)
    logical, intent(in) :: is_right
    integer, intent(in) :: number
    if (is_right) return
    print *, 'wrong:', number
    error stop 1
  end subroutine check

  pure real(real64) function x_of(list, i)
    real(real64), intent(in) :: list(:)
    integer, intent(in) :: i
    x_of = list(i)
  end function x_of

  pure logical function same(x, y)
    real(real64), intent(in) :: x, y
    same = x == y .or. (x /= x .and. y /= y)
  end function same

  pure logical function near(x, y)
    real(real64), intent(in) :: x, y
    near = abs(x - y) <= 4*spacing(y)
  end function near

  !> By the words of the standard, and NaN only if there is nothing else
  pure real(real64) function extreme(x, direction)
    real(real64), intent(in) :: x(:)
    integer, intent(in) :: direction
    integer :: k
    extreme = x(1)
    do k = 2, size(x)
      if (extreme /= extreme) then
        extreme = x(k)
      else if (x(k) == x(k) .and. direction*sign(1.0_real64, x(k) - extreme) > 0 .and. x(k) /= extreme) then
        extreme = x(k)
      end if
    end do
  end function extreme

  function counted(x) result(y)
    real(real64), intent(in) :: x(:)
    real(real64) :: y(size(x))
    n = n + 1
    y = x
  end function counted
end program extremes
