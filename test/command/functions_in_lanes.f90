! exp, log, sin, cos and powers for lines of numbers against the same functions of single numbers, which a loop cannot take together.
! libmvec allows 4 units in the last place. With other numbers alive across the calls, special values, and each length up to 19
module lines_of_functions
  implicit none
  integer, parameter :: dp = kind(1d0)
  integer :: wrong = 0
contains
  subroutine all_functions(x, y, r)
    real(dp), intent(in) :: x(:), y(:)
    real(dp), intent(out) :: r(:, :)
    integer :: i
    do i = 1, size(x)
      r(i, 1) = exp(x(i))
      r(i, 2) = log(y(i))
      r(i, 3) = sin(x(i))*y(i) + x(i)
      r(i, 4) = cos(x(i) + 1)
      r(i, 5) = y(i)**x(i)
      r(i, 6) = 2.5_dp**x(i)
      r(i, 7) = exp(-x(i)*x(i)) + sin(real(i, dp))
    end do
  end subroutine all_functions

  subroutine short_functions(x, y, r)
    real, intent(in) :: x(:), y(:)
    real, intent(out) :: r(:, :)
    integer :: i
    do i = 1, size(x)
      r(i, 1) = exp(x(i))
      r(i, 2) = log(y(i))
      r(i, 3) = sin(x(i))
      r(i, 4) = cos(x(i))
      r(i, 5) = y(i)**x(i)
    end do
  end subroutine short_functions

  subroutine compare(a, b, unit)
    real(dp), intent(in) :: a, b, unit
    if (.not. abs(a - b) <= 8*unit*max(abs(b), 1.0_dp)) then
      wrong = wrong + 1
      if (wrong < 10) print *, a, b
    end if
  end subroutine compare

  recursive subroutine compare_one(i, x, y, r)
    integer, intent(in) :: i
    real(dp), intent(in) :: x, y, r(:)
    call compare(r(1), exp(x), epsilon(x))
    call compare(r(2), log(y), epsilon(x))
    call compare(r(3), sin(x)*y + x, y*epsilon(x))
    call compare(r(4), cos(x + 1), epsilon(x))
    call compare(r(5), y**x, epsilon(x))
    call compare(r(6), 2.5_dp**x, epsilon(x))
    call compare(r(7), exp(-x*x) + sin(real(i, dp)), epsilon(x))
  end subroutine compare_one

  recursive subroutine compare_short(x, y, r)
    real, intent(in) :: x, y, r(:)
    call compare(real(r(1), dp), real(exp(x), dp), real(epsilon(x), dp))
    call compare(real(r(2), dp), real(log(y), dp), real(epsilon(x), dp))
    call compare(real(r(3), dp), real(sin(x), dp), real(epsilon(x), dp))
    call compare(real(r(4), dp), real(cos(x), dp), real(epsilon(x), dp))
    call compare(real(r(5), dp), real(y**x, dp), real(epsilon(x), dp))
  end subroutine compare_short
end module lines_of_functions

program functions_in_lanes
  use, intrinsic :: ieee_arithmetic
  use lines_of_functions
  implicit none
  integer, parameter :: most = 19
  real(dp) :: x(most), y(most), r(most, 7)
  real :: s(most), t(most), u(most, 5)
  integer :: i, n
  do i = 1, most
    x(i) = 0.73_dp*i - 6
    y(i) = 0.31_dp*i + 0.01_dp
  end do
  s = real(x)
  t = real(y)
  do n = 0, most
    r = 7
    u = 7
    call all_functions(x(:n), y(:n), r(:n, :))
    call short_functions(s(:n), t(:n), u(:n, :))
    do i = 1, n
      call compare_one(i, x(i), y(i), r(i, :))
      call compare_short(s(i), t(i), u(i, :))
    end do
    if (any(r(n + 1:, :) /= 7) .or. any(u(n + 1:, :) /= 7)) wrong = wrong + 1
  end do
  x(1:4) = [ieee_value(1.0_dp, ieee_positive_inf), 0.0_dp, 800.0_dp, -800.0_dp]
  y(1:4) = [0.0_dp, ieee_value(1.0_dp, ieee_positive_inf), 1.0_dp, 1.0e300_dp]
  call all_functions(x(1:8), y(1:8), r(1:8, :))
  if (r(1, 1) <= huge(x) .or. abs(r(2, 1) - 1) > 0 .or. r(3, 1) <= huge(x) .or. abs(r(4, 1)) > 0) wrong = wrong + 1
  if (r(1, 2) >= -huge(x) .or. r(2, 2) <= huge(x) .or. abs(r(3, 2)) > 0 .or. .not. ieee_is_nan(r(1, 3))) wrong = wrong + 1
  if (wrong == 0) print '(a)', 'functions in lanes are right'
end program functions_in_lanes
