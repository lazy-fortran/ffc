! exp, log, sin and cos in loops that can take several numbers at once and in one that cannot: every bit is the same. Among the
! numbers are some for which the short series do not hold: infinity, zero, large angles, and numbers below tiny
module both_ways
  implicit none
  integer, parameter :: dp = kind(1d0), many = 1003
contains
  subroutine in_lanes(x, y)
    real(dp), intent(in) :: x(many)
    real(dp), intent(out) :: y(many, 4)
    integer :: i
    do i = 1, many
      y(i, 1) = exp(x(i))
    end do
    do i = 1, many
      y(i, 2) = log(x(i))
    end do
    do i = 1, many
      y(i, 3) = sin(x(i))
    end do
    do i = 1, many
      y(i, 4) = cos(x(i))
    end do
  end subroutine in_lanes

  subroutine alone(x, y, never)
    real(dp), intent(in) :: x(many)
    real(dp), intent(out) :: y(many, 4)
    integer, intent(in) :: never
    integer :: i
    do i = 1, many
      y(i, 1) = exp(x(i))
      if (i == never) print *, i
      y(i, 2) = log(x(i))
      if (i == never + 1) print *, i
      y(i, 3) = sin(x(i))
      if (i == never + 2) print *, i
      y(i, 4) = cos(x(i))
    end do
  end subroutine alone
end module both_ways

program same_in_lanes
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic
  use both_ways
  implicit none
  real(dp) :: x(many), y(many, 4), z(many, 4)
  integer :: i, k, wrong
  wrong = 0
  do k = -2, 4
    do i = 1, many
      x(i) = (0.37_dp*i - 13)*10.0_dp**k
    end do
    if (k == 0) x(100:104) = [0.0_dp, -0.0_dp, 1.0e-310_dp, -1.0_dp, ieee_value(1.0_dp, ieee_quiet_nan)]
    if (k == 1) x(7) = ieee_value(1.0_dp, ieee_positive_inf)
    if (k == 2) x(77) = huge(1.0_dp)
    if (k == 3) x(5:6) = [1.0e22_dp, -1.0e300_dp]
    call in_lanes(x, y)
    call alone(x, z, 5000)
    do i = 1, many
      if (all(transfer(y(i, :), [0_int64]) == transfer(z(i, :), [0_int64]))) cycle
      if (all(y(i, :) == z(i, :) .or. ieee_is_nan(y(i, :)) .and. ieee_is_nan(z(i, :)))) cycle
      wrong = wrong + 1
      if (wrong < 5) print *, x(i), y(i, :), z(i, :)
    end do
    if (k == 0) then
      if (any(abs(y(100, [1, 4]) - 1) > 0) .or. y(100, 2) > -huge(1.0_dp) .or. y(102, 2) > -713) wrong = wrong + 1
      if (.not. ieee_is_negative(y(101, 3)) .or. .not. ieee_is_nan(y(103, 2)) .or. .not. ieee_is_nan(y(104, 1))) wrong = wrong + 1
    end if
    if (k == 1) then
      if (y(7, 1) <= huge(1.0_dp) .or. y(7, 2) <= huge(1.0_dp) .or. .not. ieee_is_nan(y(7, 3))) wrong = wrong + 1
    end if
  end do
  if (maxval(abs(y(:, 3)**2 + y(:, 4)**2 - 1)) > 1.0e-15_dp) wrong = wrong + 1
  if (wrong == 0) print '(a)', 'alone and in lanes the same'
end program same_in_lanes
