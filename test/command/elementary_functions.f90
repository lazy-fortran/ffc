! The elementary functions in loops that take several numbers at once, against those with 113 bits. Every third number is one for which
! the short formulas do not hold, such as infinity, a number below tiny, or an angle of 1e22
module functions_of_many
  implicit none
  integer, parameter :: dp = kind(1d0), qp = 16, many = 1221, functions = 19
contains
  subroutine in_lanes(x, z, y)
    real(dp), intent(in) :: x(many), z(many)
    real(dp), intent(out) :: y(many, functions)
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
    do i = 1, many
      y(i, 5) = tan(x(i))
    end do
    do i = 1, many
      y(i, 6) = asin(x(i))
    end do
    do i = 1, many
      y(i, 7) = acos(x(i))
    end do
    do i = 1, many
      y(i, 8) = atan(x(i))
    end do
    do i = 1, many
      y(i, 9) = sinh(x(i))
    end do
    do i = 1, many
      y(i, 10) = cosh(x(i))
    end do
    do i = 1, many
      y(i, 11) = tanh(x(i))
    end do
    do i = 1, many
      y(i, 12) = asinh(x(i))
    end do
    do i = 1, many
      y(i, 13) = acosh(x(i))
    end do
    do i = 1, many
      y(i, 14) = atanh(x(i))
    end do
    do i = 1, many
      y(i, 15) = log10(x(i))
    end do
    do i = 1, many
      y(i, 16) = erf(x(i))
    end do
    do i = 1, many
      y(i, 17) = atan2(x(i), z(i))
    end do
    do i = 1, many
      y(i, 18) = hypot(x(i), z(i))
    end do
    do i = 1, many
      y(i, 19) = x(i)**z(i)
    end do
  end subroutine in_lanes

  function with_more_bits(x, z) result(y)
    real(dp), intent(in) :: x, z
    real(dp) :: y(functions)
    real(qp) :: a, b
    a = x
    b = z
    y = real([exp(a), log(a), sin(a), cos(a), tan(a), asin(a), acos(a), atan(a), sinh(a), cosh(a), tanh(a), asinh(a), acosh(a), &
              atanh(a), log10(a), erf(a), atan2(a, b), hypot(a, b), a**b], dp)
  end function with_more_bits
end module functions_of_many

program elementary_functions
  use, intrinsic :: ieee_arithmetic
  use functions_of_many
  implicit none
  character(len=*), parameter :: names(functions) = [character(len=5) :: &
    'exp', 'log', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh', 'log10', &
    'erf', 'atan2', 'hypot', '**']
  real(dp) :: x(many), z(many), y(many, functions), special(33), expected(functions)
  integer :: i, k, wrong
  special(:16) = [0.0_dp, tiny(1.0_dp), 1.0e-310_dp, 1.0e-160_dp, 1.0e-20_dp, 0.5_dp, 1.0_dp, nearest(1.0_dp, 1.0_dp), 2.0_dp, &
                  22.0_dp, 709.0_dp, 710.0_dp, 740.0_dp, 1.0e22_dp, huge(1.0_dp), ieee_value(1.0_dp, ieee_positive_inf)]
  special(17:32) = -special(:16)
  special(33) = ieee_value(1.0_dp, ieee_quiet_nan)
  do i = 1, many
    x(i) = -2 + 0.0037_dp*i
    if (mod(i, 3) == 0) x(i) = special(mod(i/3, 33) + 1)
    z(i) = 3 - 0.0071_dp*i
    if (mod(i, 2) == 0) z(i) = special(mod(i/37, 33) + 1)
  end do
  call in_lanes(x, z, y)
  wrong = 0
  do i = 1, many
    expected = with_more_bits(x(i), z(i))
    do k = 1, functions
      if (ieee_is_nan(y(i, k)) .and. ieee_is_nan(expected(k))) cycle
      if (ieee_is_negative(y(i, k)) .eqv. ieee_is_negative(expected(k))) then
        if (y(i, k) == expected(k) .or. abs(y(i, k) - expected(k)) <= 2*spacing(expected(k))) cycle
      end if
      wrong = wrong + 1
      if (wrong < 9) print *, names(k), x(i), z(i), y(i, k), expected(k)
    end do
  end do
  if (wrong == 0) print '(a)', 'elementary functions are right'
end program elementary_functions
