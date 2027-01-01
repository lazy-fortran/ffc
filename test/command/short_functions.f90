! The elementary functions for real32 in loops that take several numbers at once, against those for real64. Every third number is one
! for which the short formulas do not hold, such as infinity, a number below tiny, or an angle of 1e9
module short_functions_of_many
  use, intrinsic :: iso_fortran_env, only: int32, real32, real64
  implicit none
  integer, parameter :: many = 1221, functions = 20
contains
  subroutine in_lanes(x, z, y)
    real(real32), intent(in) :: x(many), z(many)
    real(real32), intent(out) :: y(many, functions)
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
      y(i, 5) = x(i)**z(i)
    end do
    do i = 1, many
      y(i, 6) = tan(x(i))
    end do
    do i = 1, many
      y(i, 7) = atan(x(i))
    end do
    do i = 1, many
      y(i, 8) = asin(x(i))
    end do
    do i = 1, many
      y(i, 9) = acos(x(i))
    end do
    do i = 1, many
      y(i, 10) = sinh(x(i))
    end do
    do i = 1, many
      y(i, 11) = cosh(x(i))
    end do
    do i = 1, many
      y(i, 12) = tanh(x(i))
    end do
    do i = 1, many
      y(i, 13) = log10(x(i))
    end do
    do i = 1, many
      y(i, 14) = asinh(x(i))
    end do
    do i = 1, many
      y(i, 15) = acosh(x(i))
    end do
    do i = 1, many
      y(i, 16) = atanh(x(i))
    end do
    do i = 1, many
      y(i, 17) = erf(x(i))
    end do
    do i = 1, many
      y(i, 18) = erfc(x(i))
    end do
    do i = 1, many
      y(i, 19) = atan2(x(i), z(i))
    end do
    do i = 1, many
      y(i, 20) = hypot(x(i), z(i))
    end do
  end subroutine in_lanes

  subroutine with_more_digits(x, z, y)
    real(real32), intent(in) :: x(many), z(many)
    real(real64), intent(out) :: y(many, functions)
    integer :: i
    do i = 1, many
      y(i, 1) = exp(real(x(i), real64))
      y(i, 2) = log(real(x(i), real64))
      y(i, 3) = sin(real(x(i), real64))
      y(i, 4) = cos(real(x(i), real64))
      y(i, 5) = real(x(i), real64)**real(z(i), real64)
      y(i, 6) = tan(real(x(i), real64))
      y(i, 7) = atan(real(x(i), real64))
      y(i, 8) = asin(real(x(i), real64))
      y(i, 9) = acos(real(x(i), real64))
      y(i, 10) = sinh(real(x(i), real64))
      y(i, 11) = cosh(real(x(i), real64))
      y(i, 12) = tanh(real(x(i), real64))
      y(i, 13) = log10(real(x(i), real64))
      y(i, 14) = asinh(real(x(i), real64))
      y(i, 15) = acosh(real(x(i), real64))
      y(i, 16) = atanh(real(x(i), real64))
      y(i, 17) = erf(real(x(i), real64))
      y(i, 18) = erfc(real(x(i), real64))
      y(i, 19) = atan2(real(x(i), real64), real(z(i), real64))
      y(i, 20) = hypot(real(x(i), real64), real(z(i), real64))
    end do
  end subroutine with_more_digits
end module short_functions_of_many

program short_functions
  use, intrinsic :: ieee_arithmetic
  use short_functions_of_many
  implicit none
  real(real32), parameter :: scales(5) = [1.0e-3_real32, 0.9_real32, 4.0_real32, 30.0_real32, 1.0e5_real32]
  real(real32) :: x(many), z(many), y(many, functions), single, rare(10)
  real(real64) :: exact(many, functions), unit
  integer :: i, k, n, wrong
  logical :: is_right
  rare = [0.0_real32, -0.0_real32, 1.0e-40_real32, huge(1.0_real32), -huge(1.0_real32), 1.0e9_real32, -88.5_real32, &
          ieee_value(1.0_real32, ieee_positive_inf), ieee_value(1.0_real32, ieee_negative_inf), &
          ieee_value(1.0_real32, ieee_quiet_nan)]
  wrong = 0
  do k = 1, size(scales)
    do i = 1, many
      x(i) = scales(k)*sin(1.7_real32*i)
      z(i) = 5*cos(0.9_real32*i)
      if (mod(i, 5) < 3) x(i) = abs(x(i))
      if (mod(i, 3) == 0) x(i) = rare(1 + mod(i/3, 10))
      if (mod(i, 21) == 0) z(i) = rare(1 + mod(i/21, 10))
    end do
    call in_lanes(x, z, y)
    call with_more_digits(x, z, exact)
    do n = 1, functions
      do i = 1, many
        single = real(exact(i, n), real32)
        unit = spacing(single)
        if (abs(single) < tiny(single)) unit = 2.0_real64**(-149)
        is_right = abs(y(i, n) - exact(i, n)) < unit
        if (abs(single) > huge(single)) is_right = y(i, n) >= huge(single) .eqv. single > 0
        if (ieee_is_nan(single)) is_right = ieee_is_nan(y(i, n))
        if (abs(single) <= 0) is_right = transfer(y(i, n), 0_int32) == transfer(single, 0_int32)
        if (is_right) cycle
        wrong = wrong + 1
        if (wrong < 9) print *, n, x(i), z(i), y(i, n), exact(i, n)
      end do
    end do
  end do
  if (wrong == 0) print '(a)', 'short functions are right'
end program short_functions
