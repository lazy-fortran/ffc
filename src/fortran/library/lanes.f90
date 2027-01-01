!> Elementary functions of 8 or 4 numbers at once, compiled for AVX2 and FMA. Loops of programs that are compiled for every x86-64
!> processor call them if the processor has both, see write_wide_functions in c_calls.f90. The functions single_... get their numbers
!> and give their result in the registers xmm0 and xmm1
module fortrt_lanes
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none

contains

  subroutine exp_r4(x)
    real(real32), intent(inout) :: x(8)
    integer :: i
    do i = 1, 8
      x(i) = exp(x(i))
    end do
  end subroutine exp_r4

  subroutine log_r4(x)
    real(real32), intent(inout) :: x(8)
    integer :: i
    do i = 1, 8
      x(i) = log(x(i))
    end do
  end subroutine log_r4

  subroutine sin_r4(x)
    real(real32), intent(inout) :: x(8)
    integer :: i
    do i = 1, 8
      x(i) = sin(x(i))
    end do
  end subroutine sin_r4

  subroutine cos_r4(x)
    real(real32), intent(inout) :: x(8)
    integer :: i
    do i = 1, 8
      x(i) = cos(x(i))
    end do
  end subroutine cos_r4

  subroutine power_r4(x, y)
    real(real32), intent(inout) :: x(8)
    real(real32), intent(in) :: y(8)
    integer :: i
    do i = 1, 8
      x(i) = x(i)**y(i)
    end do
  end subroutine power_r4

  subroutine exp_r8(x)
    real(real64), intent(inout) :: x(4)
    integer :: i
    do i = 1, 4
      x(i) = exp(x(i))
    end do
  end subroutine exp_r8

  subroutine log_r8(x)
    real(real64), intent(inout) :: x(4)
    integer :: i
    do i = 1, 4
      x(i) = log(x(i))
    end do
  end subroutine log_r8

  subroutine sin_r8(x)
    real(real64), intent(inout) :: x(4)
    integer :: i
    do i = 1, 4
      x(i) = sin(x(i))
    end do
  end subroutine sin_r8

  subroutine cos_r8(x)
    real(real64), intent(inout) :: x(4)
    integer :: i
    do i = 1, 4
      x(i) = cos(x(i))
    end do
  end subroutine cos_r8

  subroutine power_r8(x, y)
    real(real64), intent(inout) :: x(4)
    real(real64), intent(in) :: y(4)
    integer :: i
    do i = 1, 4
      x(i) = x(i)**y(i)
    end do
  end subroutine power_r8

  function single_exp_r4(x) result(z)
    real(real32), intent(in), value :: x
    real(real32) :: z
    z = exp(x)
  end function single_exp_r4

  function single_log_r4(x) result(z)
    real(real32), intent(in), value :: x
    real(real32) :: z
    z = log(x)
  end function single_log_r4

  function single_sin_r4(x) result(z)
    real(real32), intent(in), value :: x
    real(real32) :: z
    z = sin(x)
  end function single_sin_r4

  function single_cos_r4(x) result(z)
    real(real32), intent(in), value :: x
    real(real32) :: z
    z = cos(x)
  end function single_cos_r4

  function single_power_r4(x, y) result(z)
    real(real32), intent(in), value :: x, y
    real(real32) :: z
    z = x**y
  end function single_power_r4

  function single_exp_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = exp(x)
  end function single_exp_r8

  function single_log_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = log(x)
  end function single_log_r8

  function single_sin_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = sin(x)
  end function single_sin_r8

  function single_cos_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = cos(x)
  end function single_cos_r8

  function single_power_r8(x, y) result(z)
    real(real64), intent(in), value :: x, y
    real(real64) :: z
    z = x**y
  end function single_power_r8

  function single_tan_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = tan(x)
  end function single_tan_r8

  function single_asin_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = asin(x)
  end function single_asin_r8

  function single_acos_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = acos(x)
  end function single_acos_r8

  function single_atan_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = atan(x)
  end function single_atan_r8

  function single_atan2_r8(x, y) result(z)
    real(real64), intent(in), value :: x, y
    real(real64) :: z
    z = atan2(x, y)
  end function single_atan2_r8

  function single_sinh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = sinh(x)
  end function single_sinh_r8

  function single_cosh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = cosh(x)
  end function single_cosh_r8

  function single_tanh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = tanh(x)
  end function single_tanh_r8

  function single_asinh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = asinh(x)
  end function single_asinh_r8

  function single_acosh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = acosh(x)
  end function single_acosh_r8

  function single_atanh_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = atanh(x)
  end function single_atanh_r8

  function single_log10_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = log10(x)
  end function single_log10_r8

  function single_hypot_r8(x, y) result(z)
    real(real64), intent(in), value :: x, y
    real(real64) :: z
    z = hypot(x, y)
  end function single_hypot_r8

  function single_erf_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = erf(x)
  end function single_erf_r8

  function single_erfc_r8(x) result(z)
    real(real64), intent(in), value :: x
    real(real64) :: z
    z = erfc(x)
  end function single_erfc_r8

end module fortrt_lanes
