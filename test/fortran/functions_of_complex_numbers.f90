! The elementary functions of complex numbers in all four quadrants, for both kinds. Each is compared with its definition by
! functions of real numbers, the inverse ones by the way back and by the branch they have to lie on
program functions_of_complex_numbers
  implicit none
  integer, parameter :: sp = kind(1.0), dp = kind(1d0)
  real(dp), parameter :: half = acos(0.0_dp)
  complex(dp), parameter :: i = (0, 1)
  complex(dp) :: z, w
  complex(sp) :: s
  real(dp) :: x, y
  integer :: j, k, wrong
  wrong = 0
  do j = -5, 5, 2
    do k = -5, 5, 2
      x = 0.23_dp*j
      y = 0.31_dp*k
      z = cmplx(x, y, dp)
      call near(1, exp(z), exp(x)*cmplx(cos(y), sin(y), dp))
      call near(2, log(z), cmplx(log(hypot(x, y)), atan2(y, x), dp))
      call near(3, sqrt(z)**2, z)
      if (real(sqrt(z)) < 0) wrong = wrong + 1
      call near(4, sin(z), cmplx(sin(x)*cosh(y), cos(x)*sinh(y), dp))
      call near(5, cos(z), cmplx(cos(x)*cosh(y), -sin(x)*sinh(y), dp))
      call near(6, tan(z)*cos(z), sin(z))
      call near(7, sinh(z), cmplx(sinh(x)*cos(y), cosh(x)*sin(y), dp))
      call near(8, cosh(z), cmplx(cosh(x)*cos(y), sinh(x)*sin(y), dp))
      call near(9, tanh(z)*cosh(z), sinh(z))
      call near(10, sin(asin(z)), z)
      call near(11, cos(acos(z)), z)
      call near(12, tan(atan(z)), z)
      call near(13, sinh(asinh(z)), z)
      call near(14, cosh(acosh(z)), z)
      call near(15, tanh(atanh(z)), z)
      if (abs(real(asin(z))) > half .or. real(acos(z)) < 0 .or. abs(real(atan(z))) > half) wrong = wrong + 1
      if (abs(aimag(asinh(z))) > half .or. real(acosh(z)) < 0 .or. abs(aimag(atanh(z))) > half) wrong = wrong + 1
      w = cmplx(y, -x, dp)
      call near(16, z**w, exp(w*log(z)))
      s = cmplx(z, kind=sp)
      if (abs(exp(s) - exp(z)) > 1e-5 .or. abs(log(s) - log(z)) > 1e-5 .or. abs(sqrt(s) - sqrt(z)) > 1e-5) wrong = wrong + 1
      if (abs(sin(s) - sin(z)) > 1e-5 .or. abs(cos(s) - cos(z)) > 1e-5 .or. abs(s**s - z**z) > 1e-4) wrong = wrong + 1
      if (abs(exp(i*x) - cmplx(cos(x), sin(x), dp)) > 1e-14_dp) wrong = wrong + 1
    end do
  end do
  print '(a, i0, a)', 'functions of complex numbers: ', wrong, ' wrong'
contains
  subroutine near(number, a, b)
    integer, intent(in) :: number
    complex(dp), intent(in) :: a, b
    if (abs(a - b) <= 1e-13_dp*(1 + abs(b))) return
    wrong = wrong + 1
    print '(a, i0)', 'function ', number
  end subroutine near
end program functions_of_complex_numbers
