! Constants that functions and operators calculate during translation, as bits. gfortran takes them from MPFR and MPC
program exact_constants
  use, intrinsic :: iso_fortran_env, only: r4 => real32, r8 => real64, r16 => real128
  implicit none
  integer, parameter :: n = 6
  real(r8), parameter :: x(n) = [0.1_r8, 0.5_r8, -0.75_r8, 0.999999_r8, 1e-9_r8, -0.0_r8]
  real(r8), parameter :: y(n) = [1.5_r8, 2.0_r8, 10.25_r8, 100.0_r8, 1e-9_r8, 170.5_r8]
  real(r8), parameter :: first(n, 12) = reshape([sin(x), cos(x), tan(x), asin(x), acos(x), atan(x), sinh(x), tanh(x), exp(x), &
                                                 erf(x), asinh(x), atanh(x)], [n, 12])
  real(r8), parameter :: second(n, 6) = reshape([log(y), log10(y), sqrt(y), gamma(y), log_gamma(y), y**(1.0_r8/3)], [n, 6])
  real(r4), parameter :: short(5) = [sin(0.1_r4), exp(1.0_r4), 0.1_r4 + 0.2_r4, 1.0_r4/3, log(10.0_r4)]
  real(r16), parameter :: long(5) = [sin(0.1_r16), exp(1.0_r16), 0.1_r16 + 0.2_r16, 1.0_r16/3, acos(-1.0_r16)]
  complex(r8), parameter :: p = (0.5_r8, -0.0_r8), q = (1.5_r8, -2.5_r8), i = (0.0_r8, 0.5_r8)
  complex(r8), parameter :: w(17) = [sqrt(q), exp(q), log(q), sin(q), cos(q), tan(q), asin(q), acos(q), asinh(q), &
                                     acosh(q), atanh(q), acos(p), asin(p), asinh(i), atan(i), q*q/(1.0_r8, 2.0_r8), q**3]
  ! The type of a constructor converts its values first
  real, parameter :: cut(3) = 4.5*[integer :: 2, 2.5, (3.5, 4.0)]
  integer, parameter :: whole(3) = [complex :: 2, 2.5, (1.5, 2.5)]
  real(r8), parameter :: total = sum(x*y), largest = maxval(abs(x))
  complex(r8), parameter :: z(3) = [(1.0_r8, 2.0_r8), (0.5_r8, 1.0_r8), (-3.0_r8, 0.25_r8)]
  complex(r8), parameter :: arrays(3, 6) = reshape([sqrt(z), asin(z), acos(z), asinh(z), exp(z), z**2.5_r8], [3, 6])
  real(r4), parameter :: converted(n) = real(exp(y/30), r4)
  print '(6z17)', first
  print '(6z17)', second
  print '(5z9)', short
  print '(5z33)', long
  print '(2z17)', w
  print '(2z17)', arrays
  print '(6z9)', converted
  print *, cut, whole
  print '(2z17)', total, largest
end program exact_constants
