!$fo language(gnu)
! Bessel functions of arrays and orders, and conversions of the dialect gnu
subroutine orders()
  real :: x(3)
  print '(3f9.5)', bessel_jn([0, 1, 2], 2.0)
  print '(3f9.5)', bessel_jn(1, [1.0, 2.0, 3.0])
  print '(3f9.5)', bessel_jn(0, 2, 2.0)
  x = bessel_yn([0, 1, 2], [1., 2., 3.])
  print '(3f9.5)', x
end subroutine orders

subroutine ranges()
  real :: rec(0:3)
  rec = bessel_yn(0, 3, 0.5)
  print *, rec
  rec = [(bessel_yn(i, 0.5), i=0, 3)]
  print *, rec
end subroutine ranges

subroutine ranges_at_zero()
  integer, parameter :: m = 3
  real rec(0:5), lib(0:5), x
  integer i
  x = 0.0
  rec = 7; lib = 7
  rec(0:m) = bessel_jn(0, m, x)
  print *, rec
  lib(0:m) = [(bessel_jn(i, x), i=0, m)]
  print *, lib
end subroutine ranges_at_zero

subroutine names()
  double precision d
  complex(8) z
  integer(2) i2
  d = 1.5d0
  z = (1d0, 2d0)
  print *, dacosh(d), derf(d), dbesjn(2, d), besj0(1.0), dgamma(d), zabs(z), cdexp(z)
  print *, int8(3.7), kind(int8(3.7)), int2(z), kind(int2(d))
end subroutine names

subroutine complex_values()
  print *, t(1, 2.)
  print *, kind(mod(7_1, 300_8)), mod(7_1, 300_8), modulo(-7_2, 40000_4), dim(100_1, -100_8)
contains
  complex function t(i, y)
    real, optional :: y
    t = cmplx(i, y)
  end function
end subroutine complex_values

program test
  call orders()
  call ranges()
  call ranges_at_zero()
  call names()
  call complex_values()
end program test
