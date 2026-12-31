program library_in_place                             ! short procedures of the runtime library that the optimiser puts in place of the call
  use, intrinsic :: iso_fortran_env, only: int64, real64
  implicit none
  complex(real64) :: a(8), b(8), c(8)
  integer(int64) :: bits(5)
  real(real64) :: x(4)
  integer :: i, places(4)
  character(len=6) :: words(3)
  a = [(3, 4), (-3, 4), (3, -4), (0, 0), (-4, 0), (0, 8), (5, 12), (-7, -24)]
  b = [(1, 1), (0, 2), (-2, 0), (1, -1), (0, -4), (2, 2), (-1, 1), (4, 0)]
  do i = 1, size(a)
    c(i) = a(i)/b(i)
  end do
  print '(a, 16f9.4)', 'quotients', c
  do i = 1, size(a)                                  ! the squares of these numbers are too large or too small
    c(i) = scale_of(a(i), 700)/scale_of(b(i), 700) + scale_of(a(i), -700)/scale_of(b(i), -700)
  end do
  print '(a, 16f9.4)', 'far quotients', c
  do i = 1, size(a)
    c(i) = sqrt(a(i))
  end do
  print '(a, 16f9.4)', 'roots', c
  do i = 1, size(a)
    c(i) = scale_of(sqrt(scale_of(a(i), 1000)), -500) + scale_of(sqrt(scale_of(a(i), -1000)), 500)
  end do
  print '(a, 16f9.4)', 'far roots', c
  print '(a, 16f12.1)', 'powers', a(:3)**2, a(:3)**3, a(7:)**4
  print '(a, 8f9.4)', 'sizes', abs(a)
  bits = [0_int64, 1_int64, -1_int64, 1234567890123_int64, ishft(1_int64, 62)]
  print *, leadz(bits), trailz(bits), popcnt(bits), poppar(bits)
  x = [0.5_real64, 2.5_real64, -0.49999999999999994_real64, 4503599627370497.0_real64]
  print '(a, 8f20.1)', 'whole numbers', anint(x), aint(x)
  x = [0.25_real64, 1.0_real64, 5.0_real64, 40.0_real64]
  do i = 0, 4
    print *, i, nint(1e12_real64*bessel_jn(i, x), int64), nint(1e8_real64*bessel_yn(i, x(2:)), int64)
  end do
  print *, nint(1e12_real64*bessel_j0(x), int64), nint(1e12_real64*bessel_j1(-x), int64), nint(1e12_real64*bessel_y0(x), int64)
  print *, nint(1e12_real64*erfc_scaled([x, -x(:3)/2]), int64)
  words = ['ab  cd', '  abab', 'bbbbbb']
  do i = 1, 3
    places(i) = verify(words(i), 'b', i == 2)
    print *, places(i), scan(words(i), 'da', i == 1), index(words(i), 'b', i == 3), adjustl(words(i)), adjustr(words(i))
  end do
contains
  elemental function scale_of(z, n) result(scaled)
    complex(real64), intent(in) :: z
    integer, intent(in) :: n
    complex(real64) :: scaled
    scaled = cmplx(scale(real(z), n), scale(aimag(z), n), real64)
  end function scale_of
end program library_in_place
