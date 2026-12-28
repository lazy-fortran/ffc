program intrinsic_functions
  use iso_c_binding
  implicit none
  real :: x, a(3) = [0.1, 0.5, 0.9], h(200)
  double precision :: d
  complex :: c
  complex(8) :: z
  integer :: i, n, v(8)
  integer(8) :: big
  character(20) :: t
  integer(1) :: b
  integer, target :: k
  type(c_ptr) :: ptr
  x = 0.3; d = 0.3d0
  print '(12es13.5)', tan(x), tan(d), dtan(d), asin(x), acos(d), atan(x), atan2(d, 2d0), atan(d, 2d0)
  print '(12es13.5)', sinh(a), cosh(d), tanh(a), asinh(x), acosh(d + 1), atanh(d)
  print '(12es13.5)', log10(x), alog10(x), dlog10(d), hypot(x, 2.0), gamma(d), log_gamma(d), erf(x), erfc(x), erfc_scaled(d)
  print '(12es13.5)', bessel_j0(d), bessel_j1(x), bessel_jn(3, d), bessel_y0(d), bessel_y1(d), bessel_yn(2, d)
  c = (0.3, -0.7); z = c
  print '(12es13.5)', sqrt(c), exp(z), log(c), sin(z), cos(c), tan(z), abs(c), cabs(c), z/(1d0, 2d0)
  print '(12es13.5)', asin(z), acos(z), atan(z), sinh(z), cosh(z), tanh(z), asinh(z), acosh(z), atanh(z)
  print *, exponent(d), fraction(x), scale(x, 3), set_exponent(d, 4), spacing(x), spacing(d), rrspacing(x), nearest(x, 1.0)
  print *, max0(3, 4), amax0(3, 4), max1(3.7, 2.2), min1(3.7, 2.2), dmax1(d, 1d0), iabs(-4), idim(5, 2), dim(x, 0.1)
  print *, maskl(3), maskr(3), maskl(3, 1), dshiftl(1, -1, 3), dshiftr(5, 9, 2)
  b = 77
  print *, dshiftl(b, b, 3), ishft(b, 1), radix(x)
  i = 6
  print *, selected_int_kind(i), selected_real_kind(i + 3), selected_real_kind(i, 200)
  call random_number(h)
  print *, all(h >= 0 .and. h < 1), abs(sum(h)/200 - 0.5) < 0.2
  call random_seed(size=n)
  print *, n > 0
  call system_clock(i)
  call system_clock(count_rate=i)
  print *, i > 0
  call system_clock(big, n)
  call cpu_time(x)
  print *, x >= 0, command_argument_count()
  call date_and_time(values=v)
  print *, v(1) > 2000
  call get_command_argument(1, t, n, i)
  print *, n, i > 0
  call get_environment_variable('HOME', t, n)
  print *, trim(t), n
  call execute_command_line('true', exitstat=i)
  print *, i
  ptr = c_null_ptr
  print *, c_associated(ptr), c_associated(c_loc(k)), c_associated(c_loc(k), ptr)
  print *, is_iostat_end(-1), is_iostat_eor(5), is_contiguous(a)
  print *, kind(mod(7_1, 300_8)), mod(7_1, 300_8), modulo(-7_2, 40000_4), dim(100_1, -100_8)
  open (newunit=i, status='scratch')
  close (i)
  open (newunit=n, status='scratch')
  print *, i == n, i < 0                             ! the number is free again
  close (n)
  print '(12es13.5)', tan(a), merge(z, (1d0, 1d0), i == 0)
end program intrinsic_functions
