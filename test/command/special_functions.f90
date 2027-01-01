! The functions of fortrt_special and the complex functions against those with 113 bits: the largest error is 2 units in the last
! place, and 8 units of the absolute value for complex results. Each part of a power has an error below 1 unit
program special_functions
  implicit none
  integer, parameter :: dp = kind(1d0), qp = 16, many = 400
  character(len=*), parameter :: names(9) = [character(len=9) :: 'erfc', 'gamma', 'log_gamma', 'bessel_j0', 'bessel_j1', &
    'bessel_y0', 'bessel_y1', 'bessel_jn', 'bessel_yn']
  character(len=*), parameter :: complex_names(12) = [character(len=5) :: 'exp', 'log', 'sqrt', 'sin', 'tan', 'tanh', 'asin', &
    'acos', 'atan', 'asinh', 'acosh', 'atanh']
  real(dp) :: x, y(9), part(2)
  real(qp) :: a, exact(9)
  complex(dp) :: z, p, w(12)
  complex(qp) :: c, exact_w(12)
  integer :: i, k, n, wrong

  wrong = 0
  call random_init(repeatable=.true., image_distinct=.true.)
  do i = 1, many
    call random_number(part)
    x = 25*part(1)
    if (mod(i, 4) == 0) x = 1000*part(1)
    n = 2 + mod(i, 30)
    a = x
    y = [erfc(0.9_dp*x), gamma(x), log_gamma(x), bessel_j0(x), bessel_j1(x), bessel_y0(x), bessel_y1(x), bessel_jn(n, x), &
         bessel_yn(n, x)]
    exact = [erfc(real(0.9_dp*x, qp)), gamma(a), log_gamma(a), bessel_j0(a), bessel_j1(a), bessel_y0(a), bessel_y1(a), &
             bessel_jn(n, a), bessel_yn(n, a)]
    do k = 1, 9
      if (abs(exact(k)) > huge(x) .and. abs(y(k)) > huge(x)) cycle
      if (abs(y(k) - exact(k)) <= 2*spacing(real(exact(k), dp))) cycle
      wrong = wrong + 1
      if (wrong < 9) print *, names(k), n, x, y(k), real(exact(k), dp)
    end do

    z = cmplx(6*part(1) - 3, 6*part(2) - 3, dp)
    if (mod(i, 4) == 0) z = z/abs(z)*(1 + 1.0e-5_dp*part(1))         ! the logarithm is nearly imaginary
    c = z
    w = [exp(z), log(z), sqrt(z), sin(z), tan(z), tanh(z), asin(z), acos(z), atan(z), asinh(z), acosh(z), atanh(z)]
    exact_w = [exp(c), log(c), sqrt(c), sin(c), tan(c), tanh(c), asin(c), acos(c), atan(c), asinh(c), acosh(c), atanh(c)]
    do k = 1, 12
      if (abs(w(k) - exact_w(k)) <= 8*spacing(real(abs(exact_w(k)), dp))) cycle
      wrong = wrong + 1
      if (wrong < 9) print *, complex_names(k), z, w(k), cmplx(exact_w(k), kind=dp)
    end do
    if (abs(real(w(2)) - real(exact_w(2))) > 2*spacing(real(exact_w(2), dp))) then
      wrong = wrong + 1
      if (wrong < 9) print *, 'real part of log', z, real(w(2)), real(exact_w(2), dp)
    end if
    p = cmplx(20*part(2) - 10, 5*part(1) - 3, dp)
    if (mod(i, 3) == 0) p = anint(real(p))/2
    z = z**p
    c = c**cmplx(p, kind=qp)
    if (abs(real(z) - real(c)) > spacing(real(real(c), dp)) .or. abs(aimag(z) - aimag(c)) > spacing(real(aimag(c), dp))) then
      wrong = wrong + 1
      if (wrong < 9) print *, 'power', p, z, cmplx(c, kind=dp)
    end if
  end do
  if (wrong == 0) print '(a)', 'special functions are right'
  if (wrong > 0) print *, wrong
end program special_functions
