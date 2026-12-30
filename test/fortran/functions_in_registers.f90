! Elementary functions of one number that depends on the last result, so that no loop takes several at once. Two arguments must not
! change places, and numbers that live across the calls keep their values
program functions_in_registers
  implicit none
  integer, parameter :: sp = kind(1.0), dp = kind(1d0)
  real(dp) :: x, y, a, b, c, d
  real(sp) :: s, t
  integer :: i, wrong
  wrong = 0
  x = 0.5_dp + command_argument_count()
  y = 2
  a = 1.25_dp*y
  b = 3.5_dp*y
  c = 0
  do i = 1, 50
    c = atan2(x, y) + 0*c
    d = atan2(y, x)
    call check(abs(c + d - acos(0.0_dp)) < 1e-14_dp .and. c < d)
    call check(abs(tan(c)*y - x) < 1e-13_dp)
    call check(abs(x**y - exp(y*log(x))) < 1e-12_dp*x**y .and. abs(y**x - exp(x*log(y))) < 1e-12_dp*y**x)
    call check(abs(sin(c)**2 + cos(c)**2 - 1) < 1e-14_dp)
    call check(abs(hypot(x, y) - sqrt(x*x + y*y)) < 1e-13_dp*(x + y))
    call check(abs(erf(x) + erfc(x) - 1) < 1e-14_dp)
    call check(abs(a - 2.5_dp) < 1e-15_dp .and. abs(b - 7) < 1e-15_dp)
    x = x + 0.01_dp*exp(-c)
  end do
  s = real(x, sp)
  t = 3
  do i = 1, 50
    call check(abs(s**t - s*s*s) < 1e-5*s**3 .and. abs(exp(log(s)) - s) < 1e-5*s)
    call check(abs(sin(s)**2 + cos(s)**2 - 1) < 1e-5)
    s = s + 0.01*sin(s)
  end do
  if (wrong == 0) print '(a)', 'functions in registers are right'
  if (wrong > 0) print '(a, i0, a)', 'functions in registers: ', wrong, ' wrong'
contains
  subroutine check(is_right)
    logical, intent(in) :: is_right
    if (.not. is_right) wrong = wrong + 1
  end subroutine check
end program functions_in_registers
