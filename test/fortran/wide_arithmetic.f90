! Real and complex numbers of kinds 10 and 16: arithmetic, functions, arguments by value.
program wide_arithmetic
  implicit none
  integer, parameter :: q = 16, x = 10
  real(q) :: a1, b1, c(3)
  real(x) :: t, u
  integer(q) :: i, j
  complex(q) :: z, w
  complex(x) :: v
  integer :: k
  a1 = 2; b1 = 3
  print *, real(a1/b1, 8), real(sqrt(a1), 8), a1 < b1, a1 == b1, int(b1*7)
  print *, real(a1/b1 - 2.0_8/3.0_8, 8)
  t = 1; u = 3
  print *, real(t/u - 1.0_8/3.0_8, 8), real(sin(t), 8), real(exp(u), 8)
  print *, real(sin(a1), 8), real(a1**b1, 8), real(a1**(-3), 8), real(b1**0.5_q, 8)
  i = 10; j = i**30
  print *, real(j, 8), int(j/i**15), int(mod(j, 1000007_q)), j > i
  i = 170141183460469231731687303715884105727_q
  print *, real(i, 8), int(shiftr(i, 100)), popcnt(i), leadz(1_q)
  c = [1, 2, 3]; c = c*0.1_q
  print *, real(sum(c), 8), real(maxval(c), 8), real(dot_product(c, c), 8)
  z = (1, 2); w = z*z + 1
  print *, real(w, 8), real(aimag(w), 8), real(abs(z), 8)
  v = z; v = sqrt(v)*2/v
  print *, real(v, 8), real(aimag(v), 8)
  print *, huge(1.0_q) > 1e300_8, epsilon(t) == 2.0_x**(-63), tiny(a1) > 0, digits(a1), precision(t), range(a1), maxexponent(t)
  print *, real(max(a1, b1), 8), real(sign(a1, -b1), 8), real(abs(-t), 8), nint(2.6_q), floor(-2.5_x), real(mod(7.5_q, 2.0_q), 8)
  do k = 1, 3
    a1 = a1 + k
  end do
  print *, real(a1, 8), real(f(a1), 8), real(g(t, i), 8), real(gamma(5.0_x), 8), real(atan2(1.0_q, 1.0_q), 8)
contains
  function f(y) result(r)
    real(q), intent(in) :: y
    real(q) :: r
    r = y*y
  end function
  function g(y, n) result(r)
    real(x), value :: y
    integer(q), value :: n
    real(x) :: r
    r = y + n
  end function
end program
