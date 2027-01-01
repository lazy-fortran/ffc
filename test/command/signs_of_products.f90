! Products and sums with each combination of signs, for one number and for several at once, in a procedure with more numbers than
! registers. All results are whole numbers, so that each way of rounding gives the same
module signs_of_products
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  subroutine single(a, b, c, d, e, f, g, h, o, p, q, r, s, t, u, v, w, x, y)
    real(dp), intent(in) :: a, b, c, d, e, f, g, h, o, p, q, r, s, t, u, v, w, x
    real(dp), intent(out) :: y(8)
    y(1) = -a*b - c*d
    y(2) = -a*b + c*d
    y(3) = a*b - c*d
    y(4) = -(a*b*2) + e*f
    y(5) = -(a*3) - (-e)*f
    y(6) = (-a)*b - (-c)*d
    y(7) = -a*b - c*d - e*f - g*h - o*p - q*r - s*t - u*v - w*x
    y(8) = a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*o + 10*p + 11*q + 12*r + 13*s + 14*t + 15*u + 16*v + 17*w + 18*x
  end subroutine single

  subroutine several(a, b, c, d, y)
    real(dp), intent(in) :: a(:), b(:), c(:), d(:)
    real(dp), intent(out) :: y(:, :)
    integer :: i
    do i = 1, size(a)
      y(i, 1) = -a(i)*b(i) - c(i)*d(i)
      y(i, 2) = -a(i)*b(i) - c(i)
      y(i, 3) = -(a(i)*2) + b(i)
      y(i, 4) = -(a(i)*2) - b(i)*c(i)
      y(i, 5) = (-a(i))*b(i) - (-c(i))
      y(i, 6) = -c(i) - a(i)*(-b(i))
    end do
  end subroutine several

  ! p stays a rounded product, although its negative value is a product as well: then the sum is p again
  elemental function rounded(a) result(y)
    real(dp), intent(in) :: a
    real(dp) :: p, y
    p = a*0.4342944819032518_dp
    y = p + ieee_fma(a, 0.4342944819032518_dp, -p)
  end function rounded
end module signs_of_products

program main
  use signs_of_products
  implicit none
  integer, parameter :: n = 11
  integer :: i, wrong
  integer :: k(18), a(n), b(n), c(n), d(n), known(n, 6), one(8)
  real(dp) :: x(18), y(8), z(n, 6)
  real(dp), volatile :: product(18)
  k = [(mod(7*i, 11) - 4, i=1, 18)]
  x = k
  call single(x(1), x(2), x(3), x(4), x(5), x(6), x(7), x(8), x(9), &
              x(10), x(11), x(12), x(13), x(14), x(15), x(16), x(17), x(18), y)
  one = [-k(1)*k(2) - k(3)*k(4), -k(1)*k(2) + k(3)*k(4), k(1)*k(2) - k(3)*k(4), -2*k(1)*k(2) + k(5)*k(6), &
         -3*k(1) + k(5)*k(6), -k(1)*k(2) + k(3)*k(4), -sum(k(1:17:2)*k(2:18:2)), sum([(i*k(i), i=1, 18)])]
  wrong = count(nint(y) /= one)
  a = [(3*i - 14, i=1, n)]
  b = [(mod(5*i, 7) - 2, i=1, n)]
  c = [(9 - 2*i, i=1, n)]
  d = [(mod(3*i, 5) - 3, i=1, n)]
  call several(real(a, dp), real(b, dp), real(c, dp), real(d, dp), z)
  known(:, 1) = -a*b - c*d
  known(:, 2) = -a*b - c
  known(:, 3) = -2*a + b
  known(:, 4) = -2*a - b*c
  known(:, 5) = -a*b + c
  known(:, 6) = -c + a*b
  wrong = wrong + count(nint(z) /= known)
  call random_number(x)
  do i = 1, 100
    product = (x + i)*0.4342944819032518_dp
    wrong = wrong + count(abs(rounded(x + i) - product) > 0)
  end do
  if (wrong == 0) print '(a)', 'the signs of products are right'
  if (wrong > 0) print *, wrong, y, one
end program main
