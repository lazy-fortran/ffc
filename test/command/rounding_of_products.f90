! a*a is 1 + 2**(-29) + 2**(-60), whose last part gets lost if the product is rounded before the sum. Prints for a product in front
! of a sum, one in parentheses, one in a loop and one that is added to a variable whether that part is there
program rounding_of_products
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), volatile :: a
  real(dp) :: x(40), y(40), one, other, total, rest(4)
  integer :: i
  a = 1 + 2.0_dp**(-30)
  one = a
  x = a
  rest(1) = one*one - (1 + 2.0_dp**(-29))
  rest(2) = (one*one) - (1 + 2.0_dp**(-29))
  do i = 1, size(x)
    y(i) = (x(i)*x(i)) - (1 + 2.0_dp**(-29))
  end do
  rest(3) = maxval(y)
  other = a
  total = -(1 + 2.0_dp**(-29))
  total = total + other*other
  rest(4) = total
  print '(4l2)', rest > 0
end program rounding_of_products
