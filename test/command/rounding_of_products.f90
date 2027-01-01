! a*a is 1 + 2**(-29) + 2**(-60), whose last part gets lost if the product is rounded before the sum. Prints for a product in front
! of a sum, one in parentheses and one in a loop whether that part is there
program rounding_of_products
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), volatile :: a
  real(dp) :: x(40), y(40), one, rest(3)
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
  print '(3l2)', rest > 0
end program rounding_of_products
