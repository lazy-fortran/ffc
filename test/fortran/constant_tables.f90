! Tables of constants: with quotients, converted from whole numbers, in two dimensions. Loops over them, and an index known only later
module constant_tables
  implicit none
  integer, parameter :: dp = kind(1d0), ex(0:8) = [0, 1, 0, -1, 0, 1, -1, -1, 1]
  real(dp), parameter :: pi = 3.141592653589793_dp, half = 1/2.0_dp
  real(dp), parameter :: w(0:8) = [4.0_dp/9.0_dp, 1/9.0_dp, 1.0_dp/9, 1.0_dp/9.0_dp, 1.0_dp/9.0_dp, &
                                   1.0_dp/36.0_dp, 1.0_dp/36.0_dp, half/18, -(-1.0_dp/36.0_dp)]
  real(dp), parameter :: vx(0:8) = real(ex, dp), angle(3) = [pi/3, 2*pi - 1, pi*pi + half]
  real, parameter :: short(4) = [1.0/3.0, 0.1 + 0.2, 1e10*3.3, real(1.0_dp/3.0_dp)], from_long(3) = real(angle)
  real(dp), parameter :: from_short(2) = [1.0/3.0, 0.1]
  real(dp), parameter :: b(3, 3) = reshape([1.0_dp/5, 3.0_dp/40, 44.0_dp/45, 0.0_dp, 9.0_dp/40, -56.0_dp/15, 0.0_dp, 0.0_dp, &
                                           32.0_dp/9], [3, 3])
  integer, parameter :: turned(2, 3) = reshape([1, 2, 3, 4, 5, 6], [2, 3], order=[2, 1])
  type :: pair
    integer(selected_int_kind(4)) :: a = -3
    real :: x = 2.5
  end type pair
  type(pair), parameter :: pairs(2) = [pair(), pair(7, -1.25)]
contains
  function moments(f) result(m)
    real(dp), intent(in) :: f(0:8)
    real(dp) :: m(3)
    integer :: k
    m = 0
    do k = 0, 8
      m(1) = m(1) + w(k)*f(k)
      m(2) = m(2) + ex(k)*w(k)*f(k)
    end do
    m(3) = dot_product(vx, f)
  end function moments

  function product_with(x) result(y)
    real(dp), intent(in) :: x(3)
    real(dp) :: y(3)
    integer :: i, j
    y = 0
    do j = 1, 3
      do i = 1, 3
        y(i) = y(i) + b(i, j)*x(j)
      end do
    end do
  end function product_with
end module constant_tables

program tables
  use constant_tables
  implicit none
  real(dp) :: f(0:8)
  integer :: i, k
  do i = 0, 8
    f(i) = 1 + i/7.0_dp
  end do
  print '(4(z17))', moments(f), product_with(f(0:2)), angle
  print '(4(z17))', w, from_short
  print '(5(z9))', short, from_long
  do i = 1, 2
    k = mod(i, 2) + 1
    print '(4i4, f7.3)', turned(i, :), pairs(k)
    print '(2z17)', x_of(k), b(k + 1, i)
  end do
  print '(i4, f7.3, 2i4, f7.3)', pairs(1), pairs(2)%a, turned(2, 1), pairs(2)%x
  print '(3z17)', f(1)/8, f(2)/(-0.25_dp), f(3)*1.0_dp
contains
  real(dp) function x_of(k)
    integer, intent(in) :: k
    x_of = pairs(k)%x/3
  end function x_of
end program tables
