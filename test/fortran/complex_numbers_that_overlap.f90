! Loops over complex numbers whose arrays overlap by whole numbers, by one part and not at all, and with arrays of assumed shape
module overlaps
  implicit none
contains
  subroutine turn(n, r, from, to, w)
    integer, intent(in) :: n, from, to
    real(8), intent(inout) :: r(*)
    real(8), intent(in) :: w(2)
    real(8) :: x, y
    integer :: i
    do i = 0, n - 1
      x = r(from + 2*i)
      y = r(from + 2*i + 1)
      r(to + 2*i) = x*w(1) - y*w(2)
      r(to + 2*i + 1) = x*w(2) + y*w(1)
    end do
  end subroutine turn
  subroutine add_product(x, y, z, c)
    complex(8), intent(in) :: x(:), y(:), c
    complex(8), intent(inout) :: z(:)
    integer :: i
    do i = 1, size(z)
      z(i) = z(i) + c*x(i) - y(i)
    end do
  end subroutine add_product
end module overlaps

program complex_numbers_that_overlap
  use overlaps
  implicit none
  integer, parameter :: n = 23
  real(8) :: r(4*n)
  complex(8) :: p(n), q(n), s(n)
  integer :: i, k
  do k = -9, 9
    r = [(mod(7*i, 11) - 5d0, i = 1, 4*n)]
    call turn(n, r, 11, 11 + k, [0.6d0, 0.8d0])
    print '(i4, 3f14.6)', k, sum(r), r(7 + n), r(2*n)
  end do
  p = [(cmplx(i, 3 - i, 8), i = 1, n)]
  q = [(cmplx(mod(i, 5), i, 8), i = 1, n)]
  s = (1,2)
  call add_product(p, q, s, (0.5d0,-2d0))
  print *, sum(s), s(n)
  call add_product(p(n:1:-1), q, s, (0.5d0,-2d0))
  print *, sum(s), s(1)
  call add_product(p(1:n:3), q(2:n:3), s(:7), (0.5d0,-2d0))
  print *, sum(s), s(7)
end program complex_numbers_that_overlap
