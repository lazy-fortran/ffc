! A number that is loaded, then its place gets another one, then it is used: the old one counts. With whole and real numbers, alone and
! in lanes, also behind a call. And complex numbers times and by a real number
module places
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  subroutine exchange(a, b, x, y)
    integer, intent(inout) :: a(:), b(:)
    real(dp), intent(inout) :: x(:), y(:)
    integer :: i, k
    real(dp) :: t
    do i = 1, size(a)
      k = a(i)
      a(i) = b(i)
      b(i) = 3*b(i) - k
      t = x(i)
      x(i) = y(i)
      y(i) = 2*y(i) - t
    end do
  end subroutine exchange

  subroutine shift(x, s, r)                          ! each round reads what the last one has written
    real(dp), intent(inout) :: x(:)
    real(dp), intent(in) :: s
    real(dp), intent(out) :: r
    integer :: i
    r = 1
    do i = 2, size(x)
      r = x(i) - r
      x(i) = x(i - 1)*s + x(i)
      r = r*s + x(i)
    end do
  end subroutine shift

  subroutine add_one(x)
    real(dp), intent(inout) :: x
    x = x + 1
  end subroutine add_one

  function behind_call(x) result(r)
    real(dp), intent(inout) :: x
    real(dp) :: r, old
    old = x
    call add_one(x)
    r = 10*x - old
  end function behind_call
end module places

program loads_in_operations
  use places
  implicit none
  integer :: a(23), b(23), i, whole(23)
  real(dp) :: x(23), y(23), r, one
  complex(dp) :: z(4), w(4)
  complex :: short
  do i = 1, 23
    a(i) = 7*i - 50
    b(i) = i*i
  end do
  whole = a
  x = a
  y = b
  call exchange(a, b, x, y)
  print '(12(1x, i0))', a, b
  print '(12(1x, f0.1))', x, y
  if (any(3*a - whole /= b)) print '(a)', 'wrong'
  x(1:5) = [1, 2, 3, 4, 5]
  call shift(x(1:5), 0.5_dp, r)
  print '(6(1x, f0.6))', x(1:5), r
  r = behind_call(x(1))
  one = x(1) - 1
  print '(2(1x, f0.6))', r, one
  z = [(cmplx(i, -2*i, dp), i=1, 4)]
  w = z/4
  print '(8(1x, f0.4))', w
  w = one*z + z*one/8 - 3*z
  print '(8(1x, f0.4))', w
  short = (1.5, -2.5)
  print '(4(1x, f0.4))', short/2, 0.5d0*short
end program loads_in_operations
