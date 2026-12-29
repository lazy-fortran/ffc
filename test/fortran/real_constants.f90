! Real constants in all places where an instruction can take them
module consts_m
  implicit none
  real, parameter :: half = 0.5, minus = -0.75
  real(8), parameter :: tenth = 0.1d0, small = 0.1
contains
  function f(x) result(y)
    real, intent(in) :: x
    real :: y
    y = 1.5 - x*half
    if (y > 0.25) y = y/3.0
    if (2.0 < y) y = -y
    y = max(y, minus) + 1.0e-3
  end function f
  function g(x) result(y)
    real(8), intent(in) :: x
    real(8) :: y
    y = tenth*x - 2.5d0/x
    if (y == -4.8d0 .or. x /= 0.5d0) y = y + small
    y = y + 0.3 + (-0.0d0)
  end function g
  subroutine fill(a, b)
    real, intent(out) :: a(:)
    real(8), intent(out) :: b(:)
    integer :: i
    a = -2.5
    b = 0.1
    do i = 1, size(a), 3
      a(i) = merge(0.75, -0.0, mod(i, 2) == 0)
      b(i) = i*0.7d0 - 0.7
    end do
  end subroutine fill
end module consts_m
program consts
  use consts_m
  implicit none
  real :: a(17), s
  real(8) :: b(17), t
  complex :: z
  integer :: i
  do i = -3, 6
    print "(i3, z10.8, z18.16)", i, f(real(i)), g(i + 0.5d0)
  end do
  call fill(a, b)
  print "(17z9.8)", a
  print "(9z18.16)", b
  s = 0.0
  t = 1.0
  do i = 1, 100
    s = s + 0.1
    t = t*1.01d0 + 0.1
  end do
  z = (0.5, -1.25)*s
  print "(z10.8, z18.16, 2z10.8)", s, t, z
  print "(3i6)", ceiling(2.5 + s), floor(-0.5 - s), nint(half*s)
  print "(2z18.16)", 2.0d0**(-54), 0.1_8 + 0.2_4
  b(1:4) = [real(8) :: -1.0, -0.0, -1.8e-44, 3.0e38]
  t = -0.0
  b(5) = t
  t = -1.8e-44
  b(6) = t
  t = minus
  b(7) = t
  print "(7z18.16)", b(1:7)
  print "(3z10.8)", atan2(1.0, -1.0), real(b'01101'), real(z'bf800000')
  print "(2i4)", floor(-3.5, kind=8), floor(-3.5)
end program consts
