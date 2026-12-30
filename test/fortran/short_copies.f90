! Copies of small values in parts, and arrays whose elements stand in distances that are only known at run time
module small_values
  use, intrinsic :: iso_fortran_env, only: int8, int16, int64, real32, real64
  implicit none
  type :: mixed
    integer(int8) :: a = 1
    integer(int16) :: b = 2
    real(real32) :: c = 3
    real(real64) :: d = 4
    character(len=3) :: e = 'xyz'
  end type mixed
  type :: pair
    integer :: low, high
  end type pair
contains
  function turned(p) result(q)
    type(pair), intent(in) :: p
    type(pair) :: q
    q = pair(p%high, p%low)
  end function turned

  subroutine rotate(x, turns)                 ! t only holds what is copied
    complex(real64), intent(inout) :: x(:)
    integer, intent(in) :: turns
    complex(real64) :: t
    integer :: i, k
    do k = 1, turns
      t = x(1)
      do i = 1, size(x) - 1
        x(i) = x(i + 1)
      end do
      x(size(x)) = t*(0, 1)
    end do
  end subroutine rotate

  subroutine add_up(a, b, c)
    integer, intent(in) :: a(:, :), b(:, :)
    integer, intent(out) :: c(:, :)
    integer :: i, j
    do j = 1, size(a, 2)
      do i = 2, size(a, 1) - 1
        c(i, j) = 3*a(i - 1, j) + b(i, j) - a(i + 1, j)
      end do
    end do
  end subroutine add_up
end module small_values

program short_copies
  use small_values
  implicit none
  type(mixed) :: m, n, list(3)
  type(pair) :: p
  complex(real64) :: z(5)
  complex(real32) :: s, t
  integer :: a(24, 6), b(24, 6), c(24, 6), i, j
  integer(int64) :: bits
  m%b = -7
  m%d = 0.5_real64
  n = m
  m = mixed()
  list = n
  list(2) = m
  list(3)%e = list(2)%e(2:3)//list(1)%e(1:1)
  n = list(3)
  print '(2i4, 2f6.2, 1x, a)', n%a, n%b, n%c, n%d, n%e, (list(i)%a, list(i)%b, list(i)%c, list(i)%d, list(i)%e, i = 1, 2)
  p = pair(3, 9)
  p = turned(p)
  p = turned(turned(turned(p)))
  print '(2i4)', p
  bits = transfer(p, bits)
  print '(2i12)', iand(bits, 4294967295_int64), ishft(bits, -32)
  s = (1.5, -2.5)
  t = s
  s = conjg(t)*t
  if (aimag(t) < 0) t = cmplx(aimag(t), real(t))
  print '(4f7.2)', s, t
  z = [(cmplx(i, -i, real64), i = 1, 5)]
  call rotate(z, 7)
  print '(5("(", f5.1, f5.1, ")"))', z
  call rotate(z(5:1:-2), 2)
  print '(5("(", f5.1, f5.1, ")"))', z
  do j = 1, 6
    do i = 1, 24
      a(i, j) = i*j
      b(i, j) = i - 10*j
    end do
  end do
  c = 0
  call add_up(a, b, c)
  print '(24i5)', c(:, 1), c(:, 6)
  call add_up(a(24:1:-1, ::2), b(:, 6:2:-2), c(:, 4:6))
  print '(24i5)', c(:, 4), c(:, 6)
  call add_up(transpose(a(1:6, :)), b(1:6, :) + 0*b(:6, :), c(3:18:3, :))
  print '(24i5)', c(:, 1), c(:, 6)
  c = 0
  call add_up(a(1:24:23, :), b(2:1:-1, :), c(1:2, :))
  call add_up(a(3:2, :), b(3:2, :), c(3:2, :))
  print '(i4)', count(c /= 0)
end program short_copies
