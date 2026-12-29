! Short procedures that a file using the module can read in place of a call. They need private names, variables of the module,
! tables and state of their own
module bodies
  use, intrinsic :: iso_fortran_env, only: int32, int64
  implicit none
  private
  integer, parameter :: secret = 7
  integer, public :: calls = 0
  integer :: hidden = 3
  integer, parameter :: table(4) = [2, 3, 5, 7]
  type, public :: point
    private
    integer :: x = 1, y = 2
  end type point
  public :: over, half, count_call, prime, set_point, size_of_point, greet, with_hidden, first, mean
  interface mean
    module procedure mean_whole, mean_real
  end interface mean
contains
  pure function over(top, under) result(sum)
    integer(int32), intent(in) :: top, under
    integer(int32) :: sum
    integer(int32) :: rest
    rest = 255 - ishft(top, -24)
    sum = top + ishft(iand(under, 255)*rest + 128, -8)
  end function over
  elemental function half(x) result(y)
    real, intent(in) :: x
    real :: y
    y = scaled(x)
  end function half
  elemental function scaled(x) result(y)
    real, intent(in) :: x
    real :: y
    y = x*0.5 + real(secret)
  end function scaled
  subroutine count_call()
    calls = calls + 1
  end subroutine count_call
  function with_hidden(n) result(m)
    integer, intent(in) :: n
    integer :: m
    hidden = hidden + n
    m = hidden
  end function with_hidden
  function prime(i) result(p)
    integer, intent(in) :: i
    integer :: p
    p = table(i)
  end function prime
  subroutine set_point(p, x, y)
    type(point), intent(out) :: p
    integer, intent(in) :: x, y
    p%x = x
    p%y = p%y + y
  end subroutine set_point
  function size_of_point(p) result(n)
    type(point), intent(in) :: p
    integer :: n
    n = p%x*p%x + p%y*p%y
  end function size_of_point
  function greet(name) result(text)
    character(len=*), intent(in) :: name
    character(len=len(name) + 7) :: text
    text = "hello, "//name
  end function greet
  recursive function first(n) result(m)
    integer, intent(in) :: n
    integer :: m
    integer, save :: depth = 0
    depth = depth + 1
    m = depth
    if (n > 0) m = first(n - 1)
  end function first
  function mean_whole(a, b) result(c)
    integer, intent(in) :: a, b
    integer :: c
    c = (a + b)/2
  end function mean_whole
  function mean_real(a, b) result(c)
    real, intent(in) :: a, b
    real :: c
    c = (a + b)/2
  end function mean_real
end module bodies
