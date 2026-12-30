!$fo language(gnu)
! Functions of character(*), whose callers declare the length, and entries with results of other types
character(*) function padded(s)
  character(*), intent(in) :: s
  padded = s
end function padded

function with_inner() result(r)
  character(*) :: r
  r = "efgh"
  call change()
contains
  subroutine change()
    if (r(1:2) == "ef") r = "wxyz"
  end subroutine change
end function with_inner

character(*) function applied(f, s)
  character(*), external :: f
  character(*), intent(in) :: s
  applied = f(s)//"|"
end function applied

double precision function half(x)
  double precision x
  complex cplane
  logical is_large
  half = x/2
  return
  entry nfloor(x)
  nfloor = int(x)
  return
  entry cplane(x)
  cplane = cmplx(real(x), -real(x))
  return
  entry is_large(x)
  is_large = x > 100
end function half

module reversed
  implicit none
contains
  function counts(n) result(r)
    integer, intent(in) :: n
    integer, allocatable :: r(:), s(:)
    allocate (r(n))
    r = 1
    return
  entry shifted(n) result(s)
    allocate (s(n))
    s = 2
    r = r + s(1)
  end function counts

  function first(x) result(r)
    real, intent(in) :: x(4)
    real :: r(4), s(4)
    r = x
    return
  entry second(x) result(s)
    s = x
    r = s([4, 3, 2, 1])
  end function first
end module reversed

subroutine asks(n)
  integer, intent(in) :: n
  character(n), external :: padded
  character(2*n) :: with_inner
  external with_inner
  print "(3a)", "[", padded("abcdef"), "]"
  print "(3a, i0)", "[", with_inner(), "]", len(with_inner())
end subroutine asks

program results_from_callers
  use reversed
  implicit none
  character(8), external :: padded
  character(12), external :: applied
  character(*), parameter :: revision = "$Revision: 123 $"
  character(*), parameter :: number = trim(revision(11:15))
  double precision, external :: half
  complex, external :: cplane
  integer, external :: nfloor
  logical, external :: is_large
  character(8) :: text
  text = padded("abc")
  print "(3a)", "[", text, "]"
  print "(3a)", "[", applied(padded, "abcdefghij"), "]"
  call asks(3)
  call asks(9)
  print *, half(3d0), nfloor(7.75d0), cplane(2d0), is_large(101d0)
  print *, counts(2), shifted(3)
  print *, first([1.0, 2.0, 3.0, 4.0])
  print "(3a, i0)", "[", number, "]", len(number)
end program results_from_callers
