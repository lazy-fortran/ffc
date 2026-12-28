module m
contains
  function j()
    procedure(integer),pointer :: j
    intrinsic iabs
    j => iabs
  end function
  function k(n) result(r)
    integer, intent(in) :: n
    procedure(sub), pointer :: r
    r => null()
    if (n > 0) r => sub
  end function
  subroutine sub(y)
    integer,intent(inout) :: y
    y = y**2
  end subroutine
  subroutine apply(p, x)
    procedure(sub) :: p
    integer, intent(inout) :: x
    call p(x)
  end subroutine
end module
program t
  use m
  implicit none
  procedure(integer), pointer :: p
  procedure(sub), pointer :: s
  integer :: x
  p => j()
  print *, p(-3)
  s => k(1)
  x = 4
  call s(x)
  print *, x
  call apply(k(1), x)
  print *, x, associated(k(0)), associated(k(1))
end program
