! A component with an internal procedure keeps the variables of the procedure around it
module m
  implicit none
  abstract interface
    integer function f(x)
      integer, intent(in) :: x
    end function f
  end interface
  type :: t
    procedure(f), pointer, nopass :: p => null()
  end type t
contains
  recursive subroutine make(n)
    integer, intent(in) :: n
    type(t) :: a, b
    a%p => inner
    b = a
    if (.not. associated(b%p, inner)) stop 1
    if (b%p(1) /= n + 1) stop 2
    if (n > 0) call make(n - 1)
    if (a%p(5) /= n + 5) stop 3
    a%p => outer
    if (a%p(5) /= 50) stop 4
  contains
    integer function inner(x)
      integer, intent(in) :: x
      inner = x + n
    end function inner
  end subroutine make
  integer function outer(x)
    integer, intent(in) :: x
    outer = 10*x
  end function outer
end module m
program procedures_as_components
  use m
  call make(5)
  print *, 'pass'
end program procedures_as_components
