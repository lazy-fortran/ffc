! Arguments in parentheses are copies, generic names with procedures and null(x), merge and mvbits as procedures
module copies
 type d
  integer :: i = 2
 end type
contains
 subroutine set(a, b)
  type(d), intent(out) :: a
  type(d), intent(in) :: b
  a%i = b%i
 end subroutine
 subroutine tx(a, b)
  character(*), intent(out) :: a
  character(*), intent(in) :: b
  a = 'zz'
  print *, b
 end subroutine
 subroutine ar(a, b)
  integer, intent(out) :: a(:)
  integer, intent(in) :: b(:)
  a = 0
  print *, b
 end subroutine
 subroutine cx(a, b)
  complex, intent(out) :: a
  complex, intent(in) :: b
  a = 0
  print *, b
 end subroutine
end module copies

module choices
 interface g
  module procedure a, b
 end interface
 type c
 end type
 type, extends(c) :: d
  integer :: k = 3
 end type
 type(c), target :: x
 type(d), target :: y
contains
 real function a(o)
  real :: o
  a = o
 end function
 real function b(p)
  procedure(real) :: p
  b = p(0.)
 end function
 logical function yes(k)
  integer :: k
  if (k > 9) stop
  yes = .true.
 end function
 character(3) function tx(k)
  integer :: k
  if (k > 9) stop
  tx = 'abc'
 end function
end module choices

program arguments_and_copies
  implicit none
  call copied()
  call chosen()
  call reallocated()
contains
 subroutine copied()
  use copies
type(d) :: e
character(4) :: c = 'abcd'
integer :: v(3) = [1,2,3]
complex :: z = (1,2)
e%i = 4
call set(e, (e))
print *, e%i
call tx(c, (c))
call ar(v, (v))
v = [1,2,3]
call ar(v, (v(3:1:-1)))
call cx(z, (z))
print *, real(z'00000000&
 &402953FD', 8)
 end subroutine
 subroutine chosen()
  use choices
intrinsic :: cos
class(c), pointer :: px => x, py => y
integer :: i1(10) = [1,2,3,4,5,6,7,8,9,10]
integer :: iv(10) = [9,9,6,2,4,9,2,9,6,10]
print *, g(2.), g(cos)
print *, merge(yes(1), yes(2), i1(1) == 1), merge(tx(1), tx(2), i1(1) == 2), merge(yes(3), .false., .false.)
call mvbits(i1(iv), 2, 4, i1, 3)
print *, i1
print *, associated(py, y), same_type_as(py, y)
 end subroutine
 subroutine reallocated
  character(len=10), allocatable :: xx(:)
  integer, allocatable :: v(:)
  allocate(xx(2)); xx(1) = ''; xx(2) = 'dog'
  call foo((xx), xx)
  print *, xx, size(xx)
  v = [1,2,3]
  call fo2((v), v)
  print *, v
 end subroutine
 subroutine foo(a, y)
  character(len=*), intent(in) :: a(:)
  character(len=*), intent(out), allocatable :: y(:)
  if (allocated(y)) deallocate(y)
  allocate(y(1))
  y = a(2)
 end subroutine
 subroutine fo2(a, y)
  integer, intent(in) :: a(:)
  integer, intent(out), allocatable :: y(:)
  allocate(y(2))
  y = a(2)
 end subroutine
end program
