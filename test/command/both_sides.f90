! Arrays that stand on both sides of an assignment, as whole variables and components, sections, pointers and subscripts
module k
  type t
    integer, allocatable :: a(:), b(:), i(:)
    character(:), allocatable :: c(:)
    integer, pointer :: p(:) => null()
    integer :: fixed(4) = [7, 8, 9, 10]
  end type
contains
  subroutine from_dummy(s, x)
    type(t), intent(inout), target :: s
    integer, intent(in), target :: x(:)
    s%a = 10*x
  end subroutine
  subroutine same_object(s, r)
    type(t), pointer, intent(in) :: s, r
    s%a = 2*r%a + 1
    s%a = r%a(2:) - r%a(:size(r%a) - 1)
  end subroutine
end module
program p
  use k
  type(t), target :: s
  type(t), pointer :: q, r
  integer :: c(9) = [(i*i, i = 1, 9)], j(6)
  integer, allocatable :: m(:)
  s%a = [1, 2, 3, 4, 5]
  s%b = s%a*2 + s%a
  if (any(s%b /= [3, 6, 9, 12, 15])) error stop 1
  s%a = s%a(5:1:-1) + 0*s%a
  if (any(s%a /= [5, 4, 3, 2, 1])) error stop 2
  s%a = s%a(2:)
  if (size(s%a) /= 4 .or. any(s%a /= [4, 3, 2, 1])) error stop 3
  s%i = [9, 1, 2, 3, 4, 5]
  s%i = c(s%i(6:1:-1))
  if (any(s%i /= [25, 16, 9, 4, 1, 81])) error stop 4
  s%i = [9, 1, 2, 3, 4, 5]
  s%i = c(s%i(2:))
  if (size(s%i) /= 5 .or. any(s%i /= [1, 4, 9, 16, 25])) error stop 5
  s%p => s%i(5:1:-1)
  s%i = s%p
  if (any(s%i /= [25, 16, 9, 4, 1])) error stop 6
  s%a = [1, 2, 3, 4]
  call from_dummy(s, s%a(4:1:-1))
  if (size(s%a) /= 4 .or. any(s%a /= [40, 30, 20, 10])) error stop 7
  q => s; r => s
  call same_object(q, r)
  if (size(s%a) /= 3 .or. any(s%a /= -20)) error stop 8
  s%c = ['ab', 'cd', 'ef']
  s%c = s%c//s%c(3)
  if (len(s%c) /= 4 .or. any(s%c /= ['abef', 'cdef', 'efef'])) error stop 9
  s%c = [s%c(2), s%c(1)]
  if (any(s%c /= ['cdef', 'abef'])) error stop 10
  s%a = s%fixed + s%fixed(4:1:-1)
  if (any(s%a /= 17)) error stop 11
  associate (x => s%a)
    s%a = [1, 2, 3, 4]
    s%a = x(4:1:-1)
  end associate
  if (any(s%a /= [4, 3, 2, 1])) error stop 12
  j = [9, 1, 2, 3, 4, 5]
  j = c(j(6:1:-1))
  if (any(j /= [25, 16, 9, 4, 1, 81])) error stop 13
  j = [9, 1, 2, 3, 4, 5]
  j(2:6) = c(j(1:5))
  if (any(j /= [9, 81, 1, 4, 9, 16])) error stop 14
  m = [9, 1, 2, 3, 4, 5]
  m = c(m(2:))
  if (size(m) /= 5 .or. any(m /= [1, 4, 9, 16, 25])) error stop 15
  print '(a)', 'both sides are right'
end program
