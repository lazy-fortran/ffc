!$fo language(gnu)
! What the standard leaves open or leaves to the program, as gfortran has it: widths of 0, 0/0 of complex numbers,
! gaps of empty arrays, pointers to objects without components, declared lengths of pointers to texts
module details
  implicit none
  type :: empty
  end type empty
  type, extends(empty) :: also_empty
  end type also_empty
  type, extends(empty) :: item
    integer :: v = 0
  end type item
end module details

program same_details
  use details
  implicit none
  character(len=60) :: text
  character(len=8) :: forms(8) = ['(E0.4)  ', '(E0.4e3)', '(E0.8e1)', '(E0.8e4)', '(D0.9)  ', '(G0.4e3)', '(1pE0.3)', '(ES0.3) ']
  complex :: a = (-0.1, -2.2), zero = (0.0, 0.0), one = (1.0, 0.0)
  complex(kind=8) :: b = (1.0d0, 2.0d0), none = (0.0d0, 0.0d0)
  integer, target :: v(6) = [1, 2, 3, 4, 5, 6], m(3, 4) = 0
  type(empty), target :: x
  type(also_empty), target :: y, list(11)
  type(item), target :: z
  class(*), pointer :: u(:)
  class(empty), pointer :: p
  character(len=30), target :: line = 'abcdefghijklmnopqrstuvwxyz'
  integer :: i, four = 4, two = 2
  do i = 1, size(forms)
    write (text, forms(i)) 0.00314
    print *, forms(i), trim(text)
    write (text, forms(i)) -0.00314
    print *, forms(i), trim(text)
    write (text, forms(i)) -0.00314d0
    print *, forms(i), trim(text)
  end do
  print *, a/zero, one/zero, b/none, a/one
  print *, is_contiguous(v(two:1:four)), is_contiguous(v(two:1)), is_contiguous(m(four:2, :)), is_contiguous(v(::two))
  p => x                                             ! x and y have size 0 and may or may not stand at the same place
  print *, associated(p, x)
  p => y
  print *, associated(p, y)
  nullify (p)
  print *, associated(p, y)
  u => list
  print *, storage_size(u), storage_size(y), storage_size(z), associated(p, z)
  z%v = 7
  print *, transfer(z, 0)
  print *, len(part(12)), part(12)
contains
  function part(n)
    integer, intent(in) :: n
    character(len=n), pointer :: part
    part => line
  end function part
end program same_details
