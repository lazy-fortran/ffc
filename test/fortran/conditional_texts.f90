!$fo language(gnu)
! Conditional expressions with texts, and arrays of texts as formats
subroutine assigned()
  logical f
  character(3) s, u, v
  character(:), allocatable :: d
  u = 'abc'; v = 'xyz'
  f = .false.
  s = (f?"yes":"no")
  print *, s, '|'
  print *, (f?"yes":"no"), '|'
  d = (f?u:v)
  print *, d, len(d)
  if ((f?"yes":"no") /= "no") print *, 6
  if ((.not. f?"yes":"no") /= "yes") print *, 7
  d = "<"//(f?u:v)//">"
  print *, d
  d = "<"//(f?"yes":"no")//">"
  print *, d
end subroutine assigned

subroutine compared()
  logical f
  f = .false.
  print *, (.not. f?"yes":"no"), '|'
  f = .true.
  print *, (f?"yes":"no"), '|'
  if ((f?"yes":"no") == "yes") print *, 'eq'
  if ("yes" == (f?"yes":"no")) print *, 'eq'
  print *, len((f?"yes":"no"))
end subroutine compared

subroutine format_in_an_array()
  character(1) :: a(5) = ['(', 'a', '4', ')', ' ']
  character(4), allocatable :: s(:)
  character(1) :: m(2, 3)
  print a, 'abcdef'
  s = ['(i5 ', ',a) ']
  print s, 7, 'x'
  m = reshape(['(', 'i', '5', ',', 'a', ')'], [2, 3])
  print m, 8, 'z'
  call f(a)
contains
  subroutine f(a)
    character(1) :: a(7:)
    print a, 'abcdef'
    print a(:), 'abcdef'
    print a(7:), 'abcdef'
  end
end subroutine format_in_an_array

program test
  call assigned()
  call compared()
  call format_in_an_array()
end program test
