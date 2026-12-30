! Components whose size comes from parameters of the type: transfers, one parameter for all elements, and parameters of the type
! that is extended
program sized_components
  implicit none
  type :: number(a)
    integer, len :: a
    integer :: z = 4
  end type number
  type :: numbers(b)
    integer, len :: b
    type(number(1)) :: r(b)
  end type numbers
  type :: word(a)
    integer, len :: a
    character(len=a) :: c
    integer :: k(a)
  end type word
  type :: square(k, n)
    integer, kind :: k = kind(0.0)
    integer, len :: n = 4
    real(k) :: d(n, n)
  end type square
  type, extends(square) :: named(h)
    integer, kind :: h
    integer(h) :: j
  end type named
  type(numbers(3)) :: x
  type(word(:)), allocatable :: y
  type(word(3)) :: z
  class(square(4, :)), allocatable :: s
  character(len=40) :: line
  integer :: i
  print *, x
  x%r%z = [3, 2, 1]
  print *, x, x%r%a
  allocate (word(2) :: y)
  y%c = 'ab'
  y%k = [5, 6]
  print *, y
  line = 'xyz 1 2 3'
  read (line, *) z
  print *, z%c, z%k
  write (line, '(a, 3i4)') z
  print *, line
  allocate (named(4, 8, 4) :: s)
  print *, s%n, shape(s%d)
  s%d = reshape([(real(i), i = 1, s%n**2)], [s%n, s%n])
  print *, sum(s%d)
end program sized_components
