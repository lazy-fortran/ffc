!$fo language(gnu)
! Named constants that are arrays: implied loops, reshape, transpose, types, and values of data
subroutine filled_with_types()
  type t
    integer :: n = 0
  end type
  type(t), parameter :: a(4) = t(1)
  type(t), parameter :: b(2, 2) = reshape(a, [2, 2])
  integer, parameter :: nn = b(2, 2)%n
  print *, nn, b%n
end subroutine filled_with_types

subroutine implied_loops()
  integer :: i, j
  integer, parameter :: x1(*) = [((i**3 + j**3, i=1, j), j=1, 3)]
  real, parameter :: x2(*) = [((i*3.5 + j**2.5, i=1, j), j=1, 3)]
  logical, parameter :: x4(*) = [(((i*2.5) > (j*1.5), i=1, j), j=1, 3)]
  print *, x1
  print *, x2
  print *, x4
end subroutine implied_loops

subroutine implied_texts()
  character(len=2), parameter :: a(2) = (/(('AB'), i=1, 2)/)
  character(len=2), parameter :: b(2) = (/(('ABCDEFGH'), i=1, 2)/)
  print *, a, b
end subroutine implied_texts

subroutine types_reshaped()
  type t
    integer :: i
  end type
  type(t), parameter :: v(*) = reshape([t(1)], [1])
  type(t), parameter :: g(2, 2) = reshape([t(1), t(2), t(3), t(4)], [2, 2])
  print *, v(1)%i, g(2, 1)%i, g%i
end subroutine types_reshaped

subroutine types_transposed()
  type u
    character(3) :: c
  end type
  type(u), parameter :: x(2, 3) = u('ab')
  type(u), parameter :: y(*, *) = transpose(x)
  print *, y(3, 2)%c, shape(y)
end subroutine types_transposed

subroutine reshaped()
  integer, parameter :: v(*) = reshape([1, 2, 3, 4], [4])
  print *, size(v), v
end subroutine reshaped

subroutine transposed()
  integer, parameter :: v(*, *) = reshape([1, 2, 3, 4, 5, 6], [3, 2])
  integer, parameter :: w(*, 0:*) = transpose(v)
  print *, shape(v), v
  print *, lbound(w), ubound(w), w
end subroutine transposed

subroutine sub()
  real :: a(5)
  integer :: i, p(3), c(2, 3)
  data(a(i), i=1, 5)/1.0, 2.0, 3*0.5/
  data p(1), (c(1, i), i=1, 3)/1, 2*4, 7/
  print *, a, p(1), c(1, :)
end

subroutine data_loops()
  call sub()
end subroutine data_loops

subroutine data_pointers()
  type t
    integer, pointer :: i
  end type
  type(t) :: y
  integer, target :: i = 10
  data y%i/i/
  real, pointer :: p
  real, save, target :: x = 42
  data p/x/
  print *, y%i, p
end subroutine data_pointers

subroutine data_elements()
  call s()
contains
  subroutine s()
    integer :: p(3)
    data p(1), p(3)/1, 7/
    print *, p(1), p(3)
  end
end subroutine data_elements

program test
  call filled_with_types()
  call implied_loops()
  call implied_texts()
  call types_reshaped()
  call types_transposed()
  call reshaped()
  call transposed()
  call data_loops()
  call data_pointers()
  call data_elements()
end program test
