! common, equivalence, block data, initial addresses, statement functions, a(*)
block data start
  common /numbers/ a, b, i(3)
  common /texts/ t
  character(4) :: t
  real :: a, b
  integer :: i
  data a, b /1.5, 2.5/, i /1, 2, 3/, t /'abcd'/
end block data start

module procedures
  implicit none
  abstract interface
    integer function change(x)
      integer, intent(in) :: x
    end function change
  end interface
  integer, target :: number = 7, table(3) = [10, 20, 30]
  integer, pointer :: p => number
  type :: holder
    integer, pointer :: p => number
    procedure(change), pointer, nopass :: f => twice
  end type holder
  type(holder) :: kept
contains
  integer function twice(x)
    integer, intent(in) :: x
    twice = 2*x
  end function twice
end module procedures

program shared_memory
  use procedures
  implicit none
  real :: a, b, x(4), y(2, 2), z, f, u
  integer :: i, k, bits
  character(4) :: t
  character(1) :: letters(4)
  double precision :: d
  common /numbers/ a, b, i(3)
  common /texts/ t
  common d, k
  equivalence (x(2), y(1, 1)), (z, bits), (letters(1), t)
  type(holder) :: h
  f(u) = u*u + a
  print *, a, b, i, t, letters(2)
  d = 0.25d0
  k = 5
  call other(i, x)
  print *, d, k, b, i
  x = [1.0, 2.0, 3.0, 4.0]
  print *, y(1, 1), y(2, 1), y(1, 2), f(2.0), f(a)
  z = 1.0
  print *, bits
  print *, p, table, kept%p, kept%f(4), h%p, h%f(5)
  call local(3)
contains
  recursive subroutine local(n)
    integer, intent(in) :: n
    integer :: v(4), w(2)
    equivalence (v(3), w(1))
    v = n
    w(2) = -n
    if (n > 0) call local(n - 1)
    print *, v
  end subroutine local
end program shared_memory

subroutine other(i, x)
  implicit none
  integer :: i(0:*), n, m, k
  real :: x(2, *), c, d(2)
  common // m(2), k
  common /numbers/ c, n(2), d
  print *, i(0), i(2), n(2), k
  c = 3
  d(1) = 0
  x(1, 2) = 8
  i(1) = 77
end subroutine other
