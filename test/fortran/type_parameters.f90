! Types with kind and len parameters
module parameters_of_types
  implicit none
  type :: vector(n, k)
    integer, len :: n = 3
    integer, kind :: k = 4
    real(k) :: x(n)
    character(n) :: name
  contains
    procedure :: show4, show8
    generic :: show => show4, show8
  end type vector
  type :: nest(a, b)
    integer, len :: a, b
    integer :: q(0:a, b)
    type(vector(a + 1)) :: inner
    character(b), allocatable :: text
    integer :: tag = 7
  end type nest
contains
  integer function show4(this)
    class(vector(*, 4)), intent(in) :: this
    show4 = 100*this%n + this%k
  end function show4
  integer function show8(this)
    class(vector(*, 8)), intent(in) :: this
    show8 = 100*this%n + this%k
  end function show8
  subroutine check(x, n, total, name, code)
    type(vector(*)), intent(in) :: x
    integer, intent(in) :: n, code
    real, intent(in) :: total
    character(*), intent(in) :: name
    if (x%n /= n .or. size(x%x) /= n .or. len(x%name) /= n) error stop code
    if (sum(x%x) /= total .or. x%name /= name) error stop code + 100
  end subroutine check
  subroutine local(n, code)
    integer, intent(in) :: n, code
    type(vector(n)) :: a(2)
    integer :: i
    a(2)%x = [(real(i), i = 1, n)]
    a%name = 'abcdef'
    a(1) = a(2)
    a(1)%x(1) = -1
    call check(a(1), n, n*(n + 1)/2 - 2.0, 'abcdef'(1:n), code)
    call check(a(2), n, n*(n + 1)/2 + 0.0, 'abcdef'(1:n), code + 1)
  end subroutine local
end module parameters_of_types
program type_parameters
  use parameters_of_types
  implicit none
  type(vector) :: a
  type(vector(5)) :: b
  type(vector(2, 8)) :: long
  type(nest(2, 4)) :: c
  type(vector(3)) :: many(2)
  type(vector(:)), allocatable :: d
  type(nest(:, :)), allocatable :: e(:)
  if (a%show() /= 304 .or. long%show() /= 208 .or. kind(long%x) /= 8) error stop 1
  a%x = 1.5
  a%name = 'abcdef'
  call check(a, 3, 4.5, 'abc', 2)
  b%x = 1.5
  b%name = 'abcdef'
  call check(b, 5, 7.5, 'abcde', 3)
  b%x = [1, 2, 3, 4, 5]
  call check(b, 5, 15.0, 'abcde', 4)
  call local(2, 5)
  call local(4, 7)
  if (any(shape(c%q) /= [3, 4]) .or. any(lbound(c%q) /= [0, 1])) error stop 9
  if (c%inner%n /= 3 .or. size(c%inner%x) /= 3 .or. c%tag /= 7) error stop 10
  allocate (c%text)
  c%text = 'hello'
  if (c%text /= 'hell' .or. len(c%text) /= 4) error stop 11
  allocate (vector(6) :: d)
  d%x = 1.5
  d%name = 'abcdef'
  call check(d, 6, 9.0, 'abcdef', 12)
  deallocate (d)
  allocate (d, source=b)
  call check(d, 5, 15.0, 'abcde', 13)
  allocate (nest(1, 2) :: e(3))
  if (any(e%a /= 1) .or. any(e%b /= 2) .or. size(e(3)%q) /= 4 .or. len(e(2)%inner%name) /= 2) error stop 14
  b = vector(5)([5, 4, 3, 2, 1], 'xy')
  call check(b, 5, 15.0, 'xy', 15)
  many(1)%x = [1, 2, 3]
  many(2)%x = [4, 5, 6]
  if (any(many%x(2) /= [2, 5])) error stop 16         ! each has its own memory
  many%x(3) = 0
  if (sum(many(1)%x) + sum(many(2)%x) /= 12) error stop 17
  print '(a)', 'right'
end program type_parameters
