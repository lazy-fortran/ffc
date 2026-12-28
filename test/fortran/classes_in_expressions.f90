!$fo language(gnu)
! Class objects: assignment, allocation, types, intent(out) and parts of them
module assigned_results_m
  type, abstract :: a
  end type
  type, extends(a) :: t
    integer :: k
  end type
  interface t
    procedure :: init
  end interface
contains
  function init() result(s)
    type(t) :: s
    s%k = 100
  end
end

subroutine assigned_results()
  use assigned_results_m
  class(a), allocatable :: x(:), y
  allocate (t :: x(2))
  x = t()
  select type (x)
  type is (t)
    print *, x%k
  end select
  y = t()
  select type (y)
  type is (t)
    print *, y%k
  end select
  x = [t(3), t(4), t(5)]
  select type (x)
  type is (t)
    print *, x%k
  end select
end subroutine assigned_results

module parts_of_arguments_m
  type t
    integer :: a
  end type
  type, extends(t) :: u
    integer :: b
  end type
contains
  function f(x) result(z)
    class(t) :: x(:)
    type(t) :: z(size(x%a))
    z%a = 42
  end
  function g(x) result(z)
    class(t) :: x(:)
    type(t) :: z(size(x))
    z%a = x%a
  end
end

subroutine parts_of_arguments()
  use parts_of_arguments_m
  class(t), allocatable :: y(:), z(:)
  allocate (u :: y(3))
  y%a = [1, 2, 3]
  print *, size(f(y))
  z = f(y)
  print *, size(z), z%a
  z = g(y)
  print *, size(z), z%a
end subroutine parts_of_arguments

subroutine copied_by_allocate()
  type b
    integer :: i = 0
  end type
  type, extends(b) :: e
    character(2) :: c
    integer, allocatable :: d(:)
  end type
  class(b), allocatable :: x(:), y(:), z(:), w
  allocate (e :: x(2))
  select type (x)
  type is (e)
    x(2)%c = 'xy'
    x(2)%d = [1, 2, 3]
  end select
  allocate (y, source=x)
  allocate (z(2), source=x(2))
  allocate (w, source=x(2))
  select type (y)
  type is (e)
    print *, y(2)%c, y(2)%d, allocated(y(1)%d)
  end select
  select type (z)
  type is (e)
    print *, z(1)%c, z(1)%d, z(2)%d
  end select
  select type (w)
  type is (e)
    print *, w%c, w%d
  end select
end subroutine copied_by_allocate

subroutine nested_constructors()
  type a
    integer, allocatable :: c1
  end type
  type b
    type(a) :: c2
  end type
  type(b), allocatable :: v(:)
  type(b) :: w(4)
  allocate (v(4))
  v = b(a(3))
  v(2)%c2%c1 = 7
  v(3)%c2%c1 = 11
  print *, v(1)%c2%c1, v(2)%c2%c1, v(3)%c2%c1, v(4)%c2%c1
  w = b(a(5))
  w(1)%c2%c1 = 6
  print *, w(1)%c2%c1, w(2)%c2%c1
end subroutine nested_constructors

subroutine messages()
  integer, allocatable :: i(:), j
  character(60) :: e
  integer n
  e = 'none'
  allocate (i(4), stat=n, errmsg=e)
  print *, n, trim(e)
  allocate (i(4), stat=n, errmsg=e)
  print *, n, trim(e)
  deallocate (i, stat=n, errmsg=e)
  print *, n, trim(e)
  deallocate (i, stat=n, errmsg=e)
  print *, n, trim(e)
  deallocate (j, stat=n)
  print *, n
end subroutine messages

subroutine sizes()
  type t
    integer :: a
  end type
  type(t) :: y(3)
  type(t), allocatable :: w(:)
  allocate (w(4))
  print *, size(y%a)
  print *, size(w%a), size(w%a, 1)
  call q(y)
contains
  subroutine q(x)
    type(t) :: x(:)
    integer :: n
    print *, size(x%a), size(x%a, 1), shape(x%a)
    n = size(x%a)
    print *, n
  end
end subroutine sizes

module grown_array_m
  type op_t
    integer :: code = 3, b = 4
  end type
  type c_t
    integer :: count = 0
    type(op_t), allocatable :: op(:)
  end type
  type(c_t) :: code
  type(op_t), allocatable :: x(:)
  type(op_t) :: w(5)
contains
  subroutine grow(c)
    type(c_t), intent(inout) :: c
    type(op_t), allocatable :: more(:)
    allocate (more(2*max(size(c%op), 2)))
    more(1:size(c%op)) = c%op
    call move_alloc(more, c%op)
  end
  subroutine clean(c)
    type(c_t), intent(out) :: c
    allocate (c%op(2))
  end
end

subroutine grown_array()
  use grown_array_m
  integer i
  call clean(code)
  do i = 1, 20
    if (code%count == size(code%op)) call grow(code)
    code%count = code%count + 1
    code%op(code%count)%code = i
  end do
  print *, size(code%op), code%op(20)%code, code%op(3)%b
  allocate (x(4))
  x(2) = code%op(7)
  print *, x%code
  w = x(2)
  print *, w%code
  w(2:3) = x(1:2)
  print *, w%code
  print *, maxloc(w%code), maxloc([1.0, 5.0, 2.0])
end subroutine grown_array

subroutine types_compared()
  type t1
  end type
  type t2
  end type
  type, extends(t1) :: t3
  end type
  class(t1), allocatable :: a
  class(t2), allocatable :: b
  type(t2) :: c
  type(t1) :: d
  class(t1), allocatable :: e
  print *, same_type_as(a, b), same_type_as(c, d), same_type_as(a, d), same_type_as(a, e)
  allocate (a, b)
  allocate (t3 :: e)
  print *, same_type_as(a, b), same_type_as(c, d), same_type_as(a, d), same_type_as(a, e), extends_type_of(e, a)
end subroutine types_compared

subroutine types_of_pointers()
  type t
    integer :: a = 1
  end type
  type, extends(t) :: u
    integer :: b = 3
  end type
  class(t), allocatable :: x, y, v(:)
  class(u), allocatable :: w
  class(t), pointer :: p => null()
  type(t) :: z
  type(u) :: zz
  print *, same_type_as(x, y), same_type_as(x, z), same_type_as(w, x), same_type_as(w, zz), extends_type_of(w, x)
  print *, same_type_as(p, z), same_type_as(v, z)
  allocate (u :: x, v(3))
  print *, same_type_as(x, w), same_type_as(v, w)
  deallocate (x)
  print *, same_type_as(x, z)
  call s(x)
contains
  subroutine s(x)
    class(t), allocatable :: x
    class(t), allocatable, save :: g
    print *, same_type_as(x, g)
    allocate (u::g)
    print *, same_type_as(w, g)
  end
end subroutine types_of_pointers

module private_constructor_a
  private
  public :: o
  type :: o
    integer :: k = 0
  end type
  interface o
    module procedure new_o
  end interface
contains
  function new_o() result(r)
    type(o) :: r
    r%k = 7
  end
end

subroutine private_constructor()
  use private_constructor_a, only: o
  type(o) :: x
  x = o()
  print *, x%k
end subroutine private_constructor

subroutine renewed_arrays()
  type t
    integer :: i = 5
    integer, allocatable :: a(:)
  end type
  type(t) :: v(3), g(2, 2)
  v%i = 1
  allocate (v(2)%a(3))
  call r(v)
  print *, v%i, allocated(v(2)%a)
  g%i = 7
  call e(g)
  print *, g%i
contains
  subroutine r(a)
    class(t), intent(out) :: a(:)
    print *, a%i
  end subroutine
  subroutine e(a)
    class(t), intent(out) :: a(2, 2)
    print *, a%i
  end subroutine
end subroutine renewed_arrays

subroutine renewed_objects()
  type t
    integer :: a = 1
  end type
  type, extends(t) :: u
    integer :: b = 3
    integer, allocatable :: w(:)
  end type
  type(u) :: y
  class(t), allocatable :: c
  class(t), allocatable :: d(:)
  type(u) :: z(3)
  y = u(4, 5, [1])
  call o(y)
  print *, y%a, y%b, allocated(y%w)
  allocate (c, source=u(7, 8, null()))
  call o(c)
  select type (c)
  type is (u)
    print *, c%a, c%b
  end select
  z%a = 5; z%b = 6
  call q(z)
  print *, z%a, z%b
  allocate (u :: d(2))
  d%a = 9
  call q(d)
  print *, d%a
contains
  subroutine o(x)
    class(t), intent(out) :: x
  end
  subroutine q(x)
    class(t), intent(out) :: x(:)
  end
end subroutine renewed_objects

module result_of_extended_type_m
  type b
  end type
  type, extends(b) :: e
  end type
contains
  subroutine r()
    class(b), allocatable :: v
    v = n()
    print *, allocated(v)
  end subroutine
  function n()
    class(e), allocatable :: n
    allocate (n)
  end function
end module

subroutine result_of_extended_type()
  use result_of_extended_type_m
  call r
end subroutine result_of_extended_type

subroutine part_of_an_array()
  type t
    integer :: a = 1, b = 2
  end type
  type(t) :: x(4)
  integer c(4)
  x%a = [1, 2, 3, 4]
  associate (a => x%a)
    c = foo(a)
    print *, c
    call s(a)
    call s2(a)
  end associate
  c = foo(x%a)
  print *, c
contains
  function foo(arg) result(r)
    integer :: arg(4), r(4)
    r = arg + 10
  end
  subroutine s(x)
    integer x(*)
    print *, x(1:4)
  end
  subroutine s2(x)
    integer, contiguous :: x(:)
    print *, x(1:4)
  end
end subroutine part_of_an_array

program test
  call assigned_results()
  call parts_of_arguments()
  call copied_by_allocate()
  call nested_constructors()
  call messages()
  call sizes()
  call grown_array()
  call types_compared()
  call types_of_pointers()
  call private_constructor()
  call renewed_arrays()
  call renewed_objects()
  call result_of_extended_type()
  call part_of_an_array()
end program test
