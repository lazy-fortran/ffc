module m
  use iso_c_binding
  implicit none
  interface
    subroutine show(a) bind(c)
      import
      type(*), intent(in) :: a(..)
    end subroutine
    subroutine shape2(a, n) bind(c)
      import
      real(c_double), intent(inout), optional :: a(:, :)
      integer(c_int), value :: n
    end subroutine
    subroutine text(s, t) bind(c)
      import
      character(kind=c_char, len=*), intent(in) :: s
      character(kind=c_char, len=*), intent(in), optional :: t
    end subroutine
    subroutine alloc(a) bind(c)
      import
      integer(c_int), allocatable, intent(inout) :: a(:)
    end subroutine
    subroutine renew(a) bind(c, name='alloc')
      import
      integer(c_int), allocatable, intent(out) :: a(:)
    end subroutine
    subroutine texts(t, n) bind(c)
      import
      integer(c_int), value :: n
      character(kind=c_char, len=*), intent(in) :: t(2, *)
    end subroutine
    subroutine back() bind(c)
    end subroutine
  end interface
contains
  subroutine tight(a, b, t, n) bind(c)               ! C passes arrays with gaps
    integer(c_int), intent(inout), contiguous :: a(:)
    integer(c_int), intent(in), contiguous, optional :: b(..)
    integer(c_int), value :: n
    character(kind=c_char, len=*), intent(inout) :: t(n)
    print *, is_contiguous(a), a, len(t), t, present(b)
    a = 10*a
    t(2) = 'new'
    call pass_on(a)
  end subroutine
  subroutine pass_on(a)                              ! the type is still that of the first caller
    type(*), intent(in) :: a(:)
    call show(a)
  end subroutine
  subroutine from_c(s, a) bind(c)
    character(kind=c_char, len=*), intent(in) :: s
    integer(c_int), intent(inout) :: a(:)
    print *, '[', s, ']', len(s), lbound(a), ubound(a), a
    a = a + 1
  end subroutine
end module
program p
  use m
  real(c_double) :: x(3:5, 2:7)
  integer(c_int), allocatable :: k(:)
  integer(c_int) :: j(4) = [1, 2, 3, 4]
  complex(c_double) :: z
  character(kind=c_char, len=4) :: names(3) = ['one ', 'two ', 'four']
  logical(c_bool) :: l
  type(c_ptr) :: q
  type, bind(c) :: t
    integer(c_int) :: i
  end type
  type(t) :: v(2)
  x = 1
  call show(x)
  call show(j(1:4:2))
  call show(z)
  call show(l)
  call show(q)
  call show(v)
  call show('abc')
  call shape2(x(:, 3:7:2), 1)
  call shape2(n=2)
  call text('hello', 'you')
  call text('hello')
  allocate (k(-1:2))
  k = 5
  call alloc(k)
  print *, lbound(k), ubound(k), k
  call renew(k)
  print *, allocated(k)
  call texts(names, 3)
  call pass_on([1.0_c_double, 2.0_c_double])
  call back()
end program
