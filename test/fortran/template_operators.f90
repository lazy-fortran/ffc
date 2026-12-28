!$fo language(lfortran)
! In a template an operator that it defines for a deferred type comes before that of the language, and an operator given for a deferred
! procedure can be passed on as a procedure. Written with braces, as LFortran has it
module rings
  implicit none
  template ring {t, plus, negate}
    deferred type :: t
    deferred interface
      function plus(x, y) result(z)
        type(t), intent(in) :: x, y
        type(t) :: z
      end function
      function negate(x) result(z)
        type(t), intent(in) :: x
        type(t) :: z
      end function
    end interface
    interface operator(-)
      procedure :: minus
    end interface
  contains
    function minus(x, y) result(z)
      type(t), intent(in) :: x, y
      type(t) :: z
      z = plus(x, negate(y))
    end function

    function difference(x, y, z) result(r)
      type(t), intent(in) :: x, y, z
      type(t) :: r
      integer :: i
      r = x - y - z
      do i = 10 - 3, 6 - 1, -1                       ! no deferred type
        r = applied(plus, r, r)
      end do
    end function

    function applied(f, x, y) result(z)
      procedure(plus) :: f
      type(t), intent(in) :: x, y
      type(t) :: z
      z = f(x, y)
    end function
  end template

  template setter {put}
    deferred interface
      subroutine put(x, y)
        integer, intent(out) :: x
        real, intent(in) :: y
      end subroutine
    end interface
  contains
    subroutine set(x, y)
      integer, intent(out) :: x
      real, intent(in) :: y
      call put(x, y)
    end subroutine
  end template
end module

program template_operators
  use rings
  implicit none
  instantiate ring {integer, operator(+), operator(-)}, only: d => difference
  instantiate ring {integer, multiply, twice}, only: e => difference
  instantiate setter {assignment(=)}
  print *, d(100, 10, 1)
  integer :: k                                       ! LFortran has declarations between statements
  print *, e(2, 1, 1)
  call set(k, 3.7)
  print *, k
contains
  integer function multiply(x, y)
    integer, intent(in) :: x, y
    multiply = mod(x*y, 1000)
  end function

  integer function twice(x)
    integer, intent(in) :: x
    twice = 2*x
  end function
end program
