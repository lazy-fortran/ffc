!$fo language(2028)
! Templates as in the draft of Fortran 2028: names of a template mean what they mean where it stands, the same arguments give the same
! instance, and an operator can stand for a deferred procedure.
module lists
  implicit none
  integer :: calls = 0

  requirement adds {t, f}
    deferred type :: t
    deferred interface
      elemental function f(x, y) result(z)
        type(t), intent(in) :: x, y
        type(t) :: z
      end function
    end interface
  end requirement

  template sums(t, f, n)
    require :: adds {t, f=f}
    deferred integer, parameter :: n
    private
    public :: block_of, total
    type :: block_of
      type(t) :: part(n)
    end type
  contains
    function total(b) result(r)
      type(block_of), intent(in) :: b
      type(t) :: r
      integer :: i
      call count()
      r = b%part(1)
      do i = 2, n
        r = f(r, b%part(i))
      end do
    end function

    subroutine count()
      calls = calls + 1
    end subroutine
  end template

contains

  template subroutine swap(t)(x, y)
    deferred type :: t
    type(t), intent(inout) :: x, y
    type(t) :: h
    h = x
    x = y
    y = h
  end subroutine

  template recursive function fold(t, f)(a) result(r)
    require :: adds {t, f}
    type(t), intent(in) :: a(:)
    type(t) :: r
    r = a(1)
    if (size(a) > 1) r = f(a(1), fold(a(2:)))
  end function

  template function applied(f)(x) result(r)
    deferred interface
      real function f(x)
        real, intent(in) :: x
      end function
    end interface
    real, intent(in) :: x
    real :: r
    r = f(f(x))
  end function
end module

module pairs
  implicit none
  type :: pair
    integer :: a, b
  end type
  interface operator(+)
    procedure :: add
  end interface
contains
  elemental function add(x, y) result(z)
    type(pair), intent(in) :: x, y
    type(pair) :: z
    z = pair(x%a + y%a, x%b*y%b)
  end function
end module

program templates
  use lists
  use pairs
  implicit none
  integer :: calls_here = 7                          ! not the variable that the template counts in
  instantiate sums {integer, operator(+), 4}, only: four => block_of, sum_of_four => total
  instantiate sums {integer, operator(+), 4}, only: same_four => block_of
  instantiate sums {integer, larger, 3}, only: three => block_of, largest => total
  instantiate sums {pair, operator(+), n=2}
  instantiate :: swap_pairs => swap{pair}
  type(four) :: f
  type(same_four) :: g
  type(block_of) :: p
  type(pair) :: q(2)
  character(len=3) :: words(2)
  f = four([1, 2, 3, 4])
  g = f                                              ! the same instance, so the same type
  print *, sum_of_four(g), largest(three([5, 9, 2]))
  p%part = [pair(1, 2), pair(3, 4)]
  print *, total(p)
  q = p%part
  call swap_pairs(q(1), q(2))
  print *, q
  words = ['one', 'two']
  call swap{character(len=3)}(words(1), words(2))
  print *, words, calls, calls_here
  print *, fold{integer, larger}([3, 8, 5]), fold{pair, operator(+)}(q), fold{real, max}([1.5, 0.5])
  print *, applied{sqrt}(16.0), applied{shifted}(1.0)
contains
  elemental function larger(x, y) result(z)
    integer, intent(in) :: x, y
    integer :: z
    z = max(x, y)
  end function

  real function shifted(x)                           ! an internal procedure with a variable of the program
    real, intent(in) :: x
    shifted = x + calls_here
  end function
end program
