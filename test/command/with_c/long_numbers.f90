module m
  use iso_c_binding
  implicit none
  integer, parameter :: ld = c_long_double
  type, bind(c) :: pair
    integer(c_int) :: i
    real(ld) :: x
  end type
  type, bind(c) :: single
    real(ld) :: x
  end type
  interface
    real(ld) function half(i, x, d, y) bind(c)
      import
      integer(c_int), value :: i
      real(ld), value :: x, y
      real(c_double), value :: d
    end function
    complex(ld) function turn(z) bind(c)
      import
      complex(ld), value :: z
    end function
    type(pair) function next(p, x) bind(c)
      import
      type(pair), value :: p
      real(ld), value :: x
    end function
    type(single) function one(s) bind(c)
      import
      type(single), value :: s
    end function
    integer(c_signed_char) function low(i) bind(c)
      import
      integer(c_int), value :: i
    end function
    integer(c_short) function cut(i) bind(c)
      import
      integer(c_int), value :: i
    end function
    real(ld) function many(a, b, c, d, e, f, g, x) bind(c)
      import
      integer(c_int), value :: a, b, c, d, e, f, g
      real(ld), value :: x
    end function
    subroutine back() bind(c)
    end subroutine
  end interface
contains
  real(ld) function f_half(i, x, d, y) bind(c)
    integer(c_int), value :: i
    real(ld), value :: x, y
    real(c_double), value :: d
    print *, i, x == 1 + epsilon(x), d, y
    f_half = x/2
  end function
  complex(ld) function f_turn(z) bind(c)
    complex(ld), value :: z
    f_turn = z*(0, 1)
  end function
  type(single) function f_one(s) bind(c)
    type(single), value :: s
    f_one%x = s%x + 1
  end function
  real(ld) function f_many(a, b, c, d, e, f, g, x) bind(c)
    integer(c_int), value :: a, b, c, d, e, f, g
    real(ld), value :: x
    f_many = x + g
  end function
end module
program p
  use m
  type(pair) :: q
  type(single) :: s
  integer :: i
  print *, half(3, 1 + epsilon(1.0_ld), 2.5_c_double, 4.0_ld)*2 == 1 + epsilon(1.0_ld)
  print *, turn((1.0_ld, 2.0_ld))
  q = next(pair(4, 0.5_ld), 2.0_ld)
  print *, q%i, q%x
  s = one(single(2.5_ld))
  print *, s%x
  i = low(-3) + 256                                  ! C fills one byte of the register
  print *, i, low(200), cut(-5) + 65536, cut(40000)
  print *, many(1, 2, 3, 4, 5, 6, 7, 0.25_ld)
  call back()
end program
