! Values that come in registers or on the stack, by the rules of the processor: more of them than there are registers, of all sizes, and
! structures of a few reals, of 16 bytes and of more
module register_types
  use, intrinsic :: iso_c_binding
  implicit none
  type, bind(c) :: two_floats
    real(c_float) :: x, y
  end type two_floats
  type, bind(c) :: three_floats
    real(c_float) :: x(3)
  end type three_floats
  type, bind(c) :: c_double_pair
    real(c_double) :: x, y
  end type c_double_pair
  type, bind(c) :: four_doubles
    type(c_double_pair) :: a, b
  end type four_doubles
  type, bind(c) :: mixed
    real(c_float) :: x
    integer(c_int) :: i
    real(c_double) :: y
  end type mixed
  type, bind(c) :: large
    integer(c_long) :: i(3)
    real(c_float) :: x
  end type large
  type, bind(c) :: small
    integer(c_int8_t) :: a, b, c
  end type small
end module register_types

module register_calls
  use register_types
  implicit none
  abstract interface
    function many(a, b, c, d, e, f, g, h, i, j, k, l, m) bind(c) result(r)
      import
      integer(c_int), value :: a, b, c, d, e, f, g, h, k
      integer(c_int8_t), value :: i
      integer(c_int16_t), value :: j, l
      integer(c_long), value :: m
      integer(c_long) :: r
    end function many
    function reals(a, b, c, d, e, f, g, h, i, j, k, n) bind(c) result(r)
      import
      real(c_float), value :: a, c, e, g, i, k
      real(c_double), value :: b, d, f, h, j
      integer(c_int), value :: n
      real(c_double) :: r
    end function reals
    function groups(a, b, c, d, e, f, n) bind(c) result(r)
      import
      type(two_floats), value :: a
      type(three_floats), value :: b, e
      type(four_doubles), value :: c
      type(mixed), value :: d
      type(large), value :: f
      integer(c_int8_t), value :: n
      type(three_floats) :: r
    end function groups
    function whole(a, s, b, m, t, c) bind(c) result(r)
      import
      integer(c_long), value :: a, b, c
      type(small), value :: s, t
      type(mixed), value :: m
      type(large) :: r
    end function whole
    function quadruple(a, z, w) bind(c) result(r)
      import
      type(four_doubles), value :: a
      complex(c_float_complex), value :: z
      complex(c_double_complex), value :: w
      type(four_doubles) :: r
    end function quadruple
    function pair_of(i, z) bind(c) result(r)
      import
      integer(c_int8_t), value :: i
      complex(c_float_complex), value :: z
      type(two_floats) :: r
    end function pair_of
    function letters(a, b, c, d, e, f, g, h, i, j, k) bind(c) result(r)
      import
      character(kind=c_char), value :: a, b, c, d, e, f, g, h, i, j, k
      integer(c_int16_t) :: r
    end function letters
  end interface
  procedure(many), bind(c) :: many_in_c
  procedure(reals), bind(c) :: reals_in_c
  procedure(groups), bind(c) :: groups_in_c
  procedure(whole), bind(c) :: whole_in_c
  procedure(quadruple), bind(c) :: quadruple_in_c
  procedure(pair_of), bind(c) :: pair_in_c
  procedure(letters), bind(c) :: letters_in_c
  interface
    subroutine call_all(f1, f2, f3, f4, f5, f6, f7) bind(c)
      import
      type(c_funptr), value :: f1, f2, f3, f4, f5, f6, f7
    end subroutine call_all
  end interface

contains

  function my_many(a, b, c, d, e, f, g, h, i, j, k, l, m) bind(c) result(r)
    integer(c_int), value :: a, b, c, d, e, f, g, h, k
    integer(c_int8_t), value :: i
    integer(c_int16_t), value :: j, l
    integer(c_long), value :: m
    integer(c_long) :: r
    r = a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k + 12*l + 13*m
  end function my_many

  function my_reals(a, b, c, d, e, f, g, h, i, j, k, n) bind(c) result(r)
    real(c_float), value :: a, c, e, g, i, k
    real(c_double), value :: b, d, f, h, j
    integer(c_int), value :: n
    real(c_double) :: r
    r = a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k + 12*n
  end function my_reals

  function my_groups(a, b, c, d, e, f, n) bind(c) result(r)
    type(two_floats), value :: a
    type(three_floats), value :: b, e
    type(four_doubles), value :: c
    type(mixed), value :: d
    type(large), value :: f
    integer(c_int8_t), value :: n
    type(three_floats) :: r
    r%x = [a%x + 10*a%y + sum(b%x), real(c%a%x + c%b%y + d%y) + d%i, e%x(1) + 3*e%x(3) + f%i(3) + f%x + n]
    f%i = 0
  end function my_groups

  function my_whole(a, s, b, m, t, c) bind(c) result(r)
    integer(c_long), value :: a, b, c
    type(small), value :: s, t
    type(mixed), value :: m
    type(large) :: r
    r = large([a + s%a, b + s%c + m%i, c + t%b], m%x)
  end function my_whole

  function my_quadruple(a, z, w) bind(c) result(r)
    type(four_doubles), value :: a
    complex(c_float_complex), value :: z
    complex(c_double_complex), value :: w
    type(four_doubles) :: r
    r = four_doubles(c_double_pair(a%b%y, real(z)), c_double_pair(aimag(w), a%a%x + aimag(z)))
  end function my_quadruple

  function my_pair(i, z) bind(c) result(r)
    integer(c_int8_t), value :: i
    complex(c_float_complex), value :: z
    type(two_floats) :: r
    r = two_floats(aimag(z), real(z) + i)
  end function my_pair

  function my_letters(a, b, c, d, e, f, g, h, i, j, k) bind(c) result(r)
    character(kind=c_char), value :: a, b, c, d, e, f, g, h, i, j, k
    integer(c_int16_t) :: r
    r = -int(ichar(a) + ichar(b) + ichar(c) + ichar(d) + ichar(e) + ichar(f) + ichar(g) + ichar(h) + 2*ichar(i) + 3*ichar(j) + &
             5*ichar(k), c_int16_t)
  end function my_letters
end module register_calls

program registers
  use register_calls
  implicit none
  type(three_floats) :: t
  type(large) :: l
  type(four_doubles) :: q
  type(two_floats) :: p
  type(large) :: kept
  print *, many_in_c(1, 2, 3, 4, 5, 6, 7, 8, -9_c_int8_t, 10_c_int16_t, 11, -12_c_int16_t, 13_c_long)
  print *, reals_in_c(1.0, 2d0, 3.0, 4d0, 5.0, 6d0, 7.0, 8d0, 9.0, 10d0, 11.0, 12)
  kept = large([7, 8, 9], 1.5)
  t = groups_in_c(two_floats(1.0, 2.0), three_floats([3.0, 4.0, 5.0]), &
                  four_doubles(c_double_pair(1d0, 2d0), c_double_pair(3d0, 4d0)), mixed(1.5, 6, 2.5d0), three_floats([7.0, 8.0, 9.0]), kept, -3_c_int8_t)
  print *, t%x, kept%i
  l = whole_in_c(1_c_long, small(2_1, 3_1, 4_1), 5_c_long, mixed(0.5, 6, 7d0), small(-8_1, -9_1, -10_1), 11_c_long)
  print *, l%i, l%x
  q = quadruple_in_c(four_doubles(c_double_pair(1d0, 2d0), c_double_pair(3d0, 4d0)), (5.0, 6.0), (7d0, 8d0))
  print *, q%a%x, q%a%y, q%b%x, q%b%y
  p = pair_in_c(-4_c_int8_t, (1.5, 2.5))
  print *, p%x, p%y
  print *, letters_in_c('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k')
  call call_all(c_funloc(my_many), c_funloc(my_reals), c_funloc(my_groups), c_funloc(my_whole), c_funloc(my_quadruple), &
                c_funloc(my_pair), c_funloc(my_letters))
end program registers
