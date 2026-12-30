! modulo has the sign of its second argument, for each kind, for constants and for numbers that are read
program modulo_signs
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64
  implicit none
  integer, parameter :: small(8) = [-7, -6, -3, -1, 1, 3, 6, 7]
  integer :: i, k, calls
  integer(int8) :: a1, p1
  integer(int16) :: a2, p2
  integer(int64) :: a8, p8
  integer :: many(9)
  character(len=40) :: text
  calls = 0
  do i = 1, 8
    print '(8i4)', (modulo(small(i), small(k)), k = 1, 8)
  end do
  print '(9i4)', (modulo(i, 5), modulo(i, -5), modulo(i, 8), i = -4, 4)
  text = '-128 100 -128 -3 -32768 32767'
  read (text, *) a1, p1, i, k, a2, p2
  print '(*(g0, 1x))', modulo(a1, p1), modulo(a1, int(k, int8)), modulo(a2, p2), modulo(p2, a2)
  text = '-9223372036854775807 9223372036854775807'
  read (text, *) a8, p8
  print '(*(g0, 1x))', modulo(a8, p8), modulo(p8, a8 + 1), modulo(a8, 1000_int64), modulo(p8, -1000_int64)
  text = '-2147483647 2147483647'
  read (text, *) i, k
  print '(*(g0, 1x))', modulo(i, k), modulo(k, i + 1), modulo(i, 2147483646), modulo(k, 65536)
  many = [(i, i = -4, 4)]
  print '(9i4)', modulo(many, 3), modulo(3, many - 5)
  print '(2i4)', modulo(next(), 4), calls
contains
  integer function next()
    calls = calls + 1
    next = -calls
  end function next
end program modulo_signs
