! Entries of procedures with internal procedures and statement functions. Calls that never happen need no procedure
module m
  integer :: calls = 0
contains
  function f(x) result(r)
    real :: x, r, s, y(3)
    integer :: i, j, e, n = 9
    f1(j) = j + n

    r = twice(x)
    call add(1)
    return
  entry g(i, x) result(s)
    s = twice(x) + f1(3)
    call add(2)
    return
  entry h(j) result(e)
    y = 2
    e = j + int(sum(y))

    call add(e)
  contains
    real function twice(a)
      real :: a
      integer, save :: n = 0
      n = n + 1
      twice = 2*a + n
    end function
    subroutine add(k)
      integer :: k
      calls = calls + k
      if (k == 1) r = r + 100
      if (k == 2) s = s + i
    end subroutine
  end function
end module
program t
  use m
  if (.false.) call nobody()
  if (kind(1.0) == 8) call nobody2()
  print *, f(1.5), g(4, 2.5), h(7), calls, f(1.)
end program
