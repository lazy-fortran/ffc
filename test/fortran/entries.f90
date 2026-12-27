! Entry statements: other arguments, results that share their memory, texts and arrays
module counters
  implicit none
  integer :: total = 0
contains
  subroutine add(n)
    integer, intent(in) :: n
    integer :: k
    total = total + n
    return
    entry add_twice(n, k)
    total = total + 2*n
    k = total
    return
    entry reset()
    total = 0
  end subroutine add
  function area(r) result(a)
    real :: r, a, b, side
    a = 3*r**2
    return
    entry square(side) result(b)
    b = side**2
  end function area
end module counters
integer function first(i)
  integer :: i, second, third, j
  first = i
  return
  entry second(i, j)
  second = i*j
  return
  entry third(j)
  third = -j
end function first
subroutine show(a, n)
  integer :: n, m
  real :: a(n), b(m, 2)
  character(len=*) :: text
  print *, sum(a), size(a)
  return
  entry show_table(b, m)
  print *, b(m, 2), size(b)
  return
  entry show_text(text, n)
  print *, text(1:n), len(text)
end subroutine show
program entries
  use counters
  implicit none
  integer, external :: first, second, third
  integer :: k
  call add(3)
  call add_twice(4, k)
  print *, total, k
  call reset
  print *, total, area(2.0), square(3.0)
  print *, first(7), second(3, 4), third(5)
  call show([1.0, 2.0, 3.0], 3)
  call show_table(reshape([1.0, 2.0, 3.0, 4.0], [2, 2]), 2)
  call show_text('hello', 3)
end program entries
