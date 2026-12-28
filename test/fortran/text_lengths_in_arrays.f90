! Array constructors of texts whose length is known only when the program runs
program p
  implicit none
  character(:), allocatable :: a, b
  character(:), allocatable :: list(:)
  integer :: n, i
  a = 'abc'
  b = 'xyz'
  n = 4
  list = [a, b]
  print *, len(list), '|', list, '|'
  print *, [character(n) :: a, 'pq', b//'12'], '|'
  print *, len([character(n - 4) :: a]), len([a(1:2), b(2:3)])
  print *, [(f(i), i = 1, 3)], calls()
  list = [character(n) :: list, 'last']
  print *, len(list), size(list), '|', list, '|'
contains
  function f(i) result(t)
    integer, intent(in) :: i
    character(n) :: t
    t = repeat(achar(96 + i), i)
  end function
  integer function calls()
    calls = 1
  end function
end program
