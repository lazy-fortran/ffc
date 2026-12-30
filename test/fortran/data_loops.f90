!$fo language(gnu)
! DATA with vectors as indices of several dimensions, and implied loops with many equal values, backwards, with steps and at the
! largest number of the index
program data_loops
  implicit none
  integer, parameter :: n = 400000
  integer :: m(3, 4), v(6), q(4, 20), last(3), i, j
  integer(kind=8) :: k
  integer(kind=16) :: w
  integer :: wide(4), first(2)
  real(kind=8) :: d(50)
  character(len=3) :: t(40)
  data m([1, 3], [2, 4]) /1, 2, 3, 4/, m(2, [3, 4]) /2*7/, m(:, 1:1) /3*5/
  data v([6, 1, 3]) /1, 2, 3/
  data (d(i), i = 50, 1, -1) /20*1.5d0, 2.5d0, 29*3.5d0/
  data (t(i), i = 1, 39, 2) /20*'ab'/, (t(i), i = 2, 40, 2) /18*'xyz', 'q', 'r'/
  data ((q(i, j), j = 1, 20), i = 1, 4) /30*1, 50*2/
  data (last(k - huge(k) + 3), k = huge(k) - 2, huge(k)) /1, 2, 3/
  data (wide((w*2_16**70)/2_16**70), w = 1, 3, 2), (wide(-w), w = -4, -2, 2) /1, 3, 4, 2/
  data ((first(i), i = 2, 1), j = 1, 100), (first(i), i = 1, 2) /8, 9/
  print *, m
  print *, v([1, 3, 6])
  print '(10f5.1)', d
  print *, t
  print *, q
  print *, last, wide, first
  call large()
  call large()
contains
  subroutine large()
    integer :: a(n), i
    real(kind=8) :: b(n)
    data (a(i), i = 1, n) /200000*3, 200000*4/
    data (b(i), i = 1, n, 2) /200000*1.5d0/
    print *, a(1), a(200000), a(200001), a(n), b(1), b(n - 1), sum(a)
    a(1) = a(1) + 1
  end subroutine large
end program data_loops
