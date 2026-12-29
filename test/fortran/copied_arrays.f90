! Copies of arrays at once and one by one: gaps, order, overlap, and how many elements
program copied_arrays
  use, intrinsic :: iso_fortran_env, only: int8, int16, int64, real64
  implicit none
  integer(int8) :: b(40), c(40)
  integer(int16) :: s(4, 12), t(4, 12)
  integer :: a(24), d(24), i, n, cube(9, 3, 2), other(9, 3, 2)
  integer(int64) :: wide(10)
  real(real64) :: x(20), y(20)
  logical :: l(9), m(9)
  integer, target :: memory(30)
  integer, pointer :: p(:), q(:)
  type :: pair
    integer :: first, second
  end type pair
  type(pair) :: pairs(12)
  type :: holder
    integer(int8), allocatable :: dst(:, :), src(:, :)
    integer :: vals(10)
  end type holder
  type(holder), target :: h

  a = [(i, i = 1, 24)]
  do n = -1, 24, 5                                   ! also none, and fewer than 8
    d = 0
    d(1:n) = a(1:n)
    print '(24i3)', d
  end do
  d = 0
  d(1:20) = a(20:1:-1)
  print '(24i3)', d
  d = 0
  d(24:5:-1) = a(1:20)
  print '(24i3)', d
  d(1:24:2) = a(1:12)
  print '(24i3)', d
  d(1:12) = a(1:24:2)
  print '(24i3)', d
  a(2:21) = a(1:20)                                  ! overlap in both directions
  print '(24i3)', a
  a(1:20) = a(3:22)
  print '(24i3)', a
  a(:12) = a(12:1:-1)
  print '(24i3)', a

  b = [(int(i, int8), i = 1, 40)]
  c = 0_int8
  c(3:35) = b(5:37)
  print '(20i4)', c
  wide = a(1:10)                                     ! other kinds are converted
  print '(10i5)', wide
  x = [(0.5_real64*i, i = 1, 20)]
  y = 0
  y(2:19) = x(1:18)
  print '(10f6.1)', y
  l = [(mod(i, 3) == 0, i = 1, 9)]
  m = l
  print *, m

  s = reshape([(int(i, int16), i = 1, 48)], [4, 12])
  t = 0_int16
  t(:, 2:11) = s(:, 3:12)
  print '(12i4)', t
  t = 0_int16
  t(2:3, :) = s(1:2, :)
  print '(12i4)', t
  do n = 0, 4                                        ! all at once, also none
    t = 0_int16
    t(:, 3:2 + n) = s(:, 1:n)
    t(5 - n:4, :1) = s(1:n, 12:)
    print '(12i4)', t
  end do
  t = 0_int16
  t(:, 12:1:-1) = s
  t(:, 3:2) = s(:, 5:4)
  print '(12i4)', t
  t = s
  t(:, 2:12) = t(:, 1:11)                            ! overlap
  t(:, 1:6) = t(:, 6:1:-1)
  print '(12i4)', t
  t(4:1:-1, :) = s
  print '(12i4)', t
  cube = reshape([(i, i = 1, 54)], [9, 3, 2])
  other = 0
  other(:, 2:3, :) = cube(:, 1:2, :)
  print '(18i3)', other
  other(:, :, 1) = cube(:, :, 2)
  other(:, 1, :) = cube(:, 3, :)
  print '(18i3)', other
  other = cube
  print '(18i3)', other
  other = 0
  other(1:8, 3:1:-1, 2) = cube(2:9, :, 1)
  print '(18i3)', other

  memory = [(i, i = 1, 30)]
  p => memory(1:20)
  q => memory(2:30:2)
  p(1:12) = q(1:12)
  print '(15i3)', memory
  pairs%first = [(i, i = 1, 12)]
  pairs%second = pairs%first
  a(1:12) = pairs%second
  print '(12i3)', a(1:12), pairs%first
  call explicit(9, b(1:9), c(1:9))
  print '(9i4)', c(1:9)

  ! Disjoint components (also via associate) copy without temporary; pointer component may alias
  allocate(h%dst(4, 6), h%src(4, 6))
  h%dst = 0_int8
  h%src = reshape([(int(i, int8), i = 1, 24)], [4, 6])
  associate (tex => h%src)
    h%dst(:, 2:5) = tex(:, 1:4)
  end associate
  print '(12i4)', h%dst
  h%vals = [(i, i = 1, 10)]
  h%vals(2:8) = h%vals(1:7)
  print '(10i3)', h%vals
  h%vals = [(i, i = 1, 10)]
  p => h%vals
  h%vals(2:8) = p(1:7)
  print '(10i3)', h%vals
contains
  subroutine explicit(k, from, to)
    integer, intent(in) :: k
    integer(int8), intent(in) :: from(k)
    integer(int8), intent(out) :: to(k)
    to = from
  end subroutine explicit
end program copied_arrays
