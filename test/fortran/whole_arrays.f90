! All elements of arrays without gaps are visited in one loop. Arrays with gaps, sections and other shapes among them are not
module whole
  implicit none
  type :: picture
    integer, allocatable :: dots(:, :)
    integer :: frame(2, 3)
  end type picture
contains
  subroutine show(name, a)
    character(len=*), intent(in) :: name
    integer, intent(in) :: a(:, :)
    print "(a, 2i3, *(i7))", name, shape(a), a
  end subroutine show

  subroutine by_shape(n, m, a, b, c, d)
    integer, intent(in) :: n, m
    integer, intent(inout) :: a(n, m)
    integer, intent(in) :: b(:, :)
    integer, contiguous, intent(in) :: c(:, :), d(0:, 2:)
    integer :: k
    a = c + d
    call show('contiguous', a)
    a = a - b                                        ! b can have gaps
    call show('assumed shape', a)
    a = merge(tsource=a, fsource=-c, mask=d > 21) + transpose(reshape([(k, k=1, 6)], [3, 2]))
    call show('merge', a)
    a = max(abs(a), 30, d)*2
    call show('elemental', a)
  end subroutine by_shape

  elemental integer function square(x)
    integer, intent(in) :: x
    square = x*x
  end function square
end module whole

program whole_arrays
  use whole
  implicit none
  type(picture) :: p, several(3)
  integer, allocatable :: a(:, :), cube(:, :, :), none(:, :)
  integer, target :: wide(5, 7)
  integer, pointer :: gaps(:, :)
  integer, pointer, contiguous :: dense(:, :)
  real, allocatable :: r(:, :), s(:, :)
  integer :: i, j, k
  allocate (a(2, 3), cube(0:3, 2:4, -1:1), none(4, 0))
  do j = 1, 3
    do i = 1, 2
      a(i, j) = 10*i + j
    end do
  end do
  wide = reshape([(i, i=1, 35)], [5, 7])
  gaps => wide(2:5:3, 1:5:2)
  dense => wide(:, 2:4)
  p%frame = 7
  p%dots = a                                         ! gets its shape
  p%dots = p%dots*p%frame + a
  call show('components', p%dots)
  call by_shape(2, 3, p%dots, gaps, p%frame, a)
  gaps = a
  call show('pointer', wide)
  dense = -dense
  call show('dense', wide)
  a = gaps + a
  call show('from pointer', a)
  a(:, :) = a + p%frame
  call show('section', a)
  a = square(a)
  call show('function', a)
  a = 0
  call show('zero', a)
  cube = 1
  cube(1:2, 3, :) = 5
  cube = cube*2 + 1
  print *, shape(cube), lbound(cube), sum(cube), cube(2, 3, 1), cube(3, 4, 1)
  none = none + 1
  none = 3
  print *, shape(none), sum(none)
  do k = 1, 3
    several(k)%frame = k
    several(k)%dots = several(k)%frame + a
  end do
  several%frame(2, 2) = 9
  do k = 1, 3
    call show('several', several(k)%frame)
    call show('several', several(k)%dots)
  end do
  allocate (r(3, 2))
  r = 0.5
  s = r + reshape([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  r = s*r - 0.25
  print "(6f8.4)", r, s
  a = reshape([1, 2, 3, 4], [2, 2])                  ! a new shape
  a = a + a
  call show('new shape', a)
  r = sqrt(real(a, kind=kind(1.0)))
  print "(4f8.4)", r
end program whole_arrays
