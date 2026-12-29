! Functions whose results are arrays of constant shape, in all the ways in which a program can use them
module small_results_m
  implicit none
  type pair
    integer :: a = 7
    real(8) :: b = 0.5d0
  end type pair
  type owner
    integer, allocatable :: list(:)
  end type owner
  type, abstract :: base
    integer :: k = 3
  contains
    procedure(rule), deferred :: corners
  end type base
  type, extends(base) :: square
  contains
    procedure :: corners => square_corners
  end type square
  type, extends(base) :: slanted
  contains
    procedure :: corners => slanted_corners
  end type slanted
  abstract interface
    function rule(self, x) result(r)
      import :: base
      class(base), intent(in) :: self
      integer, intent(in) :: x
      integer :: r(2, 2)
    end function rule
  end interface
contains
  function square_corners(self, x) result(r)
    class(square), intent(in) :: self
    integer, intent(in) :: x
    integer :: r(2, 2)
    r = reshape([x, x + self%k, 2*x, -x], [2, 2])
  end function square_corners
  function slanted_corners(self, x) result(r)
    class(slanted), intent(in) :: self
    integer, intent(in) :: x
    integer :: r(2, 2)
    r(:, 1) = [self%k, x]
    r(:, 2) = r(2:1:-1, 1)*10
  end function slanted_corners
  pure function between(lo, hi) result(area)
    real, intent(in) :: lo(2), hi(2)
    integer :: area(4)
    area = [ceiling(lo(1) - 0.5), ceiling(hi(1) - 0.5) - 1, ceiling(lo(2) - 0.5), ceiling(hi(2) - 0.5) - 1]
  end function between
  pure function shifted(n) result(r)                 ! other bounds than 1, which the caller does not see
    integer, intent(in) :: n
    integer(8) :: r(-1:1, 0:2)
    integer :: i, j
    do j = 0, 2
      do i = -1, 1
        r(i, j) = n*10*j + i
      end do
    end do
  end function shifted
  function nothing(n) result(r)
    integer, intent(in) :: n
    integer :: r(0)
    if (n > 100) print *, 'large'
  end function nothing
  function pairs(n) result(r)
    integer, intent(in) :: n
    type(pair) :: r(3)
    r(2)%a = n
    r(3)%b = n/4d0
  end function pairs
  function owners(n) result(r)
    integer, intent(in) :: n
    type(owner) :: r(2)
    integer :: i
    r(1)%list = [(i*i, i = 1, n)]
    r(2)%list = [n]
  end function owners
  function waves(z) result(r)
    complex, intent(in) :: z
    complex :: r(2)
    r = [z*z, conjg(z)]
  end function waves
  function signs(x) result(r)
    integer, intent(in) :: x(:)
    logical :: r(3)
    r = x(1:3) > 0
  end function signs
  function by_inner(n) result(r)                     ! an internal procedure writes the result
    integer, intent(in) :: n
    integer :: r(5)
    r = 0
    call fill(2)
    call fill(4)
  contains
    subroutine fill(k)
      integer, intent(in) :: k
      r(k) = r(k) + n*k
      r(5) = r(5) + 1
    end subroutine fill
  end function by_inner
  recursive function sums(n) result(r)
    integer, intent(in) :: n
    integer :: r(2)
    if (n == 0) then
      r = [0, 1]
      return
    end if
    r = sums(n - 1) + [n, 2]
    r = r(2:1:-1)
  end function sums
  function first_way(n) result(r)
    integer, intent(in) :: n
    integer :: r(2), s(2)
    r = [n, n + 1]
    return
    entry second_way(n) result(s)
    s = [-n, -n - 1]
  end function first_way
  function letters(c) result(r)
    character(*), intent(in) :: c
    character(3) :: r(2)
    r = [c(1:3), c(4:6)]
  end function letters
  function bound(a) result(r)
    integer, intent(in) :: a(:)
    integer :: r(2)
    r = [lbound(a, 1), ubound(a, 1)]
  end function bound
  subroutine show(name, a)
    character(*), intent(in) :: name
    integer, intent(in) :: a(:)
    print '(a, 20i6)', name, size(a), a
  end subroutine show
  subroutine show_plain(name, a, n)
    character(*), intent(in) :: name
    integer, intent(in) :: n, a(n)
    print '(a, 20i6)', name, a
  end subroutine show_plain
end module small_results_m

program small_results
  use small_results_m
  implicit none
  class(base), allocatable :: o
  procedure(between), pointer :: p
  integer :: i, a(4), t(4, 6), v(2)
  integer, allocatable :: grown(:)
  type(pair) :: q(3)
  type(owner) :: w(2)
  a = between([0.4, 1.6], [7.5, 9.51])
  call show('between', a)
  do i = 1, 6
    t(:, i) = between([real(i), 0.25*i], [2.0*i, 3.3*i])
  end do
  call show('columns', reshape(t(1:3, :), [18]))
  p => between
  call show('pointer', p([1.5, 2.5], [3.5, 4.5]) + p([0.0, 0.0], [1.0, 1.0]))
  call show_plain('packed', between([1.0, 2.0], [3.0, 4.0]), 4)
  print '(a, 9i5)', 'shifted', shifted(2)
  print '(a, 4i5)', 'bounds', lbound(shifted(1)), ubound(shifted(1))
  print '(a, 2i5)', 'dummy', bound(between([1.0, 2.0], [3.0, 4.0]))
  associate (s => shifted(1))
    print '(a, 5i5)', 'associate', s(3, 3), s(1, 1), shape(s), size(s)
  end associate
  call show('nothing', nothing(1))
  q = pairs(9)
  print '(a, 3i5, 3f8.3)', 'pairs', q%a, q%b
  w = owners(4)
  w = owners(3)
  print '(a, 6i5)', 'owners', size(w(1)%list), w(1)%list, w(2)%list
  print '(a, 4f8.3)', 'waves', waves((1.0, 2.0))
  print '(a, 3l3, i3)', 'signs', signs([1, -1, 5]), count(signs([1, -1, 5]))
  call show('inner', by_inner(3))
  call show('sums', sums(5))
  call show('entries', [first_way(4), second_way(5)])
  print '(5a)', 'letters ', letters('abcdef'), '|'
  allocate (square :: o)
  do i = 1, 2
    print '(a, 4i5)', 'corners', o%corners(i + 4)
    if (i == 1) then
      deallocate (o)
      allocate (slanted :: o)
    end if
  end do
  grown = between([1.0, 2.0], [3.0, 4.0])
  grown = [grown, sums(1), nothing(2)]
  call show('grown', grown)
  v = [1, 2]
  v = swap(v)                                        ! the result must not stand in v while the function reads it
  call show('swap', v)
  print '(a, 2i5)', 'reductions', sum(between([1.0, 2.0], [3.0, 4.0])), maxval(sums(3))
  a = merge(between([1.0, 2.0], [3.0, 4.0]), 0, [.true., .false., .true., .false.])
  call show('merge', a)
contains
  function swap(x) result(r)
    integer, intent(in) :: x(2)
    integer :: r(2)
    r(1) = x(2)
    r(2) = x(1)
  end function swap
end program small_results
