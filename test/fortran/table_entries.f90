!$fo language(gnu)
! External procedures and those with bind(c) as procedures of a type, and new bounds for class pointers
module shapes
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  type :: shape
    integer :: n = 7
  contains
    procedure :: mix => shape_mix
    procedure, nopass :: add => add_integers
    procedure, nopass :: known => add_known
  end type shape
  type, extends(shape) :: square
    integer :: side = 2
  contains
    procedure :: mix => square_mix
  end type square
  interface
    function shape_mix(a, i, x, word, flag, extra) result(r)
      import :: shape
      class(shape), intent(in) :: a
      integer, intent(in) :: i
      real(8), intent(in) :: x
      character(len=*), intent(in) :: word
      logical, value :: flag
      integer, intent(in), optional :: extra
      real(8) :: r
    end function shape_mix
  end interface
contains
  function add_integers(i, j) bind(c) result(k)
    integer(c_int), intent(in) :: i, j
    integer(c_int) :: k
    k = i + 10*j
  end function add_integers
  function add_known(i, j) result(k)
    integer, intent(in) :: i, j
    integer :: k
    k = i - j
  end function add_known
  function square_mix(a, i, x, word, flag, extra) result(r)
    class(square), intent(in) :: a
    integer, intent(in) :: i
    real(8), intent(in) :: x
    character(len=*), intent(in) :: word
    logical, value :: flag
    integer, intent(in), optional :: extra
    real(8) :: r
    r = a%side*i + x
    if (flag) r = r + len(word)
    if (present(extra)) r = -r
  end function square_mix
end module shapes

function shape_mix(a, i, x, word, flag, extra) result(r)
  use shapes, only: shape
  implicit none
  class(shape), intent(in) :: a
  integer, intent(in) :: i
  real(8), intent(in) :: x
  character(len=*), intent(in) :: word
  logical, value :: flag
  integer, intent(in), optional :: extra
  real(8) :: r
  r = a%n + 100*i + x
  if (flag) r = r + 1000*len(word)
  if (present(extra)) r = r + 10000*extra
end function shape_mix

program table_entries
  use shapes
  implicit none
  type(shape), target :: one
  type(square), target :: two, row(6)
  class(shape), pointer :: p, grid(:, :)
  class(*), pointer :: any_grid(:, :)
  integer :: i
  print *, one%mix(1, 0.5d0, 'abc', .true.), one%mix(2, 0.25d0, 'ab', .false., 3)
  p => one
  print *, p%mix(1, 0.5d0, 'abc', .true.), p%mix(2, 0.25d0, 'ab', .false., 3)
  print *, p%add(1, 2), p%known(1, 2), one%add(3, 4)
  p => two
  print *, p%mix(1, 0.5d0, 'abc', .true.), p%mix(2, 0.25d0, 'ab', .false., 3)
  print *, p%add(5, 6), p%known(5, 6)
  do i = 1, 6
    row(i)%n = i
    row(i)%side = 10*i
  end do
  grid(0:1, 2:4) => row
  print *, lbound(grid), ubound(grid), grid(1, 2)%n, grid(0, 4)%n
  print *, grid(1, 4)%mix(1, 0.0d0, '', .true.), same_type_as(grid, two)
  grid(1:1, 1:3) => row(2::2)
  print *, grid(1, :)%n
  any_grid(1:3, 1:2) => row
  select type (any_grid)
  type is (square)
    print *, shape_of(any_grid), any_grid(:, 2)%side
  end select
contains
  function shape_of(a) result(s)
    type(square), intent(in) :: a(:, :)
    integer :: s(2)
    s = [size(a, 1), size(a, 2)]
  end function shape_of
end program table_entries
