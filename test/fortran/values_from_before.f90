! Operands, arguments and targets have the value from before the statement, and expressions the precision of their operands
module submodules_and_names
  implicit none
  interface
    module subroutine show(k)
      integer, intent(in) :: k
    end subroutine show
  end interface
  integer, allocatable :: pool(:)
  integer :: calls = 0
end module submodules_and_names
submodule (submodules_and_names) numbers
contains
  module subroutine show(k)
    integer, intent(in) :: k
    print *, 'submodule', k
  end subroutine show
end submodule numbers
module numbers
  implicit none
contains
  subroutine show(k)
    integer, intent(in) :: k
    print *, 'module', k
  end subroutine show
end module numbers
program values_from_before
  use submodules_and_names, only: show_of_submodule => show, pool, calls
  use numbers, only: show
  implicit none
  type :: pair
    integer :: a = 5
    integer, allocatable :: b(:)
  end type pair
  type :: number
    integer :: a = 5
  end type number
  type(pair) :: old, new
  type(number) :: sum
  complex :: z
  complex(8) :: w
  integer :: i(4), k, m
  real(8) :: d
  character(6) :: text
  character(:), pointer :: name
  integer, pointer :: p(:), q
  integer, target :: t(3) = [1, 2, 3], u(3) = [4, 5, 6]
  class(*), allocatable :: anything
  integer, parameter :: small = iachar(achar(163), kind=1)
  z = (0.75, 0.5)
  k = 4*z
  d = z*3
  w = z/3.0
  m = conjg(z)*(0.0, 4.0)
  print *, k, d, w, m
  i = [2, 3, 4, 1]
  i(i) = [10, 20, 30, 40]
  print *, i
  text = 'abc'
  call change(trim(text), trim(text))
  call show(1)
  call show_of_submodule(2)
  allocate (old%b(3))
  old%b = [7, 8, 9]
  allocate (pool(2))
  call move_alloc(old%b, new%b)
  print *, allocated(old%b), new%b
  p => t
  associate (x => p)
    p => u
    print *, x, p
  end associate
  nullify (name)
  k = 3
  sum%a = 6
  do concurrent (m = 1:2) local_init(k, sum)
    k = k + m
    sum%a = sum%a + k
    t(m) = sum%a
  end do
  print *, k, t(:2), sum%a
  print *, extends_type_of(anything, old), extends_type_of(old, anything), small
  q => u(2)
  print *, first(null(q)), first(q)
  print *, size_of((made())), calls
contains
  subroutine change(a, b)
    character(*), intent(in) :: a, b
    text = 'xyz'
    print *, a, len(a), b, len(b)
  end subroutine change
  integer function first(a)
    integer, pointer, intent(in) :: a
    first = -1
    if (associated(a)) first = a
  end function first
  function made()
    integer, allocatable :: made(:)
    calls = calls + 1
    made = [1, 2, 3]
  end function made
  integer function size_of(a)
    integer, intent(in) :: a(..)
    size_of = size(a)
  end function size_of
end program values_from_before
