!> What several object files have to agree on: tables of types, pointers to procedures, common blocks and module variables
module shared_types
  implicit none
  type, abstract :: shape
    character(len=:), allocatable :: name
  contains
    procedure(area_of), deferred :: area
  end type shape
  abstract interface
    real function area_of(this)
      import :: shape
      class(shape), intent(in) :: this
    end function area_of
  end interface
  type, extends(shape) :: square
    real :: side = 2
    procedure(add_two), nopass, pointer :: next => add_two
    integer, pointer :: chosen => null()
  contains
    procedure :: area => square_area
    final :: end_square
  end type square
  type :: grid(k, n)
    integer, kind :: k = 4
    integer, len :: n = 2
    real(k) :: values(n)
  end type grid
  integer :: ended = 0
  integer, target :: numbers(3) = [1, 2, 3]
  integer :: first(4), second(2)
  equivalence (first(3), second(1))
  interface
    module subroutine show(this)
      class(shape), intent(in) :: this
    end subroutine show
  end interface
contains
  integer function add_two(n)
    integer, intent(in) :: n
    add_two = n + 2
  end function add_two
  real function square_area(this)
    class(square), intent(in) :: this
    square_area = this%side**2
  end function square_area
  subroutine end_square(this)
    type(square), intent(inout) :: this
    if (this%side > 0) ended = ended + 1
  end subroutine end_square
  logical function has_default(this)
    type(square), intent(in) :: this
    has_default = associated(this%next, add_two)
  end function has_default
end module shared_types
