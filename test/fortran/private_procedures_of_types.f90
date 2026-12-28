! gfortran lets each of them replace the private one of the other module. F2023 7.5.7.3: only one that the module can see
module first_module
  implicit none
  private
  public :: base, ask
  type :: base
  contains
    procedure, private :: hidden => base_hidden
    procedure :: seen => base_seen
    generic :: any => hidden
  end type base
contains
  integer function base_hidden(this)
    class(base), intent(in) :: this
    base_hidden = 1
  end function base_hidden
  integer function base_seen(this)
    class(base), intent(in) :: this
    base_seen = 2
  end function base_seen
  subroutine ask(x)
    class(base), intent(in) :: x
    print *, x%hidden(), x%seen(), x%any()
  end subroutine ask
end module first_module

module second_module
  use first_module
  implicit none
  type, extends(base) :: middle
  end type middle
  type, extends(middle) :: last
  contains
    procedure :: hidden => last_hidden
    procedure :: seen => last_seen
    generic :: any => hidden
  end type last
  type, extends(last) :: later
  contains
    procedure :: hidden => later_hidden
  end type later
contains
  integer function last_hidden(this, k)
    class(last), intent(in) :: this
    integer, intent(in) :: k
    last_hidden = 10*k
  end function last_hidden
  integer function last_seen(this)
    class(last), intent(in) :: this
    last_seen = 20
  end function last_seen
  integer function later_hidden(this, k)
    class(later), intent(in) :: this
    integer, intent(in) :: k
    later_hidden = 100*k
  end function later_hidden
end module second_module

program private_procedures_of_types
  use second_module
  implicit none
  class(last), allocatable :: x
  type(middle) :: m
  call ask(m)
  allocate (x)
  call ask(x)
  print *, x%hidden(3), x%any(4), x%any()
  deallocate (x)
  allocate (later :: x)
  call ask(x)
  print *, x%hidden(3), x%any(4), x%any()
end program private_procedures_of_types
