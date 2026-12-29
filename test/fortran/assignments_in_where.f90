! Assignments of the program in where, and arguments with intent(out) whose type has pointers without a first value
module numbers
  implicit none
  type :: number
    integer :: value = 0
  end type number
  type :: view
    integer, pointer :: values(:)
  end type view
  interface assignment(=)
    module procedure set_number, copy_values
  end interface
contains
  elemental subroutine set_number(to, from)
    type(number), intent(inout) :: to
    integer, intent(in) :: from
    to%value = 10*to%value + from
  end subroutine set_number

  elemental subroutine copy_values(to, from)
    type(view), intent(out) :: to
    type(view), intent(in) :: from
    to%values = from%values
  end subroutine copy_values
end module numbers

program assignments_in_where
  use numbers
  implicit none
  type(number) :: a(6), b(2, 3)
  type(view) :: target_view(2), source_view(2)
  integer, target :: memory(4), source(4)
  integer :: i
  a%value = [(i, i = 1, 6)]
  where (mod(a%value, 2) == 0) a = 7
  print *, a%value
  where (a%value > 20)
    a = a%value
  elsewhere (a%value > 2)
    a = a(6:1:-1)%value                              ! the values from before the first of these assignments
    a = 1
  elsewhere
    a = -1
  end where
  print *, a%value
  b%value = 0
  where (reshape([.true., .false., .true., .true., .false., .true.], [2, 3])) b = reshape([1, 2, 3, 4, 5, 6], [2, 3])
  print *, b%value
  memory = 0
  source = [1, 2, 3, 4]
  do i = 1, 2
    target_view(i)%values => memory(2*i - 1:2*i)
    source_view(i)%values => source(2*i - 1:2*i)
  end do
  where ([.false., .true.]) target_view = source_view
  print *, memory
  target_view(1) = source_view(2)
  print *, memory
end program assignments_in_where
