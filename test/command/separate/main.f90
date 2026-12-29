program shared_main
  use shared_types
  implicit none
  interface
    subroutine make(object)
      import :: shape
      class(shape), allocatable, intent(out) :: object
    end subroutine make
    function longer(text) result(more)
      character(len=*), intent(in) :: text
      character(len=len(text) + 2) :: more
    end function longer
  end interface
  type, extends(square) :: tile
  end type tile
  class(shape), allocatable :: object
  type(square) :: plain
  type(grid(4)) :: g
  integer :: parts(4), n
  character(len=6) :: text
  character(len=5) :: word
  real, external :: twice
  common /settings/ parts
  common /words/ word
  g%values = 0.25
  print *, kind(g%values), size(g%values), sum(g%values)
  call make(object)
  call show(object)
  print *, same_type_as(object, plain), has_default(plain), associated(plain%next, add_two), plain%next(3)
  deallocate (object)
  allocate (tile :: object)
  object%name = 'tile'
  call show(object)
  print *, extends_type_of(object, plain), ended
  first = [1, 2, 3, 4]
  second = second*10
  plain%chosen => numbers(2)
  print *, first, plain%chosen, word
  do n = 1, 3
    call choose(n, *10, *20, text)
    print *, 'after', parts(1:3), text
    cycle
10  print *, 'first', parts(1:3)
    cycle
20  print *, 'second', parts(1:3)
  end do
  print *, twice(half, [3.0, 5.0]), longer('text')
contains
  real function half(x)
    real, intent(in) :: x
    half = x/2 + n
  end function half
end program shared_main
