! Without interfaces for those who call it
subroutine choose(n, *, *, text)
  integer :: n
  character(len=*) :: text
  integer :: all(4), part(2)
  common /settings/ all
  equivalence (all(2), part(1))
  part = part + n
  text = 'chosen'
  if (n == 1) return 1
  if (n == 2) return 2
end subroutine choose

function twice(f, x)
  real, external :: f
  real :: twice, x(*)
  twice = f(x(1)) + f(x(2))
end function twice

function longer(text) result(more)
  character(len=*), intent(in) :: text
  character(len=len(text) + 2) :: more
  more = text//'!!'
end function longer

subroutine make(object)
  use shared_types
  class(shape), allocatable, intent(out) :: object
  type(grid(8, 3)) :: g
  g%values = 1.5d0
  print *, kind(g%values), size(g%values), sum(g%values)
  allocate (square :: object)
  object%name = 'made'
end subroutine make
