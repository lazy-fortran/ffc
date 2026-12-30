program use_module_function
  use module_function, only: twice, place
  implicit none
  integer, target :: list(3)
  if (any(twice(reshape([1.0, 2.0, 3.0, 4.0], [2, 2])) /= [2.0, 8.0])) error stop 1
  if (place(list(3)) /= loc(list(3))) error stop 2
  include 'inner/first.inc'
end program use_module_function
