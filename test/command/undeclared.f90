program undeclared                                   ! valid without -fimplicit-none
  integer :: i
  j = 1
  i = j
  if (i /= 1) stop 1
end program undeclared
