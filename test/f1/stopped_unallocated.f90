! Has to stop with status 2: the array has no elements yet
program p
  implicit none
  external :: put_byte
  integer, allocatable :: a(:)
  integer :: i
  i = 1
  call put_byte(65)
  a(i) = 1
  call put_byte(66)
end program p
