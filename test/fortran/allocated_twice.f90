! An error that only the running program finds: status 2, as with gfortran.
program allocated_twice
  implicit none
  integer, allocatable :: a(:)
  external :: put_byte
  integer :: i
  do i = 1, 3
    call put_byte(48 + i)
    call put_byte(10)
    allocate (a(2))
  end do
end program allocated_twice
