! The system gives no more memory from the first statement on. Output still works
program memory_limit
  use, intrinsic :: iso_c_binding, only: c_int, c_long
  implicit none
  interface
    function setrlimit(resource, limit) bind(c) result(status)
      import :: c_int, c_long
      integer(c_int), value :: resource
      integer(c_long), intent(in) :: limit(2)
      integer(c_int) :: status
    end function setrlimit
  end interface
  integer(c_int), parameter :: address_space = 9
  real, allocatable :: a(:)
  integer :: status
  if (setrlimit(address_space, [1000000_c_long, 1000000_c_long]) /= 0) error stop 'no limit'
  allocate (a(1000000), stat=status)
  print *, 'allocated:', status == 0
end program memory_limit
