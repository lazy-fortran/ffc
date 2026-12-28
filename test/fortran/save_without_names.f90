! save without names holds for the module, not for the variables of its procedures and of their blocks.
module saving_module
  implicit none
  save
  integer :: total = 0
contains
  subroutine step(n)
    integer, intent(in) :: n
    integer, allocatable :: a(:)
    if (allocated(a)) stop 1
    allocate (a(n))
    a = n
    total = total + sum(a)
    block
      integer, allocatable :: b(:)
      if (allocated(b)) stop 2
      allocate (b(1))
    end block
  end subroutine step

  integer function calls()
    save
    integer :: n = 0
    integer :: last
    if (n > 0) then
      if (last /= n) stop 3
    end if
    n = n + 1
    last = n
    calls = n
  end function calls
end module saving_module

program save_without_names
  use saving_module
  implicit none
  integer :: i
  do i = 1, 3
    call step(i)
    print *, total, calls()
  end do
end program save_without_names
