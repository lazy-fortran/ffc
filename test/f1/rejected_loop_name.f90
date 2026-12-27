program p
  implicit none
  integer :: i
  a: do i = 1, 2
    exit b
  end do a
end program p
