program p
  implicit none
  integer :: a(3)
  a(1) = 65
  call s(a)
contains
  subroutine s(b)
    integer, intent(inout) :: b(3)
    b(2) = 90
  end subroutine s
end program p
