program p
  implicit none
  integer :: a(3)
  call s(a(1))
contains
  subroutine s(n)
    integer, intent(in) :: n(:)
  end subroutine s
end program p
