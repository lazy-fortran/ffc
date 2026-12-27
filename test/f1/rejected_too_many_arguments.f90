program p
  implicit none
  call s(1, 2)
contains
  subroutine s(n)
    integer, intent(in) :: n
  end subroutine s
end program p
