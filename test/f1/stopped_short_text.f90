program p
  implicit none
  call s('abc')
contains
  subroutine s(x)
    character(len=4), intent(in) :: x
  end subroutine s
end program p
