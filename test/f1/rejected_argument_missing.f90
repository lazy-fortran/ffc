program p
  implicit none
  call s()
contains
  subroutine s(n)
    integer, intent(in) :: n
  end subroutine s
end program p
