! gfortran 16 stops with an internal error at null() for an absent argument and passes (text) without a copy
program arguments_gfortran_mistakes
  implicit none
  character(6) :: text
  text = 'abc'
  call change((text))
  print *, is_there(null())
contains
  subroutine change(a)
    character(*), intent(in) :: a
    text = 'xyz'
    print *, a, len(a), text
  end subroutine change
  logical function is_there(a)
    integer, allocatable, optional, intent(in) :: a
    is_there = present(a)
  end function is_there
end program arguments_gfortran_mistakes
