! Names for C from constant expressions (18.10.2)
module names
  use iso_c_binding
  implicit none
  character(*), parameter :: prefix = "my_"
  character(5), parameter :: short = "ab"
contains
  subroutine one() bind(c, name=prefix // "one")
    print *, "one"
  end subroutine
  integer(c_int) function two() bind(c, name=trim(short) // "_two")
    two = 2
  end function
end module
program p
  use names
  interface
    subroutine o() bind(c, name="my_one")
    end subroutine
    integer(c_int) function t() bind(c, name="ab_two")
      import
    end function
  end interface
  call o
  print *, t()
end program
