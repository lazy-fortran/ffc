!$fo language(gnu)
! Variables of recursive procedures with a blanket save, entries, and procedures declared with an interface
subroutine saved()
  call sub(1)
contains
  recursive subroutine sub(k)
    save
    integer :: i = 1, k
    print *, i, k
    i = i + 1
    if (i < 4) call sub(k + 1)
  end subroutine
end subroutine saved

subroutine saved_first()
  integer :: cnt
  cnt = 0
  call sub()
  print *, cnt
contains
  recursive subroutine sub()
    save
    logical :: first = .true.
    integer :: i
    cnt = cnt + 1
    if (first) then
      first = .false.
      i = 1
    end if
    print *, "Hello", i
    i = i + 1
    if (i <= 5) call sub()
  end subroutine
end subroutine saved_first

subroutine a()
  implicit none
  real x
  entry b(x)
  print *, x
end

subroutine later_entry()
  call b(1.2)
end subroutine later_entry

module by_interface_m
  interface
    integer function sub()
    end function
  end interface
  procedure(sub) :: x
end module

subroutine by_interface()
  use by_interface_m
  print *, x()
end subroutine by_interface

integer function x()
  x = -5
end function

program test
  call saved()
  call saved_first()
  call later_entry()
  call by_interface()
end program test
