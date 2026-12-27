program p
  implicit none
  type :: a
    integer :: n
  end type a
  type :: b
    integer :: n
  end type b
  type(b) :: x
  x%n = 1
  call s(x)
contains
  subroutine s(y)
    type(a), intent(in) :: y
    if (y%n == 1) stop 3
  end subroutine s
end program p
