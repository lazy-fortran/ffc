program p
  implicit none
  type :: t
    integer, allocatable :: a(:)
  end type t
  type(t) :: x, y
  call s(x)
contains
  subroutine s(z)
    type(t), intent(out) :: z
    z%a(1) = 1
  end subroutine s
end program p
