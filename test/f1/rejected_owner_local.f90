program p
  implicit none
  type :: t
    integer, allocatable :: a(:)
  end type t
  call s()
contains
  subroutine s()
    type(t) :: x
    allocate (x%a(3))
  end subroutine s
end program p
