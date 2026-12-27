program p
  implicit none
  type :: t
    integer, allocatable :: a(:)
  end type t
  type(t) :: x, y
  x = y
end program p
