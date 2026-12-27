program p
  implicit none
  type :: t
    integer, allocatable :: a(:)
  end type t
  type(t) :: x(2)
  stop
end program p
