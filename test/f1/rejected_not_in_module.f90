module m
  implicit none
  private
  public :: a
  integer :: a, b
end module m
program p
  use m, only: c
  implicit none
  stop
end program p
