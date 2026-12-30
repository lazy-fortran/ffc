!$fo language(gnu)
! ignore_tkr (c): the caller does not copy, so the elements keep their distance. loc: the dummy argument is the variable itself
module hints_of_arguments_parts
  implicit none
  interface
    subroutine distance(a) bind(c)
      real, contiguous, intent(in) :: a(:)
      !dir$ ignore_tkr &
      !dir$ (c) a
    end subroutine distance
    subroutine kind_of(a) bind(c)
      real, intent(in) :: a(*)
      !dir$ ignore_tkr (tkr) a
    end subroutine kind_of
  end interface
  type part
    integer :: number
    real :: value
  end type part
contains
  integer function place_of(x, list) result(place)
    integer, intent(in) :: x
    type(part), intent(in), target :: list(:)
    integer :: i
    place = 0
    do i = 1, size(list)
      if (loc(x) == loc(list(i)%number)) place = i
    end do
  end function place_of
end module hints_of_arguments_parts

subroutine distance(a) bind(c)
  implicit none
  real, intent(in) :: a(:)
  print *, size(a), (loc(a(2)) - loc(a(1)))/4, a(3)
end subroutine distance

subroutine kind_of(a) bind(c)
  implicit none
  integer, intent(in) :: a(*)
  print *, a(2)
end subroutine kind_of

subroutine show(c)                              ! blanks fill the text
  implicit none
  character(len=6) :: c
  print '(3a)', '|', c, '|'
end subroutine show

program hints_of_arguments
  use hints_of_arguments_parts
  implicit none
  external :: show
  type(part), target :: list(4)
  real :: x(8) = [1, 2, 3, 4, 5, 6, 7, 8]
  call distance(x(1:8:2))
  call kind_of([11, 22])
  print *, place_of(list(3)%number, list), is_contiguous(list), is_contiguous(list%value)
  call show(3habc)
end program hints_of_arguments
