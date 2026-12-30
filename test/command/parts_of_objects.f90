! Sections of components whose size a len parameter gives: each object has them in its own memory. Prints right
module sizes
  implicit none
  type :: t(n)
    integer, len :: n
    integer :: a(n)
    character(len=n) :: text
  end type t
contains
  subroutine negate(a)
    integer, intent(inout) :: a(:)
    a = -a
  end subroutine negate
  subroutine double(n, a)
    integer, intent(in) :: n
    integer, intent(inout) :: a(n)
    a = 2*a
  end subroutine double
  subroutine last(c)
    character(len=*), intent(inout) :: c(:)
    c(size(c)) = '?'
  end subroutine last
end module sizes

program parts_of_objects
  use sizes
  implicit none
  type(t(3)) :: x(2)
  integer :: i
  logical :: ok
  x(1)%a = [1, 2, 3]
  x(2)%a = [4, 5, 6]
  x(1)%text = 'abc'
  x(2)%text = 'def'
  call negate(x%a(1))
  call double(2, x%a(2))
  call last(x%text(1:1))
  ok = all(x(1)%a == [-1, 4, 3]) .and. all(x(2)%a == [-4, 10, 6]) .and. x(1)%text == 'abc' .and. x(2)%text == '?ef'
  i = 3
  associate (y => x%a(i))
    y = 10*y
    i = 1
  end associate
  ok = ok .and. all(x(1)%a == [-1, 4, 30]) .and. all(x(2)%a == [-4, 10, 60])
  do i = 1, 2
    associate (y => x(2:1:-1)%text(3:3))
      y(i) = '!'
      if (i == 1) cycle
      y(1) = '#'
    end associate
  end do
  ok = ok .and. x(1)%text == 'ab!' .and. x(2)%text == '?e#'
  if (ok) print '(a)', 'right'
  if (.not. ok) print *, x(1)%a, x(2)%a, x%text
end program parts_of_objects
