!$fo language(gnu)
program associated_bounds          ! an associate name with bounds, also for an array of any rank
  implicit none
  integer :: m(3, 2)
  class(*), allocatable :: u(:, :)
  m = reshape([1, 2, 3, 4, 5, 6], [3, 2])
  associate (a(0:5) => m)
    if (lbound(a, 1) /= 0 .or. ubound(a, 1) /= 5 .or. a(4) /= 5) error stop 'known rank'
    a(3) = 40
  end associate
  if (m(1, 2) /= 40) error stop 'the same memory'
  allocate (u(2, 2), source=reshape(['abcd', 'efgh', 'ijkl', 'mnop'], [2, 2]))
  call look(u, 4)
  call look(7, 1)
  print '(a)', 'right'
contains
  subroutine look(x, count)
    class(*), target, contiguous :: x(..)
    integer, intent(in) :: count
    associate (y(2:size(x) + 1) => x)
      if (size(y) /= count .or. lbound(y, 1) /= 2) error stop 'any rank'
      select type (y)
      type is (character(len=*))
        if (y(2) /= 'abcd' .or. y(5) /= 'mnop' .or. len(y) /= 4) error stop 'texts'
      type is (integer)
        if (y(2) /= 7) error stop 'a number'
      class default
        error stop 'the type'
      end select
    end associate
  end subroutine look
end program associated_bounds
