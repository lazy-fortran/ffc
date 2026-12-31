!> A template and an instance of it. The program in the other file makes its own
module pairs
  implicit none
  integer :: factor = 3

  template pair {t, n}
    deferred type :: t
    deferred integer, parameter :: n
  contains
    subroutine fill(a, x)
      type(t), intent(inout) :: a(factor)
      type(t), intent(in) :: x
      integer :: i
      do i = 1, factor
        call store(a(i))
      end do
    contains
      subroutine store(element)
        type(t), intent(inout) :: element
        element = element + n*x
      end subroutine store
    end subroutine fill
  end template pair
end module pairs

module filled
  use pairs
  implicit none
  instantiate pair {integer, 2}, only: fill_integers => fill
end module filled
