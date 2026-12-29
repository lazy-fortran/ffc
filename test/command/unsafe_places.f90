module sums
  implicit none
  !$fo unsafe(pointer): the test needs a leak
  !$fo unsafe(omp): the test needs a data race
contains
  subroutine add(n, total)
    integer, intent(in) :: n
    real, intent(out) :: total
    integer :: i, last
    real, pointer :: work(:)
    total = 0
    allocate (work(100))
    work = 1
    if (n > 3) last = n
    !$omp parallel do
    do i = 1, 100
    total = total + work(i)
    end do
    if (n > 1) print '(i0)', n, last
  end subroutine add
end module sums

program unsafe_places
  use sums, only: add
  implicit none
  real :: total
  call add(4, total)
  if (total < 0) stop 1
end program unsafe_places
