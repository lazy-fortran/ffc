! A counter of all threads stays in memory in a loop in which they wait for each other, however the loop reaches it
program counted_together
  implicit none
  integer, parameter :: rounds = 40, steps = 2000
  integer :: first, second
  first = 0
  second = 0
  call count_here()
  call count_argument(second)
  if (first /= rounds*steps) error stop 1
  if (second /= rounds*steps) error stop 2
contains
  subroutine count_here()
    integer :: i, j
    !$omp parallel do num_threads(4)
    do i = 1, rounds
      do j = 1, steps
        call add_one()
      end do
    end do
  end subroutine count_here

  subroutine add_one()
    !$omp atomic
    first = first + 1
  end subroutine add_one

  subroutine count_argument(x)
    integer, intent(inout) :: x
    integer :: i, j
    !$omp parallel do num_threads(4)
    do i = 1, rounds
      do j = 1, steps
        !$omp critical
        x = x + 1
        !$omp end critical
      end do
    end do
  end subroutine count_argument
end program counted_together
