! Loops whose limit stands in memory, numbers(k). For each k, also one that the loop itself writes on its way: from then on the new
! limit counts. A loop that looks at one round per call gives the numbers to compare with
module rounds
  implicit none
  integer, parameter :: n = 60
contains
  subroutine all_at_once(numbers, k, change, last)
    integer, intent(inout) :: numbers(n)
    integer, intent(in) :: k, change
    integer, intent(out) :: last
    integer :: i
    i = 1
    do while (i <= numbers(k))
      numbers(i) = numbers(i) + change
      i = i + 1
    end do
    last = i
  end subroutine all_at_once

  subroutine round(numbers, k, change, i, is_last)
    integer, intent(inout) :: numbers(n), i
    integer, intent(in) :: k, change
    logical, intent(out) :: is_last
    is_last = i > numbers(k)
    if (is_last) return
    numbers(i) = numbers(i) + change
    i = i + 1
  end subroutine round
end module rounds

program limits_in_memory
  use rounds
  implicit none
  real, allocatable :: a(:, :), b(:, :)
  integer :: x(n), y(n), i, k, limit, change, last, wrong
  logical :: is_last
  wrong = 0
  do change = -5, 5, 5
    do limit = 0, 50, 7
      do k = 1, n
        x = [(100 + i, i=1, n)]
        x(k) = limit
        y = x
        call all_at_once(x, k, change, last)
        i = 1
        is_last = .false.
        do while (.not. is_last)
          call round(y, k, change, i, is_last)
        end do
        if (last /= i .or. any(x /= y)) wrong = wrong + 1
      end do
    end do
  end do
  allocate (a(13, 9), b(13, 9))
  a = reshape([(i, i=1, 117)], [13, 9])
  b = a
  if (any(b /= reshape([(i, i=1, 117)], [13, 9]))) wrong = wrong + 1
  print '(a, i0, a)', 'limits in memory: ', wrong, ' wrong'
end program limits_in_memory
