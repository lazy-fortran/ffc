! The last thread writes the variable outside while the others still take their first values from it
module first_and_last_parts
  implicit none
  !$omp declare reduction (more: integer: omp_out = omp_out + omp_in) initializer (start(omp_priv, omp_orig))
  type part
    integer, allocatable :: list(:)
  end type part
  integer :: mistakes = 0
contains
  subroutine start(own, outside)
    integer, intent(out) :: own
    integer, intent(in) :: outside
    if (outside /= 3) then
      !$omp atomic
      mistakes = mistakes + 1
    end if
    own = 0
  end subroutine start
  integer function sum_linear(kind) result(s)
    integer, intent(in) :: kind
    integer :: i, k
    k = 4
    s = 0
    !$omp parallel do simd linear(k: 3) reduction(+: s) schedule(static, 1)
    do i = 1, 64
      s = s + k
      k = k + 3
    end do
    if (k /= 4 + 3*64 .or. i /= 65) mistakes = mistakes + kind
  end function sum_linear
  subroutine add_up()
    integer :: i, j
    j = 3
    !$omp parallel do reduction (more: j)
    do i = 1, 4
      j = j + 1
    end do
    if (j /= 7) mistakes = mistakes + 1
  end subroutine add_up
  subroutine loop_of_tasks()
    integer :: i, k, u(20)
    k = 1
    u = 0
    !$omp parallel
    !$omp single
    !$omp taskloop simd linear(k: 2) shared(u)
    do i = 1, 20
      u(i) = k
      k = k + 2
    end do
    !$omp end single
    !$omp end parallel
    if (any(u /= [(2*i - 1, i = 1, 20)])) mistakes = mistakes + 1
  end subroutine loop_of_tasks
end module first_and_last_parts

program first_and_last
  use omp_lib, only: omp_set_num_threads
  use first_and_last_parts
  implicit none
  type(part) :: x
  integer :: round
  call omp_set_num_threads(4)
  do round = 1, 2000
    if (sum_linear(1) /= 64*4 + 3*(63*64/2)) mistakes = mistakes + 1
    call add_up()
    x%list = [1, 2, 3]
    !$omp parallel sections firstprivate(x) lastprivate(x)
    !$omp section
    if (size(x%list) < 2) mistakes = mistakes + 1
    !$omp section
    deallocate (x%list)
    allocate (x%list(5), source=round)
    !$omp section
    !$omp end parallel sections
    if (size(x%list) /= 5 .or. any(x%list /= round)) mistakes = mistakes + 1
  end do
  call loop_of_tasks()
  print *, mistakes
end program first_and_last
