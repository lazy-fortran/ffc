program task_loops                                   ! the procedures of OpenMP are external here
  implicit none
  integer, external :: omp_get_thread_num, omp_get_num_threads, omp_get_max_threads, omp_get_level
  logical, external :: omp_in_parallel
  double precision, external :: omp_get_wtime
  integer :: i, k, n, last, total, mine, seen(0:3), place(30), start, step
  if (omp_get_max_threads() /= 4 .or. omp_in_parallel() .or. omp_get_wtime() <= 0) stop 1
  seen = 0
  !$omp parallel private(mine)
  mine = omp_get_thread_num()
  if (mine < 0 .or. mine > 3 .or. omp_get_num_threads() /= 4 .or. omp_get_level() /= 1) stop 2
  !$omp atomic
  seen(mine) = seen(mine) + 1
  !$omp end parallel
  if (any(seen /= 1)) stop 3
  call omp_set_num_threads(2)
  seen = 0
  !$omp parallel
  !$omp atomic
  seen(0) = seen(0) + 1
  !$omp end parallel
  if (seen(0) /= 2) stop 4

  mine = 0                                           ! each task counts its iterations
  call clear()
  !$omp parallel
  !$omp single
  !$omp taskloop num_tasks(5) firstprivate(mine) lastprivate(last) reduction(+: total)
  do i = 1, 23
    mine = mine + 1
    place(i) = mine
    total = total + i
    last = i
  end do
  !$omp end single
  !$omp end parallel
  call compare([5, 5, 5, 4, 4], 23, 276)
  call clear()
  !$omp parallel
  !$omp single
  !$omp taskloop grainsize(5) firstprivate(mine) lastprivate(last) reduction(+: total)
  do i = 1, 23
    mine = mine + 1
    place(i) = mine
    total = total + i
    last = i
  end do
  !$omp end single
  !$omp end parallel
  call compare([6, 6, 6, 5], 23, 276)
  call clear()
  !$omp parallel
  !$omp single
  !$omp taskloop grainsize(strict: 5) firstprivate(mine) lastprivate(last) reduction(+: total)
  do i = 1, 23
    mine = mine + 1
    place(i) = mine
    total = total + i
    last = i
  end do
  !$omp end single
  !$omp end parallel
  call compare([5, 5, 5, 5, 3], 23, 276)
  call clear()
  !$omp parallel
  !$omp single
  !$omp taskloop num_tasks(50) collapse(2) firstprivate(mine) lastprivate(last) reduction(+: total)
  do i = 1, 2
    do n = 1, 3
      mine = mine + 1
      place(3*i + n - 3) = mine
      total = total + i*n
      last = 10*i + n
    end do
  end do
  !$omp end single
  !$omp end parallel
  call compare([1, 1, 1, 1, 1, 1], 23, 18)

  start = 4                                          ! no iteration: the value stays
  step = 0
  k = 77
  !$omp simd lastprivate(k)
  do i = start, step
    k = i
  end do
  if (k /= 77) stop 9
  !$ k = 4&
  !$2
  if (k /= 42) stop 10
  call map_by_category()
  print '(a)', 'right'

contains

  subroutine map_by_category()                       ! in the construct the pointer is a copy, the number is not
    integer, target :: value
    integer, pointer :: p
    integer :: n
    value = 5
    n = 1
    p => value
    !$omp target defaultmap(tofrom: scalar) defaultmap(firstprivate: pointer)
    n = n + p
    p => null()
    !$omp end target
    if (n /= 6 .or. .not. associated(p, value)) stop 11
  end subroutine map_by_category

  subroutine clear()
    place = 0
    total = 0
    last = -1
  end subroutine clear

  subroutine compare(sizes, last_one, sum_of_all)
    integer, intent(in) :: sizes(:), last_one, sum_of_all
    integer :: task, k, at
    at = 0
    do task = 1, size(sizes)
      if (any(place(at + 1:at + sizes(task)) /= [(k, k = 1, sizes(task))])) stop 5
      at = at + sizes(task)
    end do
    if (any(place(at + 1:) /= 0)) stop 6
    if (last /= last_one) stop 7
    if (total /= sum_of_all) stop 8
  end subroutine compare
end program task_loops
