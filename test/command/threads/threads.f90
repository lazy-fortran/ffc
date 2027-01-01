! What the threads do has to be seen in the numbers, whatever their order
program threads
  use omp_lib
  use shared_state
  implicit none
  call share_loops()
  call keep_own_data()
  call reduce()
  call use_iterations_in_order()
  call use_tasks()
  call use_teams_in_teams()
  call wait_for_each_other()
  call wait_at_a_flush()

contains

  subroutine share_loops()                           ! each iteration once, with every kind of schedule
    integer :: i, j, last, kind, counts(100), by(0:3), pieces
    integer(omp_sched_kind), parameter :: kinds(3) = [omp_sched_static, omp_sched_dynamic, omp_sched_guided]
    do kind = 1, 3
      do pieces = 0, 7, 7
        call omp_set_schedule(kinds(kind), pieces)
        counts = 0
        !$omp parallel do schedule(runtime) num_threads(4)
        do i = 1, 100
          !$omp atomic
          counts(i) = counts(i) + 1
        end do
        print *, kind, pieces, all(counts == 1)
      end do
    end do
    by = 0
    !$omp parallel do schedule(static, 5) num_threads(4)
    do i = 1, 53
      !$omp atomic
      by(omp_get_thread_num()) = by(omp_get_thread_num()) + 1
    end do
    print *, by
    i = 0
    j = 0
    !$omp parallel do collapse(2) lastprivate(i, j, last) num_threads(3)
    do i = 9, 1, -2
      do j = 2, 10, 3
        last = 100*i + j
      end do
    end do
    print *, i, j, last
    !$omp parallel do simd collapse(2) num_threads(3)
    do i = 1, 4
      do j = 1, 5
      end do
    end do
    print *, i, j
    !$omp parallel sections lastprivate(last) num_threads(2)
    last = 1
    !$omp section
    last = 2
    !$omp end parallel sections
    print *, last
  end subroutine share_loops

  subroutine keep_own_data()
    integer :: s, plain, first, copied
    character(len=3) :: text
    real, allocatable :: a(:)
    own = 11
    pair = [3, 4]
    allocate (list(2))
    list = 4
    s = 0
    !$omp parallel copyin(own, list, pair) reduction(+: s) num_threads(4)
    own = own + omp_get_thread_num()
    s = own + pair(2) + int(list(2))
    !$omp end parallel
    print *, s
    s = 0
    !$omp parallel reduction(+: s) num_threads(4)
    s = own
    !$omp end parallel
    print *, s
    plain = 1
    first = 2
    text = 'abc'
    allocate (a(3:5))
    a = 1
    s = 0
    !$omp parallel private(plain, copied) firstprivate(first, text, a) reduction(+: s) num_threads(4)
    plain = omp_get_thread_num()
    first = first + plain
    text(2:) = achar(65 + plain)
    a = a + plain
    !$omp barrier
    s = plain + 10*first + 100*iachar(text(2:2)) + 1000*int(sum(a)) + lbound(a, 1)
    !$omp single
    copied = 5
    !$omp end single copyprivate(copied)
    s = s + 100000*copied
    !$omp end parallel
    print *, s, plain, first, text, a
  end subroutine keep_own_data

  subroutine reduce()
    use shared_state, only: total
    integer :: i, highest, lowest, bits, part(0:2)
    logical :: both
    complex :: c
    real(8) :: product
    integer, allocatable :: grown(:)
    type(total) :: t
    highest = -5
    lowest = 5
    bits = 0
    part = 1
    both = .true.
    c = (1, 1)
    product = 1
    allocate (grown(5:7))
    grown = 100
    !$omp parallel do num_threads(4) reduction(max: highest) reduction(min: lowest) reduction(ior: bits) &
    !$omp& reduction(+: part, c, grown, t) reduction(*: product) reduction(.and.: both)
    do i = 1, 12
      highest = max(highest, i)
      lowest = min(lowest, -i)
      bits = ior(bits, 2**i)
      part(mod(i, 3)) = part(mod(i, 3)) + i
      c = c + cmplx(i, -i)
      grown(5 + mod(i, 3)) = grown(5 + mod(i, 3)) + 1
      t%value = t%value + i
      product = product*i
      both = both .and. i /= 7
    end do
    print *, highest, lowest, bits, part, c, product, both, grown, lbound(grown), t%value
  end subroutine reduce

  subroutine use_iterations_in_order()
    integer :: i, count, order(10), chain(0:10)
    count = 0
    !$omp parallel do ordered num_threads(4) schedule(dynamic)
    do i = 1, 10
      !$omp ordered
      count = count + 1
      order(count) = i
      !$omp end ordered
    end do
    print *, order
    chain = 1
    !$omp parallel do ordered(1) num_threads(4) schedule(static, 1)
    do i = 1, 10
      !$omp ordered depend(sink: i - 1)
      chain(i) = 2*chain(i - 1)
      !$omp ordered depend(source)
    end do
    print *, chain
  end subroutine use_iterations_in_order

  subroutine use_tasks()
    integer :: sum_of_tasks, k
    sum_of_tasks = 0
    !$omp parallel num_threads(4)
    !$omp single
    do k = 1, 20
      !$omp task firstprivate(k) shared(sum_of_tasks)
      !$omp atomic
      sum_of_tasks = sum_of_tasks + k
      !$omp end task
    end do
    !$omp taskwait
    !$omp end single
    !$omp end parallel
    print *, sum_of_tasks, fibonacci(12)
  end subroutine use_tasks

  recursive function fibonacci(n) result(value)
    integer, intent(in) :: n
    integer :: value, a, b
    value = n
    if (n < 2) return
    !$omp task shared(a)
    a = fibonacci(n - 1)
    !$omp end task
    b = fibonacci(n - 2)
    !$omp taskwait
    value = a + b
  end function fibonacci

  subroutine use_teams_in_teams()
    integer :: s, i, a(20)
    s = 0
    call omp_set_max_active_levels(2)
    !$omp parallel num_threads(2) reduction(+: s)
    !$omp parallel num_threads(3) reduction(+: s)
    s = s + 1 + 10*omp_get_level() + 100*omp_get_ancestor_thread_num(1)
    !$omp end parallel
    !$omp end parallel
    print *, s
    a = 0
    !$omp target teams distribute parallel do map(tofrom: a) num_teams(2)
    do i = 1, 20
      a(i) = a(i) + i
    end do
    print *, a
  end subroutine use_teams_in_teams

  subroutine wait_for_each_other()                   ! without a lock some of the additions would be lost
    integer :: s, k, held
    integer(omp_lock_kind) :: lock
    integer(omp_nest_lock_kind) :: nest
    integer, volatile :: n
    n = 0
    s = 0
    held = 0
    call omp_init_lock(lock)
    call omp_init_nest_lock(nest)
    !$omp parallel num_threads(4) private(k)
    do k = 1, 1000
      !$omp critical
      n = n + 1
      !$omp end critical
      call omp_set_lock(lock)
      s = s + 1
      call omp_unset_lock(lock)
      call omp_set_nest_lock(nest)
      call omp_set_nest_lock(nest)
      held = held + 1
      call omp_unset_nest_lock(nest)
      call omp_unset_nest_lock(nest)
    end do
    !$omp end parallel
    print *, n, s, held
  end subroutine wait_for_each_other

  subroutine wait_at_a_flush()                       ! a loop without a call sees what another thread has stored
    integer :: is_ready(0:3), me
    real :: s, results(0:3)
    is_ready = 0
    results = 0
    !$omp parallel num_threads(4) private(me, s)
    me = omp_get_thread_num()
    if (me == 0) then                                ! the others already wait for it
      call random_number(s)
      do while (s < 1e6)
        s = s + 0.5
      end do
      results(0) = merge(1, 2, s >= 1e6)
    else
      do while (is_ready(me - 1) == 0)
        !$omp flush(is_ready)
      end do
      !$omp flush
      results(me) = results(me - 1) + 1
    end if
    !$omp flush
    is_ready(me) = 1
    !$omp flush(is_ready)
    !$omp end parallel
    print *, results
  end subroutine wait_at_a_flush

end program threads
