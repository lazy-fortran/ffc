! Threads that wait for another one sleep, and without other wishes there are as many as processors
program waiting_threads
  use omp_lib, only: omp_get_max_threads, omp_get_num_procs, omp_get_num_threads
  implicit none
  real :: before, after
  integer :: count, processors
  processors = omp_get_num_procs()
  call execute_command_line('getconf _NPROCESSORS_ONLN > processors.txt')
  open (10, file='processors.txt')
  read (10, *) count
  close (10, status='delete')
  if (processors < min(count, 2) .or. processors > count) print '(a, 2(1x, i0))', 'processors', processors, count
  if (omp_get_max_threads() /= processors) print '(a, 2(1x, i0))', 'threads', omp_get_max_threads(), processors
  call cpu_time(before)
  !$omp parallel num_threads(4)
  !$omp single
  count = omp_get_num_threads()
  call sleep(1)
  !$omp end single
  !$omp end parallel
  call cpu_time(after)
  if (count /= 4) print '(a, 1x, i0)', 'team', count
  if (after - before > 0.3) print '(a, f6.2, a)', 'the waiting threads took', after - before, ' s'
  print '(a)', 'right'
end program waiting_threads
