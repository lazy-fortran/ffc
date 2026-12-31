! The last section writes its result back while other threads may still copy what is allocated
program last_allocated
  type t
    integer, allocatable :: c(:), f
  end type
  type(t), allocatable :: x
  integer, allocatable :: a(:)
  integer :: k, wrong
  wrong = 0
  allocate (x, a(4))
  allocate (x%c(3), x%f)
  do k = 1, 2000
    !$omp parallel sections lastprivate(x, a) num_threads(12)
    !$omp section
    x%c = [1, 2]
    !$omp section
    if (allocated(x%f)) deallocate (x%f)
    x%c = [(k, i = 1, 3 + mod(k, 5))]
    a = [k, k + 1, k + 2]
    x%f = k
    !$omp end parallel sections
    if (size(x%c) /= 3 + mod(k, 5) .or. any(x%c /= k) .or. x%f /= k) wrong = wrong + 1
    if (size(a) /= 3 .or. any(a /= [k, k + 1, k + 2])) wrong = wrong + 1
  end do
  print *, wrong
end program
