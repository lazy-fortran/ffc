! Allocators of a construct target
program own_allocators
  use iso_c_binding
  use omp_lib
  implicit none
  type(omp_alloctrait), parameter :: t(2) = [omp_alloctrait(omp_atk_alignment, 4096), omp_alloctrait(omp_atk_pool_size, 10000)]
  type(omp_alloctrait), parameter :: none(*) = [omp_alloctrait ::]
  integer(omp_allocator_handle_kind) :: my, plain, old, empty
  type(c_ptr) :: a, b, c, d
  integer :: x(3), k
  logical :: is_right
  my = 17
  plain = 18
  old = 19
  empty = 20
  x = 5
  is_right = .true.
  do k = 1, 3
    !$omp target uses_allocators(memspace(omp_default_mem_space), traits(t): my; plain; omp_default_mem_alloc; traits(none): empty) &
    !$omp& uses_allocators(old(t)) map(tofrom: is_right, x)
    a = omp_alloc(5000_c_size_t, my)
    b = omp_alloc(9000_c_size_t, my)
    c = omp_alloc(9000_c_size_t, plain)
    d = omp_alloc(100_c_size_t, empty)
    if (.not. c_associated(a) .or. mod(transfer(a, 0_c_intptr_t), 4096_c_intptr_t) /= 0) is_right = .false.
    if (.not. c_associated(c) .or. .not. c_associated(d)) is_right = .false.
    if (my == 17 .or. plain == 18 .or. old == 19 .or. empty == 20 .or. my == old) is_right = .false.
    call omp_free(a, my)
    call omp_free(b, omp_null_allocator)
    call omp_free(c, plain)
    call omp_free(d, empty)
    !$omp parallel allocate(allocator(old): x) firstprivate(x) num_threads(2)
    if (any(x /= 5) .or. mod(loc(x), 4096_8) /= 0) then
      !$omp critical
      is_right = .false.
      !$omp end critical
    end if
    !$omp end parallel
    !$omp end target
  end do
  if (my /= 17 .or. plain /= 18 .or. old /= 19 .or. empty /= 20) is_right = .false.
  if (is_right) print '(a)', 'right'
end program own_allocators
