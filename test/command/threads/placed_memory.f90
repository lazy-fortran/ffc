! Memory of the directives allocate and allocators and of the clause allocate, and lastprivate with conditional. Prints right
module placed_data
  use, intrinsic :: iso_c_binding, only: c_loc, c_intptr_t
  implicit none
  integer, save, target :: kept(3) = [1, 2, 3]
  !$omp allocate(kept) align(1024) allocator(1_8)

contains

  integer function rest(a, alignment)
    integer, target, intent(in) :: a
    integer, intent(in) :: alignment
    rest = int(modulo(transfer(c_loc(a), 0_c_intptr_t), int(alignment, c_intptr_t)))
  end function rest

  subroutine check(is_right, number)
    logical, intent(in) :: is_right
    integer, intent(in) :: number
    if (is_right) return
    print *, 'wrong', number
    stop 1
  end subroutine check

  subroutine check_locals(n)
    integer, intent(in) :: n
    integer, target :: one, many(n)
    !$omp allocate(one, many) align(256)
    one = 5
    many = 7
    call check(rest(one, 256) == 0 .and. rest(many(1), 256) == 0, 1)
    call check(one == 5 .and. sum(many) == 7*n, 2)
  end subroutine check_locals
end module placed_data

program placed_memory
  use omp_lib
  use placed_data
  implicit none
  type :: pair
    integer, allocatable :: a(:), b
  end type pair
  type(omp_alloctrait) :: traits(1) = [omp_alloctrait(omp_atk_alignment, 128)]
  integer(omp_allocator_handle_kind) :: pool
  integer, allocatable, target :: a(:), b(:), c
  type(pair), target :: two
  integer, target :: x, v(40)
  integer :: i, last, unset

  call check(rest(kept(1), 1024) == 0 .and. sum(kept) == 6, 3)
  call check_locals(3)
  call check_locals(100000)
  pool = omp_init_allocator(omp_default_mem_space, 1, traits)
  do i = 1, 20                                       ! memory that was given back before
    !$omp allocate(a) allocator(pool)
    !$omp allocate(b, c) align(4096)
    allocate(a(3), b(i), c)
    call check(rest(a(1), 128) == 0 .and. rest(b(1), 4096) == 0 .and. rest(c, 4096) == 0, 4)
    a = [1, 2, 3, 4]
    b = [(last, last = 1, 5000)]                     ! other memory from the same place
    call check(rest(a(1), 128) == 0 .and. rest(b(1), 4096) == 0 .and. sum(a) == 10 .and. sum(b) == 12502500, 11)
    deallocate(a, b, c)
  end do
  !$omp allocators allocate(allocator(pool), align(512): a)
  allocate(a(5), source=9)
  !$omp allocate align(64)
  allocate(two%a(2), two%b, source=9)
  call check(rest(a(1), 512) == 0 .and. rest(two%a(1), 64) == 0 .and. rest(two%b, 64) == 0, 5)
  call check(sum(a) == 45 .and. sum(two%a) == 18 .and. two%b == 9, 6)

  x = 3
  v = 4
  !$omp parallel num_threads(3) firstprivate(x, v) allocate(allocator(pool), align(16): x) allocate(align(512): v)
  call check(rest(x, 128) == 0 .and. rest(v(1), 512) == 0, 7)
  call check(x == 3 .and. sum(v) == 160, 8)
  x = omp_get_thread_num()
  v = x
  !$omp end parallel
  call check(x == 3 .and. sum(v) == 160, 9)
  deallocate(a, two%a, two%b)
  call omp_destroy_allocator(pool)

  last = -1
  unset = -7
  !$omp parallel do num_threads(4) schedule(dynamic) lastprivate(conditional: last, unset)
  do i = 1, 1000
    if (mod(i, 7) == 0 .and. i < 700) last = i
    if (i > 2000) unset = i
  end do
  call check(last == 693 .and. unset == -7, 10)
  print '(a)', 'right'
end program placed_memory
