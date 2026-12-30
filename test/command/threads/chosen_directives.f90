! Directives of OpenMP that are chosen before the program runs or by its conditions, scans and allocators with traits
module chosen
  use omp_lib
  use iso_c_binding
  implicit none
  !$omp nothing
contains
  integer function threads_of(is_wanted, way) result(n)
    logical, intent(in) :: is_wanted
    integer, intent(in) :: way
    n = 1
    !$omp begin metadirective when(user={condition(is_wanted)}: parallel num_threads(way)) otherwise(nothing)
      if (omp_get_thread_num() == 0) then
        n = omp_get_num_threads()
        if (way == 3) goto 10
        n = 10*n
10      continue
      end if
    !$omp end metadirective
  end function threads_of

  integer function score_of_host() result(n)
    integer :: i
    n = 0
    !$omp metadirective when(device={kind(nohost)}: parallel do num_threads(5) reduction(+: n)) &
    !$omp & when(implementation={vendor(score(5): gnu)}: parallel do num_threads(2) reduction(+: n)) &
    !$omp & when(implementation={vendor(gnu)}: parallel do num_threads(4) reduction(+: n))
    do i = 1, 4
      n = n + omp_get_num_threads()
    end do
  end function score_of_host

  subroutine sums(a, before, with)
    integer, intent(in) :: a(:)
    integer, intent(out) :: before(:), with(:)
    integer :: i, s
    s = 100
    !$omp parallel do reduction(inscan, +: s) num_threads(4) default(none) shared(a, before)
    do i = 1, size(a)
      before(i) = s
      !$omp scan exclusive(s)
      s = s + a(i)
    end do
    !$omp parallel num_threads(3)
    !$omp do simd reduction(inscan, +: s)
    do i = 1, size(a)
      s = s + a(i)
      !$omp scan inclusive(s)
      with(i) = s
    end do
    !$omp end parallel
  end subroutine sums
end module chosen

program chosen_directives
  use chosen
  implicit none
  type(omp_alloctrait) :: traits(3)
  integer(omp_allocator_handle_kind) :: small, own
  type(c_ptr) :: p, q
  integer :: i, a(10), before(10), with(10), total
  if (threads_of(.true., 3) /= 3) stop 1
  if (threads_of(.true., 2) /= 20) stop 2
  if (threads_of(.false., 2) /= 10) stop 3
  if (score_of_host() /= 8) stop 13
  a = [(i*i, i=1, 10)]
  call sums(a, before, with)
  if (any(before /= [100, 101, 105, 114, 130, 155, 191, 240, 304, 385])) stop 4
  if (any(with /= [486, 490, 499, 515, 540, 576, 625, 689, 770, 870])) stop 5
  total = 0
  !$omp parallel num_threads(2) red&
  !$omp&uction(+: total) first&
  !$ompprivate(a)
  total = total + a(3)
  !$omp end parallel
  if (total /= 18) stop 6
  traits = [omp_alloctrait(omp_atk_alignment, 256), omp_alloctrait(omp_atk_pool_size, 4096), &
            omp_alloctrait(omp_atk_fallback, omp_atv_null_fb)]
  small = omp_init_allocator(omp_default_mem_space, 3, traits)
  p = omp_alloc(2048_c_size_t, small)
  if (mod(transfer(p, 0_c_intptr_t), 256_c_intptr_t) /= 0) stop 7
  if (c_associated(omp_alloc(2049_c_size_t, small))) stop 8
  p = omp_realloc(p, 1000_c_size_t, small, small)
  if (.not. c_associated(p)) stop 9
  call omp_set_default_allocator(small)
  own = 0
  !$omp parallel num_threads(2) reduction(+: own)
  if (omp_get_thread_num() == 1) call omp_set_default_allocator(omp_large_cap_mem_alloc)
  own = omp_get_default_allocator()
  !$omp end parallel
  if (own /= small + omp_large_cap_mem_alloc) stop 10
  call omp_free(p, small)
  q = omp_calloc(5_c_size_t, 500_c_size_t, omp_null_allocator)
  if (.not. c_associated(q)) stop 11
  call omp_free(q, omp_null_allocator)
  traits(1) = omp_alloctrait(omp_atk_alignment, 3)
  if (omp_init_allocator(omp_default_mem_space, 1, traits) /= omp_null_allocator) stop 12
  print "(a)", "right"
end program chosen_directives
