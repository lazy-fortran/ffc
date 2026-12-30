! Private variables with another name in their module, linear arrays, reductions of texts and with procedures named omp_in. Prints right
module counters
  implicit none
  integer :: total = 0, last = 0, distance = 0
end module counters

program own_variables
  use counters, only: sum_here => total, end_here => last, way => distance
  implicit none
  !$omp declare reduction(glue: character(len=2): omp_out = char(ichar(omp_out(1:1)) + ichar(omp_in(1:1)) - 48) // &
  !$omp & char(max(ichar(omp_out(2:2)), ichar(omp_in(2:2))))) initializer(omp_priv = '00')
  !$omp declare reduction(joined: integer: omp_priv(omp_orig(omp_in), omp_out)) &
  !$omp & initializer(omp_priv = omp_orig(5) - 5)
  integer :: i, k, sums(3), marks(0:3), wide(2, 2), round
  integer, allocatable :: list(:), single
  character(len=2) :: text(2, 2)
  logical :: ok
  ok = .true.
  do round = 1, 200                                  ! a shared sum would differ now and then
    sum_here = 0
    !$omp parallel do reduction(+: sum_here) lastprivate(end_here) firstprivate(way) num_threads(4)
    do i = 1, 40
      way = way + 1
      sum_here = sum_here + i
      end_here = i
    end do
    ok = ok .and. sum_here == 820 .and. end_here == 40 .and. way == 0
  end do

  marks = [5, 6, 7, 8]
  wide = 1
  allocate (list(3:4), source=[10, 20])
  allocate (single, source=7)
  !$omp parallel do simd linear(marks) linear(wide: 3) linear(list: -2) linear(single: 4) &
  !$omp & reduction(.and.: ok) num_threads(3)
  do i = 0, 9
    ok = ok .and. all(marks == [5, 6, 7, 8] + i) .and. all(wide == 1 + 3*i) .and. all(list == [10, 20] - 2*i)
    ok = ok .and. single == 7 + 4*i .and. lbound(list, 1) == 3
    marks = marks + 1
    wide = wide + 3
    list = list - 2
    single = single + 4
  end do
  ok = ok .and. all(marks == [15, 16, 17, 18]) .and. all(wide == 31) .and. all(list == [-10, 0]) .and. single == 47

  text = '00'
  sums = 0
  !$omp parallel do reduction(glue: text) reduction(joined: sums) num_threads(4) private(k)
  do i = 1, 8
    do k = 1, 2
      text(k, :) = char(ichar(text(k, :)(1:1)) + k) // char(max(ichar(text(k, :)(2:2)), 48 + i))
    end do
    sums = sums + [1, 2, 3]
  end do
  ok = ok .and. all(text(1, :) == '88') .and. all(text(2, :) == '@8') .and. all(sums == [8, 16, 24])
  if (ok) print '(a)', 'right'
  if (.not. ok) print *, sum_here, end_here, way, marks, wide, list, single, text, sums
contains
  elemental subroutine omp_priv(more, all)
    integer, intent(in) :: more
    integer, intent(inout) :: all
    all = all + more
  end subroutine omp_priv

  elemental integer function omp_orig(n)
    integer, intent(in) :: n
    omp_orig = n
  end function omp_orig
end program own_variables
