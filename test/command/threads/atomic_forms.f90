! every form of atomic on numbers of 4, 8 and other sizes, changed by several threads at once
program atomic_forms
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  implicit none
  integer, parameter :: rounds = 20000
  integer(int32) :: i4, seen(0:3)
  integer(int64) :: i8
  integer(1) :: small
  real(real32) :: r4
  real(real64) :: r8, field(3), top, low
  complex(real64) :: z
  logical :: l, odd
  integer :: i, k, before, biggest, flag, got
  i4 = 0; i8 = 2_int64**40; r4 = 0; r8 = 0; field = 0; z = 0; small = 0; top = -1; low = 1; l = .true.; odd = .false.
  seen = 0; biggest = 0; flag = 0
  !$omp parallel do num_threads(4) private(before, k)
  do i = 1, rounds
    !$omp atomic
    i4 = i4 + 1
    !$omp atomic update
    i8 = 3 + i8
    !$omp atomic
    r4 = r4 + 0.5
    !$omp atomic
    r8 = r8 - 0.25_real64*mod(i, 3)
    k = mod(i, 3) + 1
    !$omp atomic
    field(k) = field(k) + field_part(i)
    !$omp atomic
    field(index_of(i)) = field(index_of(i)) + 1
    !$omp atomic
    z = z + (1, -1)
    !$omp atomic
    small = ieor(small, 1_1)
    !$omp atomic
    top = max(top, real(i, real64))
    !$omp atomic
    low = min(-real(i, real64), 0.0_real64, low)
    !$omp atomic
    l = l .and. i > 0
    !$omp atomic
    odd = odd .neqv. mod(i, 2) == 1
    !$omp atomic capture
    before = seen(3)
    seen(3) = seen(3) + 1
    !$omp end atomic
    if (before < 0 .or. before >= rounds) error stop 1
    !$omp atomic capture seq_cst
    seen(2) = seen(2) + 2
    before = seen(2)
    !$omp end atomic
    if (mod(before, 2) /= 0 .or. before == 0) error stop 2
    !$omp atomic read
    before = biggest
    if (before < 0) error stop 3
    !$omp atomic write
    biggest = i + k
  end do
  if (i4 /= rounds .or. i8 /= 2_int64**40 + 3*rounds .or. r4 /= rounds*0.5) error stop 4
  if (r8 /= -0.25_real64*sum([(mod(i, 3), i=1, rounds)])) error stop 5
  if (sum(field) /= rounds + sum([(field_part(i), i=1, rounds)])) error stop 6
  if (z /= cmplx(rounds, -rounds, real64) .or. small /= 0) error stop 7
  if (top /= rounds .or. low /= -rounds .or. .not. l .or. odd) error stop 8
  if (seen(3) /= rounds .or. seen(2) /= 2*rounds) error stop 9
  ! a thread waits for a value of the other one
  got = 0
  !$omp parallel num_threads(2) private(k) shared(got, flag)
  !$omp sections
  !$omp section
  do
    !$omp atomic read
    k = flag
    if (k == 7) exit
  end do
  got = k
  !$omp section
  !$omp atomic write
  flag = 7
  !$omp end sections
  !$omp end parallel
  if (got /= 7) error stop 10
  print *, 'right'
contains
  pure function field_part(i) result(x)
    integer, intent(in) :: i
    real(real64) :: x
    x = mod(i, 5)
  end function field_part
  pure function index_of(i) result(k)
    integer, intent(in) :: i
    integer :: k
    k = mod(i*7, 3) + 1
  end function index_of
end program atomic_forms
